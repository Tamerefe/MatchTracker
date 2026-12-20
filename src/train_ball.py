"""Train a single-class detector from reviewed centres and short template tracks."""
from pathlib import Path
import csv
import shutil
import random

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path("outputs/derby")
DATA = ROOT / "ball_v1_clean"


def follow(gray, prev, x, y, w, h):
    # Match the original patch only, to avoid accumulating drift.
    side = max(11, int(max(w, h)*1.3) | 1)
    patch = cv2.getRectSubPix(prev, (side, side), (x, y))
    search = cv2.getRectSubPix(gray, (side+100, side+100), (x, y))
    _, score, _, (u, v) = cv2.minMaxLoc(cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED))
    if score < .78 or max(abs(u-50), abs(v-50)) >= 49:
        return None
    return x+u-50, y+v-50


def prepare():
    rng = random.Random(42)
    video = cv2.VideoCapture(str(next(Path("videos").glob("*PiVzSaJR50k*.mp4"))))
    assert video.get(7) == 155339 and video.get(5) == 25
    with (ROOT/"review.csv").open() as f:
        labels = {int(r["second"]): int(r["reviewed_ball"]) for r in csv.DictReader(f)}
    # Full-frame review of patch labels: sleeve logos and an ambiguous crop.
    for sec in (5370,5430,6130,6150,6170):
        labels[sec] = 0
    for sec in (5510,2040,260,280):
        labels.pop(sec, None)
    for split in ("train","val","test"):
        for sub in ("images","labels"):
            (DATA/sub/split).mkdir(parents=True,exist_ok=True)
    records = []

    def save(frame, split, sec, delta, x, y, w, h, positive):
        size = min(1080,max(640,int(2*max(w,h)))) if positive else 384
        def start(pos, extent):
            return min(extent-size,max(0,int(pos-size*rng.uniform(.25,.75))))
        left, top = start(x,1920), start(y,1080)
        crop = frame[top:top+size,left:left+size]
        name = f"{sec}_{delta}"
        assert cv2.imwrite(str(DATA/"images"/split/(name+".jpg")),crop)
        text = ""
        if positive:
            l,r = max(0,x-left-w/2), min(size,x-left+w/2)
            t,b = max(0,y-top-h/2), min(size,y-top+h/2)
            text = f"0 {(l+r)/2/size} {(t+b)/2/size} {(r-l)/size} {(b-t)/size}\n"
        (DATA/"labels"/split/(name+".txt")).write_text(text)
        records.append([split,sec,delta,positive,left,top,size])

    with (ROOT/"samples.csv").open() as f:
        for row in csv.DictReader(f):
            sec,split = int(row["second"]),row["split"]
            if sec not in labels:
                continue
            x,y,w,h = [float(row[k]) for k in ("cx","cy","width","height")]
            frame = cv2.imread(str(ROOT/split/f"{sec}.jpg"))
            save(frame,split,sec,0,x,y,w,h,labels[sec])
            if split != "train" or not labels[sec] or max(w,h)>50:
                continue
            orig = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            video.set(1,sec*25+1)
            # Exclude two sequences with drift observed in the patch audit.
            if sec in (20,2560):
                continue
            for i in range(1,13):
                ok,frame = video.read()
                if not ok:
                    break
                pt = follow(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),orig,x,y,w,h)
                if pt is None:
                    break
                new_x,new_y = pt
                # Only retain matches within the original search window.
                if not (w < new_x < 1920-w and h < new_y < 1080-h):
                    break
                save(frame,split,sec,i,new_x,new_y,w,h,1)
    video.release()
    with (DATA/"manifest.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["split","second","offset","positive","left","top","size"])
        writer.writerows(records)
    (DATA/"ball.yaml").write_text(f"path: {DATA.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames: [ball]\n")
    print("Crops:",len(records),flush=True)


def train():
    model=YOLO("yolo11n.pt")
    model.train(data=str(DATA/"ball.yaml"),epochs=18,patience=6,batch=16,imgsz=512,
                device=0,workers=0,amp=False,freeze=10,optimizer="AdamW",lr0=.001,
                mosaic=.35,close_mosaic=3,scale=.25,seed=42,plots=False,
                project=str(DATA.resolve()),name="training",pretrained=True)
    dest=Path("models/matchtracker_ball_v1.pt")
    dest.parent.mkdir(exist_ok=True)
    shutil.copy2(model.trainer.best,dest)


if __name__=="__main__":
    prepare()
    train()
