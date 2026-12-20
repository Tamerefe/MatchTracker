"""Fixed full-frame checks and candidate-centred tests, separate from training."""
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from analyze_video import ball_class_id

ROOT = Path("outputs/derby")
DATA = ROOT/"ball_v1_clean"
WEIGHTS = ["yolo11n.pt", "yolo11s.pt", "models/matchtracker_ball_v1.pt"]


def test_frames():
    # Marked on 800x450 previews, before predicting.
    sources = {
        "match1": {240:(511,228),2820:(340,172),3670:(133,261)},
        "match2": {810:(309,294),1440:(344,303),2820:(670,324),3670:(185,214)},
    }
    for source, points in sources.items():
        cap = cv2.VideoCapture(f"videos/{source}.mp4")
        for idx,(x,y) in points.items():
            cap.set(1,idx)
            ok, frame = cap.read()
            assert ok
            yield source,idx,frame,x*2.4,y*2.4
        cap.release()
    cap=cv2.VideoCapture(str(next(Path("videos").glob("*PiVzSaJR50k*.mp4"))))
    for row in pd.read_csv(ROOT/"evaluation/visible.csv").itertuples():
        cap.set(1,row.frame)
        ok, frame = cap.read()
        assert ok
        yield "derby",row.frame,frame,row.ref_x,row.ref_y
    for sec in (5080,5260,5380,5860,6100,6160):
        cap.set(1,sec*25)
        ok,frame=cap.read()
        assert ok
        yield "no_ball",sec*25,frame,np.nan,np.nan
    cap.release()
    for path in sorted((DATA/"images/test").glob("*.jpg")):
        frame=cv2.imread(str(path))
        label=(DATA/"labels/test"/(path.stem+".txt")).read_text().split()
        x,y=(float(label[1])*frame.shape[1],float(label[2])*frame.shape[0]) if label else (np.nan,np.nan)
        yield "crop",path.stem,frame,x,y


def detect(model, frame, size):
    boxes=model.predict(frame,imgsz=size,conf=.06,classes=[ball_class_id(model.names)],
                        max_det=1,verbose=False)[0].boxes
    if not len(boxes):
        return np.nan,np.nan,0
    x,y=boxes.xywh[0,:2].cpu().tolist()
    return x,y,float(boxes.conf[0])


def benchmark():
    models=[YOLO(path) for path in WEIGHTS]
    rows=[]
    for source,index,frame,x,y in test_frames():
        for path,model in zip(WEIGHTS,models):
            px,py,conf=detect(model,frame,512 if source=="crop" else 1280)
            hit=np.hypot(px-x,py-y)<=15
            rows.append(dict(source=source,frame=index,model=Path(path).stem,
                             ref_x=x,ref_y=y,x=px,y=py,conf=conf,
                             hit=int(hit),wrong=int(conf>0 and not hit),
                             missed=int(not np.isnan(x) and not hit)))
    df=pd.DataFrame(rows)
    df.to_csv(DATA/"benchmark.csv",index=False)
    summary=df.groupby(["source","model"])[["hit","wrong","missed"]].sum()
    print(summary)
    summary.to_csv(DATA/"summary.csv")


if __name__=="__main__":
    benchmark()
