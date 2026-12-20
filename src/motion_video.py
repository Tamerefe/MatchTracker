"""Collect real held-out predictions for repeatable motion comparisons."""
import json
from pathlib import Path
import cv2
import pandas as pd
import shots
from ultralytics import YOLO

OUT=Path("outputs/motion")
VIDEO=next(Path("videos").glob("*31868302*.mp4"))


def collect():
    OUT.mkdir(exist_ok=True,parents=True)
    model=YOLO("models/matchtracker_ball_v2.pt")
    cap=cv2.VideoCapture(str(VIDEO))
    samples=pd.read_csv("outputs/ball_v2/samples.csv").set_index("id")
    for key in [520,504,517]:
        start=int(samples.loc[key,"frame"])-125
        cap.set(1,start)
        prev=None
        records=[]
        for index in range(start,start+250):
            ok,f=cap.read()
            if not ok:
                raise RuntimeError(index)
            hist=shots.frame_hsv_hist(f)
            boxes=model.predict(f,conf=.025,imgsz=1280,max_det=10,verbose=False)[0].boxes.data.tolist()
            records.append([index,shots.is_cut(prev,hist),[[c,int(a),int(b),int(d),int(e)] for a,b,d,e,c,_ in boxes]])
            prev=hist
        (OUT/f"{key}.json").write_text(json.dumps(records))
        print(key,flush=True)
    cap.release()


if __name__=="__main__":
    collect()
