"""Cache player detections and background transforms for the motion benchmark."""
import json
import cv2
from ultralytics import YOLO
from camera_motion import CameraMotion
from motion_video import OUT, VIDEO


def collect():
    cap=cv2.VideoCapture(str(VIDEO))
    model=YOLO("yolo11s.pt")
    for clip in [520,504,517]:
        rows=json.loads((OUT/f"{clip}.json").read_text())
        cap.set(1,rows[0][0])
        camera=CameraMotion()
        cache=[]
        for i,cut,_ in rows:
            ok,f=cap.read()
            if not ok:
                raise RuntimeError(i)
            boxes=model.predict(f,classes=[0],imgsz=960,conf=.35,verbose=False)[0].boxes.xyxy.int().tolist()
            cache.append((i,camera.step(f,boxes,cut),boxes))
        (OUT/f"context{clip}.json").write_text(json.dumps(cache))
        print(clip,sum(m is not None for _,m,_ in cache),flush=True)
    cap.release()


if __name__=="__main__":
    collect()
