"""Sample disjoint matches for ball detection. Review proposals before training."""
import csv
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path("outputs/ball_v2")
V1 = Path("models/matchtracker_ball_v1.pt")
SOURCES = ["42ovN5rW79U","sAYjtcpoaf0","4SDvow2ioDw","pZ1Fh5Dnk3U","6HaHNYjnghE","31868302"]


def sample():
    ROOT.mkdir(exist_ok=True,parents=True)
    model = YOLO(V1)
    with (ROOT/"samples.csv").open("w",newline="") as out:
        writer=csv.writer(out)
        writer.writerow(["id","source","split","frame","x","y","w","h","conf"])
        for m,source in enumerate(SOURCES):
            path=next(Path("videos").glob(f"*{source}*.mp4"))
            cap=cv2.VideoCapture(str(path))
            fps,n=cap.get(5),int(cap.get(7))
            split="train" if m<4 else "val" if m==4 else "test"
            print(source,split,cap.get(3),cap.get(4),fps,n,n/fps,flush=True)
            folder=ROOT/"samples"
            folder.mkdir(exist_ok=True)
            tiles=[]
            for j,i in enumerate(np.linspace(.03*n,.97*n,60 if m<5 else 24,dtype=int)):
                cap.set(1,int(i))
                ok,f=cap.read()
                if not ok:
                    raise RuntimeError((path,i))
                key=m*100+j
                cv2.imwrite(str(folder/f"{key}.jpg"),f,[cv2.IMWRITE_JPEG_QUALITY,96])
                if split=="test":
                    cv2.imwrite(str(ROOT/f"blind{j}.jpg"),cv2.resize(f,(640,360),interpolation=cv2.INTER_AREA))
                    writer.writerow([key,source,split,i]+[""]*5)
                    continue
                boxes=model.predict(f,conf=.03,imgsz=1280,verbose=False,max_det=1)[0].boxes
                if len(boxes):
                    x,y,w,h=boxes.xywh[0].cpu().tolist()
                    writer.writerow([key,source,split,i,x,y,w,h,float(boxes.conf[0])])
                    size=max(100,int(2*max(w,h)))
                    tile=cv2.resize(cv2.getRectSubPix(f,(size,size),(x,y)),(100,100))
                else:
                    writer.writerow([key,source,split,i]+[""]*5)
                    tile=np.zeros((100,100,3),np.uint8)
                cv2.putText(tile,str(key),(2,15),0,.46,(0,255,255),1)
                tiles.append(tile)
            if tiles:
                cv2.imwrite(str(ROOT/f"review{m}.jpg"),np.vstack([np.hstack(tiles[i:i+10]) for i in range(0,60,10)]))
            out.flush()
            cap.release()


if __name__=="__main__":
    sample()
