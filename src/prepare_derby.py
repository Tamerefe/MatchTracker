"""Sample separated time ranges and propose ball boxes for human review."""
from pathlib import Path
import cv2, csv, numpy as np
from ultralytics import YOLO

def prepare(video, out):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened() or cap.get(7) != 155339:
        raise ValueError("Expected the 2026 derby recording")
    model = YOLO("yolo11s.pt")
    out.mkdir(parents=True, exist_ok=True)
    with (out/"samples.csv").open("w",newline="") as file:
        writer=csv.writer(file)
        writer.writerow(["split","second","frame","confidence","cx","cy","width","height"])
        for split,start,stop in [("train",20,3630),("val",3800,4680),("test",4890,6200)]:
            folder=out/split
            folder.mkdir(exist_ok=True)
            tiles=[]
            for sec in range(start,stop,20):
                cap.set(1,sec*25)
                ok,f=cap.read()
                if not ok:
                    raise RuntimeError(sec)
                cv2.imwrite(str(folder/f"{sec}.jpg"),f,[cv2.IMWRITE_JPEG_QUALITY,96])
                boxes=model.predict(f,classes=[32],conf=.06,imgsz=1280,verbose=False,max_det=1)[0].boxes
                if len(boxes):
                    x,y,w,h=boxes.xywh[0].cpu().tolist()
                    writer.writerow([split,sec,sec*25,round(float(boxes.conf[0]),4),x,y,w,h])
                    tile=cv2.getRectSubPix(f,(90,72),(x,y))
                    cv2.putText(tile,str(sec),(2,13),0,.4,(0,255,255))
                    tiles.append(tile)
                else:
                    writer.writerow([split,sec,sec*25,"","","","",""])
                file.flush()
            print(split,len(tiles),flush=True)
            if tiles:
                tiles += [np.zeros_like(tiles[0]) for _ in range(-len(tiles)%10)]
                cv2.imwrite(str(out/(split+".jpg")),np.vstack([np.hstack(tiles[i:i+10]) for i in range(0,len(tiles),10)]))
    cap.release()

if __name__=="__main__":
    prepare(next(Path("videos").glob("*PiVzSaJR50k*.mp4")),Path("outputs/derby"))
