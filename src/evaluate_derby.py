"""Evaluate saved candidate filter on unseen seconds of the derby test interval."""
import csv
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
from train_derby_filter import features

def run():
    root = Path("outputs/derby")
    out = root/"evaluation"
    out.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(next(Path("videos").glob("*PiVzSaJR50k*.mp4"))))
    assert cap.get(5) == 25 and cap.get(7) == 155339
    with np.load(root/"ball_filter_v1.npz") as data:
        mean, scale, weights = (data[k] for k in ("mean","scale","weights"))
    model = YOLO("yolo11s.pt")
    seen = {int(r["second"]) for r in csv.DictReader(open(root/"samples.csv"))}
    def predict(frame, index, writer):
        boxes = model.predict(frame,classes=[32],conf=.06,imgsz=1280,verbose=False,max_det=1)[0].boxes
        if not len(boxes):
            writer.writerow([index,index/25]+[""]*7)
            return
        x,y,w,h = boxes.xywh[0].cpu().tolist()
        z = np.r_[1,(features(frame,x,y,w,h)-mean)/scale] @ weights
        writer.writerow([index,index/25,x,y,w,h,float(boxes.conf[0]),z,int(z>=0)])
        return int(x),int(y),z>=0
    header = ["frame","seconds","x","y","width","height","confidence","logit","keep"]
    tiles=[]
    with (out/"predictions.csv").open("w",newline="") as file:
        writer=csv.writer(file)
        writer.writerow(header)
        for sec in range(4900,6200,20):
            assert sec not in seen
            cap.set(1,sec*25)
            ok,f=cap.read()
            assert ok
            if sec%60==40:
                cv2.imwrite(str(out/f"{sec}.jpg"),cv2.resize(f,(800,450),interpolation=cv2.INTER_AREA))
            result=predict(f,sec*25,writer)
            if result:
                x,y,_=result
                tile=cv2.getRectSubPix(f,(120,96),(x,y))
                cv2.putText(tile,str(sec),(2,15),0,.45,(0,255,255))
                tiles.append(tile)
    print("sampled",len(tiles),flush=True)
    tiles += [np.zeros_like(tiles[0]) for _ in range(-len(tiles)%8)]
    cv2.imwrite(str(out/"crops.jpg"),np.vstack([np.hstack(tiles[i:i+8]) for i in range(0,len(tiles),8)]))
    # Continuous segment between two previously sampled seconds.
    import imageio_ffmpeg
    video = imageio_ffmpeg.write_frames(str(out/"comparison.mp4"),(1280,720),fps=25,codec="libx264",quality=8)
    video.send(None)
    cap.set(1,4891*25)
    with (out/"clip.csv").open("w",newline="") as file:
        writer=csv.writer(file)
        writer.writerow(header)
        for index in range(4891*25,4909*25):
            ok,f=cap.read()
            assert ok
            result=predict(f,index,writer)
            display=cv2.resize(f,(1280,720))
            label="Aday yok"
            color=(220,220,220)
            if result:
                x,y,keep=result
                color=(70,245,80) if keep else (50,80,255)
                label="Kabul" if keep else "Elendi"
                cv2.circle(display,(round(x*2/3),round(y*2/3)),17,color,2)
            cv2.rectangle(display,(0,675),(1280,720),(22,22,22),-1)
            cv2.putText(display,f"YOLO + filtre    {label}     |    Kare {index}",(28,705),0,.75,color,2)
            video.send(cv2.cvtColor(display,cv2.COLOR_BGR2RGB))
    video.close()
    cap.release()

if __name__=="__main__":
    run()
