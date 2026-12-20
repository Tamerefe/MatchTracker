"""Head-to-head comparison on ten seconds of the held-out match."""
from pathlib import Path
import cv2
import imageio_ffmpeg
import pandas as pd
from benchmark_ball import detect
from train_v2 import ROOT, V1, V2, YOLO
from prepare_v2 import SOURCES


def main():
    cap=cv2.VideoCapture(str(next(Path("videos").glob(f"*{SOURCES[-1]}*.mp4"))))
    samples=pd.read_csv(ROOT/"samples.csv").set_index("id")
    start=int(samples.loc[520,"frame"])-125
    cap.set(1,start)
    models=[YOLO(V1),YOLO(V2)]
    writer=imageio_ffmpeg.write_frames(str(ROOT/"compare.mp4"),(1280,768),fps=25,codec="libx264",quality=8)
    writer.send(None)
    rows=[]
    for index in range(start,start+250):
        ok,frame=cap.read()
        if not ok:
            raise RuntimeError(index)
        display=cv2.copyMakeBorder(cv2.resize(frame,(1280,720)),0,48,0,0,cv2.BORDER_CONSTANT,value=(28,24,21))
        for i,model in enumerate(models):
            x,y,c=detect(model,frame,1280)
            rows.append((index,i+1,x,y,c))
            color=[(65,164,255),(148,255,36)][i]
            if c>0:
                cv2.circle(display,(round(x/1.5),round(y/1.5)),19-i*7,color,2,cv2.LINE_AA)
            label=f"{c:.2f}" if c>0 else "aday yok"
            cv2.putText(display,f"MatchTracker v{i+1}   {label}",(24+465*i,752),0,.74,color,2,cv2.LINE_AA)
        cv2.putText(display,f"Kare {index}",(1030,752),0,.68,(255,255,255),1)
        writer.send(cv2.cvtColor(display,cv2.COLOR_BGR2RGB))
    writer.close()
    cap.release()
    pd.DataFrame(rows,columns=["frame","version","x","y","confidence"]).to_csv(ROOT/"clip.csv",index=False)


if __name__=="__main__":
    main()
