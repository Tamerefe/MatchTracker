"""Show both detectors on the same held-out segment at the same confidence."""
import cv2
import imageio_ffmpeg
import pandas as pd
from benchmark_ball import ROOT,DATA,WEIGHTS,YOLO,detect
from pathlib import Path


def main():
    cap=cv2.VideoCapture(str(next(Path("videos").glob("*PiVzSaJR50k*.mp4"))))
    baseline=pd.read_csv(ROOT/"evaluation/clip.csv")
    model=YOLO(WEIGHTS[-1])
    cap.set(1,int(baseline.frame.iloc[0]))
    video=imageio_ffmpeg.write_frames(str(DATA/"compare.mp4"),(1280,768),fps=25,
                                      codec="libx264",quality=8)
    video.send(None)
    rows=[]
    for r in baseline.itertuples():
        ok,frame=cap.read()
        assert ok
        x,y,c=detect(model,frame,1280)
        rows.append((r.frame,x,y,c))
        f=cv2.resize(frame,(1280,720))
        f=cv2.copyMakeBorder(f,0,48,0,0,cv2.BORDER_CONSTANT,value=(28,24,21))
        for idx,(title,color,px,py,conf) in enumerate([
            ("YOLO11s",(100,190,255),r.x,r.y,r.confidence),
            ("MatchTracker v1",(200,255,40),x,y,c)]):
            if conf>0:
                center=(round(px/1.5),round(py/1.5))
                cv2.circle(f,center,19-7*idx,color,2,cv2.LINE_AA)
            status=f"{conf:.2f}" if conf>0 else "aday yok"
            cv2.putText(f,f"{title}   {status}",(25+idx*410,752),0,.76,color,2,cv2.LINE_AA)
        cv2.putText(f,f"Kare {r.frame}",(1020,752),0,.7,(245,245,245),1,cv2.LINE_AA)
        video.send(cv2.cvtColor(f,cv2.COLOR_BGR2RGB))
    video.close()
    cap.release()
    pd.DataFrame(rows,columns=["frame","x","y","confidence"]).to_csv(DATA/"preview.csv",index=False)


if __name__=="__main__":
    main()
