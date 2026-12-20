"""Visualize masked detector gaps alongside both predictions."""
import cv2
import imageio_ffmpeg
import pandas as pd
import numpy as np
from motion_video import OUT,VIDEO


def render():
    data=pd.read_csv(OUT/"context_benchmark.csv")
    old=data[data.masked & (data.method=="previous")].set_index("frame")
    new=data[data.masked & (data.method=="local")].set_index("frame")
    cap=cv2.VideoCapture(str(VIDEO))
    writer=imageio_ffmpeg.write_frames(str(OUT/"context.mp4"),(1280,768),fps=25,codec="libx264",quality=8)
    writer.send(None)
    last=None
    for i,r in new.iterrows():
        if last!=r["clip"]:
            cap.set(1,i)
            last=r["clip"]
        ok,f=cap.read()
        if not ok:
            raise RuntimeError(i)
        f=cv2.copyMakeBorder(cv2.resize(f,(1280,720)),0,48,0,0,cv2.BORDER_CONSTANT,value=(30,23,20))
        for j,(x,y,color,label) in enumerate([
            (old.at[i,"px"],old.at[i,"py"],(40,130,255),"Eski tahmin"),
            (r.px,r.py,(105,250,130),"Yeni tahmin"),
            (r.x,r.y,(255,220,70),"Tespit")]):
            if np.isfinite(x):
                cv2.circle(f,(round(x/1.5),round(y/1.5)),18 if j==0 else 10,color,2,cv2.LINE_AA)
            cv2.putText(f,label,(25+260*j,752),0,.73,color,2,cv2.LINE_AA)
        cv2.putText(f,f"Kare {i}",(1040,752),0,.7,(255,255,255),1)
        if (i-new[new["clip"]==last].index[0])%10 >= 7:
            cv2.putText(f,"Test: tespit gizli",(760,752),0,.65,(240,240,240),1)
        writer.send(cv2.cvtColor(f,cv2.COLOR_BGR2RGB))
    writer.close()
    cap.release()


if __name__=="__main__":
    render()
