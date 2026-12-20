"""Compare highest confidence to motion selection with identical candidates."""
import json
import cv2
import imageio_ffmpeg
import pandas as pd
import numpy as np
from motion_video import OUT, VIDEO
from ball_motion import BallMotion, center


def evaluate():
    rows=[]
    for clip in [520,504,517]:
        tracker=BallMotion(1920,1080,.06)
        for index,cut,boxes in json.loads((OUT/f"{clip}.json").read_text()):
            candidates=[b for b in boxes if b[0]>=.06]
            raw=candidates[0] if candidates else None
            selected,guess=tracker.step(index/25,candidates,cut)
            row=dict(clip=clip,frame=index,cut=cut)
            for name,box in [("raw",raw),("motion",selected)]:
                row[name+"_x"],row[name+"_y"]=center(box) if box else (np.nan,np.nan)
            row["pred_x"],row["pred_y"]=guess or (np.nan,np.nan)
            rows.append(row)
    data=pd.DataFrame(rows)
    for name in ("raw","motion"):
        dist=np.hypot(data[name+"_x"].diff(),data[name+"_y"].diff())
        valid=~data.cut & data["clip"].eq(data["clip"].shift()) & dist.notna()
        data[name+"_pairs"]=valid
        data[name+"_jump"]=valid & (dist>100)
    data.to_csv(OUT/"comparison.csv",index=False)
    print(data.groupby("clip").agg({"raw_x":"count","motion_x":"count","pred_x":"count",
          "raw_pairs":"sum","motion_pairs":"sum","raw_jump":"sum","motion_jump":"sum"}).to_string())
    return data


def render(data):
    cap=cv2.VideoCapture(str(VIDEO))
    writer=imageio_ffmpeg.write_frames(str(OUT/"motion.mp4"),(1280,768),fps=25,codec="libx264",quality=8)
    writer.send(None)
    last=None
    for r in data.itertuples():
        if last!=r.clip:
            cap.set(1,r.frame)
            last=r.clip
        ok,f=cap.read()
        if not ok:
            raise RuntimeError(r.frame)
        f=cv2.copyMakeBorder(cv2.resize(f,(1280,720)),0,48,0,0,cv2.BORDER_CONSTANT,value=(30,23,20))
        for i,(x,y,color,label) in enumerate([(r.raw_x,r.raw_y,(40,130,255),"Ham YOLO"),
                 (r.motion_x,r.motion_y,(110,255,90),"Takip"),(r.pred_x,r.pred_y,(255,225,65),"Tahmin")]):
            if np.isfinite(x):
                cv2.circle(f,(round(x/1.5),round(y/1.5)),19 if i==0 else 12,color,2,cv2.LINE_AA)
            cv2.putText(f,label,(25+280*i,752),0,.78,color,2,cv2.LINE_AA)
        cv2.putText(f,f"Kare {r.frame}",(1020,752),0,.7,(255,255,255),1)
        writer.send(cv2.cvtColor(f,cv2.COLOR_BGR2RGB))
    writer.close()
    cap.release()


if __name__=="__main__":
    render(evaluate())
