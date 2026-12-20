"""Paired replay and short synthetic occlusions on high-confidence observations."""
import json
import cv2
import numpy as np
import pandas as pd
from ball_motion import BallMotion,center
from motion_video import OUT, VIDEO


def evaluate():
    rows=[]
    for clip in [520,504,517]:
        contexts=json.loads((OUT/f"context{clip}.json").read_text())
        frames=json.loads((OUT/f"{clip}.json").read_text())
        assert len(frames)==len(contexts)
        cap=cv2.VideoCapture(str(VIDEO))
        cap.set(1,frames[0][0])
        images=[]
        for _ in frames:
            ok,image=cap.read()
            assert ok
            images.append(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY))
        cap.release()
        for version in ("previous","camera","combined","local","full"):
            for mask in (False,True):
                tracker=BallMotion(1920,1080,.06)
                for k,((i,cut,boxes),(j,cam,people)) in enumerate(zip(frames,contexts)):
                    assert i==j
                    boxes=[b for b in boxes if b[0]>=.06]
                    hidden=mask and k%10 in (7,8,9)
                    picked,guess=tracker.step(i/25,[] if hidden else boxes,cut,
                        camera=cam if version in ("camera","combined","full") else None,
                        players=people if version in ("combined","local","full") else (),
                        frame=images[k] if version in ("local","full") else None)
                    x,y=center(picked) if picked else (np.nan,np.nan)
                    px,py=guess or (np.nan,np.nan)
                    ref=hidden and bool(boxes) and boxes[0][0]>=.7
                    error=np.hypot(*(np.array([px,py])-center(boxes[0]))) if ref else np.nan
                    rows.append(dict(clip=clip,frame=i,method=version,masked=mask,x=x,y=y,
                                     px=px,py=py,ref=ref,error=error,cam=cam is not None))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"context_benchmark.csv",index=False)
    print(df[~df.masked].groupby("method").agg({"x":"count","px":"count","cam":"sum"}))
    paired=df[df.ref].pivot(index="frame",columns="method",values="error")
    print("Masked confident detections",len(paired),"paired",len(paired.dropna()))
    print(paired.dropna().describe())
    print("Within 15px", (paired<=15).sum())


if __name__=="__main__":
    evaluate()
