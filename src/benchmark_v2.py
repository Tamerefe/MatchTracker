"""One top candidate per frame. Never select thresholds on test frames."""
import cv2
import pandas as pd
import numpy as np
from benchmark_ball import detect, test_frames
from train_v2 import ROOT, V1, V2, YOLO


def checks():
    from v2_test_points import CENTRES, EMPTY
    assert not CENTRES.keys() & EMPTY
    for i in sorted(CENTRES.keys() | EMPTY):
        frame=cv2.imread(str(ROOT/"samples"/f"{500+i}.jpg"))
        x,y=CENTRES.get(i,(np.nan,np.nan))
        yield "turkey_usa",i,frame,x*frame.shape[1]/640,y*frame.shape[0]/360
    for row in test_frames():
        if row[0]!="crop":
            yield row


def benchmark():
    models={p.stem:YOLO(p) for p in (V1,V2)}
    rows=[]
    for source,key,frame,x,y in checks():
        for name,model in models.items():
            px,py,conf=detect(model,frame,1280)
            hit=np.hypot(px-x,py-y)<=15
            rows.append(dict(source=source,key=key,model=name,x=x,y=y,px=px,py=py,
                             conf=conf,hit=int(hit),wrong=int(conf>0 and not hit),
                             missed=int(not np.isnan(x) and not hit)))
    df=pd.DataFrame(rows)
    df.to_csv(ROOT/"benchmark.csv",index=False)
    summary=df.groupby(["source","model"])[["hit","wrong","missed"]].sum()
    print(summary)
    summary.to_csv(ROOT/"summary.csv")


if __name__=="__main__":
    benchmark()
