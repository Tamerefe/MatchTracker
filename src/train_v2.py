"""Fine-tune v1 using reviewed proposals. Test matches never enter training."""
import csv
import random
import shutil
import cv2
from ultralytics import YOLO
from prepare_v2 import ROOT, V1, SOURCES

V2=V1.with_name("matchtracker_ball_v2.pt")


def prepare(positive,negative):
    assert not positive & negative
    rng=random.Random(42)
    for split in ("train","val"):
        for sub in ("images","labels"):
            (ROOT/sub/split).mkdir(exist_ok=True,parents=True)
    records=[]
    with (ROOT/"samples.csv").open() as f:
        for row in csv.DictReader(f):
            key=int(row["id"])
            if key not in positive | negative:
                continue
            split=row["split"]
            assert row["source"] in (SOURCES[:4] if split=="train" else SOURCES[4:5])
            assert split in ("train","val")
            x,y,w,h=[float(row[k]) for k in ("x","y","w","h")]
            frame=cv2.imread(str(ROOT/"samples"/f"{key}.jpg"))
            height,width=frame.shape[:2]
            ball=key in positive
            for i in range(3 if split=="train" and ball else 1):
                size=min(height,width,max(int(max(w,h)*2),[640,448,832][i] if ball else 224))
                left=min(width-size,max(0,int(x-size*rng.uniform(.22,.78))))
                top=min(height-size,max(0,int(y-size*rng.uniform(.22,.78))))
                name=f"new_{key}_{i}"
                assert cv2.imwrite(str(ROOT/"images"/split/(name+".jpg")),frame[top:top+size,left:left+size])
                label=""
                if ball:
                    l,r=max(0,x-left-w/2),min(size,x-left+w/2)
                    t,b=max(0,y-top-h/2),min(size,y-top+h/2)
                    label=f"0 {(l+r)/2/size} {(t+b)/2/size} {(r-l)/size} {(b-t)/size}\n"
                (ROOT/"labels"/split/(name+".txt")).write_text(label)
                records.append((split,key,ball,name))
    assert {r[1] for r in records}==positive|negative
    # Retain original reviewed training seeds only, without propagated neighbours.
    old=ROOT.parent/"derby/ball_v1_clean"
    for image in sorted((old/"images/train").glob("*_0.jpg")):
        label=old/"labels/train"/(image.stem+".txt")
        for path,sub in [(image,"images"),(label,"labels")]:
            shutil.copyfile(path,ROOT/sub/"train"/("old_"+path.name))
        records.append(("train","derby",bool(label.read_text().strip()),"old_"+image.stem))
    with (ROOT/"manifest.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["split","seed","ball","name"])
        writer.writerows(records)
    for split in ("train","val"):
        names=[f"./images/{split}/{name}.jpg" for s,_,_,name in records if s==split]
        (ROOT/f"{split}.txt").write_text("\n".join(names)+"\n")
        print(split,len(names),flush=True)
    (ROOT/"ball.yaml").write_text(f"path: {ROOT.resolve().as_posix()}\ntrain: train.txt\nval: val.txt\nnames: [ball]\n")


def train():
    from v2_labels import POSITIVE, NEGATIVE
    prepare(POSITIVE,NEGATIVE)
    model=YOLO(V1)
    model.train(data=str(ROOT/"ball.yaml"),epochs=12,patience=5,imgsz=512,batch=16,
                workers=0,device=0,freeze=10,amp=False,optimizer="AdamW",lr0=.0003,
                warmup_epochs=1,warmup_bias_lr=.001,mosaic=.25,close_mosaic=3,
                seed=42,scale=.2,plots=False,project=str(ROOT.resolve()),name="training")
    shutil.copy2(model.trainer.best,V2)


if __name__=="__main__":
    train()
