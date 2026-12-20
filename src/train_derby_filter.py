"""Pilot classifier for YOLO ball candidates, independent of the scoreboard."""
import csv
from pathlib import Path
import cv2
import numpy as np

# Reviewed centres in video seconds. Unclear crops are intentionally omitted.
POSITIVE = {
20,60,80,100,260,280,320,400,480,500,580,600,780,820,940,960,1020,1040,
1140,1200,1220,1320,1440,1480,1520,1560,1640,1680,1880,1900,1920,1940,
2040,2060,2140,2280,2300,2480,2500,2540,2560,2620,2640,2660,2700,2720,
2780,2820,2900,2980,3060,3160,3280,3340,3360,3560,
3820,3860,3900,3980,4060,4120,4140,4540,4580,4600,
4890,4910,4930,4970,4990,5010,5030,5050,5170,5370,5430,5510,5590,5630,
5670,5690,5710,5750,5810,5830,5930,5970,6010,6050,6070,6090,6130,6150,6170}
NEGATIVE = {
140,180,360,680,860,880,980,1060,1080,1160,1240,1260,1280,1300,1460,1500,
1620,1780,1820,1860,2000,2080,2160,2340,2440,2460,2680,3140,3180,3400,3440,
3460,3480,3520,3620,
3840,4160,4180,4280,4300,4380,4420,4440,4500,4520,
5110,5130,5410,5470,5530,5550,5570,5650,5730,5770,5790,5850,5870,5990,6110}


def features(frame, x, y, w, h):
    side = max(8, round(max(w, h)*2))
    tile = cv2.resize(cv2.getRectSubPix(frame,(side,side),(x,y)),(32,32))
    hsv = cv2.cvtColor(tile,cv2.COLOR_BGR2HSV)
    values = [w/h, max(w,h)/frame.shape[0]]
    for region in [hsv, hsv[8:24,8:24], hsv[12:20,12:20]]:
        values.extend(region.mean((0,1)))
        values.extend(region.std((0,1)))
    return np.array(values,np.float32)


def train(root):
    assert POSITIVE.isdisjoint(NEGATIVE)
    samples = []
    with (root/"samples.csv").open() as file:
        for row in csv.DictReader(file):
            sec = int(row["second"])
            if sec not in POSITIVE | NEGATIVE:
                continue
            frame = cv2.imread(str(root/row["split"]/f"{sec}.jpg"))
            box = [float(row[k]) for k in ("cx","cy","width","height")]
            samples.append((row["split"],sec,int(sec in POSITIVE),features(frame,*box)))
    assert len(samples) == len(POSITIVE | NEGATIVE)
    X = np.stack([r[3] for r in samples])
    y = np.array([r[2] for r in samples],np.int32)
    split = np.array([r[0] for r in samples])
    mask = split == "train"
    mean = X[mask].mean(axis=0)
    scale = X[mask].std(axis=0).clip(min=1e-6)
    design = np.column_stack([np.ones(len(X)), (X-mean)/scale])
    weights = np.zeros(design.shape[1])
    for _ in range(1500):
        scores = design[mask] @ weights
        errors = 1/(1+np.exp(-scores.clip(-50,50))) - y[mask]
        weights -= .1*(design[mask].T @ errors / mask.sum() + .02*weights)
    path = root/"ball_filter_v1.npz"
    np.savez(path,mean=mean,scale=scale,weights=weights)
    with np.load(path) as saved:
        pred = (design @ saved["weights"] >= 0).astype(int)
    with (root/"review.csv").open("w",newline="") as file:
        writer=csv.writer(file)
        writer.writerow(["split","second","reviewed_ball","predicted_ball"])
        for row,guess in zip(samples,pred):
            writer.writerow([*row[:3],guess])
    for name in ("train","val","test"):
        mask = split == name
        print(name, mask.sum(), "TN FP FN TP",np.bincount(2*y[mask]+pred[mask],minlength=4))


if __name__=="__main__":
    train(Path("outputs/derby"))
