"""Score reviewed video candidates and separately marked visible ball centres."""
import pandas as pd
import numpy as np
from pathlib import Path

root = Path("outputs/derby/evaluation")
df = pd.read_csv(root/"predictions.csv").set_index("seconds")
assert len(df)==65 and df.confidence.count()==45
positive = [4940,4960,4980,5000,5020,5040,5180,5200,5420,5500,5640,5680,5700,5740,5820,5900,5980,6040,6180]
# 5800: object on sideline is ambiguous.
review = df[df.confidence.notna()].drop(index=5800).copy()
review["ball"] = review.index.isin(positive)
assert review.ball.sum()==len(positive)
review.to_csv(root/"review.csv")
print(pd.crosstab(review.ball,review.keep))
print(review[review.ball != review.keep].index.tolist())
# Marked on unannotated 800 x 450 frames before opening the YOLO crops.
points = {4900:(613,141),4960:(573,256),5020:(355,238),5200:(622,166),
          5440:(399,248),5500:(182,281),5560:(355,132),5680:(142,305),
          5740:(521,259),5980:(623,206)}
test = df.loc[list(points)].copy()
test["ref_x"],test["ref_y"]=np.asarray(list(points.values())).T*2.4
test["hit"]=np.hypot(test.x-test.ref_x,test.y-test.ref_y)<=15
test["filtered_hit"]=test.hit & test.keep.eq(1)
test.to_csv(root/"visible.csv")
print(test[["hit","filtered_hit"]])
clip=pd.read_csv(root/"clip.csv")
print(len(clip),clip.keep.value_counts(dropna=False))
