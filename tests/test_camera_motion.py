import sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from ball_motion import BallMotion
from camera_motion import CameraMotion


def ball(x):
    return (.8,x-5,95,x+5,105)


def test_background_transform_and_cut():
    frame=np.random.default_rng(42).integers(0,255,(360,640,3),dtype=np.uint8)
    moved=cv2.warpAffine(frame,np.float32([[1,0,6],[0,1,-3]]),(640,360))
    camera=CameraMotion()
    assert camera.step(frame,[(100,100,200,200)]) is None
    transform=camera.step(moved)
    assert np.allclose(np.array(transform)[:,2],[6,-3],atol=.5)
    assert camera.step(frame,cut=True) is None
    blank=np.zeros_like(frame)
    camera.step(blank)
    assert camera.step(blank) is None


def test_pan_and_zoom_accumulate_through_gaps():
    t=BallMotion(1920,1080,.06)
    t.step(0,[ball(200)])
    t.step(.04,[ball(300)],camera=[[1,0,100],[0,1,0]])
    t.step(.08,[ball(400)],camera=[[1,0,100],[0,1,0]])
    assert t.step(.12,[],camera=[[1.05,0,0],[0,1.05,0]])==(None,(420,105))
    assert t.step(.16,[],camera=[[1,0,20],[0,1,0]])==(None,(440,105))
    assert t.step(.20,[],cut=True)==(None,None)


def test_direction_change_requires_nearby_player():
    for people in ([],[(160,15,200,100)]):
        t=BallMotion(1920,1080,.06)
        t.step(0,[ball(100)])
        t.step(.04,[ball(140)])
        t.step(.08,[ball(180)],players=people)
        box,_=t.step(.12,[ball(145),ball(1500)])
        assert box==(ball(145) if people else None)



def test_local_match_only_refines_prediction():
    t=BallMotion(1920,1080,.06)
    frame=np.zeros((200,400),np.uint8)
    cv2.circle(frame,(100,100),4,255,-1)
    for i in range(3):
        t.step(i/25,[ball(100)],frame=frame)
    shifted=np.roll(frame,14,axis=1)
    assert t.step(.12,[],frame=shifted)==(None,(114,100))
    assert t.step(.16,[],frame=np.zeros_like(frame))==(None,(100,100))
    assert t.step(.24,[],frame=shifted)==(None,None)
