import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from ball_motion import BallMotion


def ball(x,score=.8):
    return (score,x-5,100,x+5,110)


def moving():
    t=BallMotion(1920,1080,.06)
    assert t.step(0,[ball(100)])==(None,None)
    assert t.step(.04,[ball(110)])[0]==ball(110)
    assert t.step(.08,[ball(120)])[0]==ball(120)
    return t


def test_prefer_near_over_confident_outlier():
    t=moving()
    assert t.step(.12,[ball(1250,.99),ball(130,.2)])[0]==ball(130,.2)


def test_coast_without_fabricating_detections():
    t=moving()
    assert t.step(.12,[ball(1000)])==(None,(130,105))
    assert t.step(.24,[])==(None,None)
    assert t.step(.28,[ball(170)])[0]==ball(170)


def test_reset_cut_and_expiration():
    for time,cut in [(.12,True),(.50,False)]:
        t=moving()
        assert t.step(time,[ball(900)],cut)==(None,None)
        assert t.step(time+.04,[ball(910)])[0]==ball(910)


def test_stationary_and_delayed_confirmation():
    t=BallMotion(1920,1080,.06)
    t.step(0,[ball(300),ball(1000,.3)])
    assert t.step(.04,[ball(1000,.31)])==(None,None)
    assert t.step(.08,[ball(300)])[0]==ball(300)
    assert t.step(.12,[ball(300)])[0]==ball(300)
