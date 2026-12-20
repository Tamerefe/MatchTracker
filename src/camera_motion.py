"""Estimate pan and zoom from background points between adjacent frames."""
import cv2
import numpy as np


class CameraMotion:
    def __init__(self):
        self.previous = None
        self.mask = None

    def step(self, frame, players=(), cut=False):
        h,w = frame.shape[:2]
        ratio = min(1.,640/w)
        gray = cv2.cvtColor(cv2.resize(frame,None,fx=ratio,fy=ratio),cv2.COLOR_BGR2GRAY)
        previous, mask = self.previous, self.mask
        self.previous = gray
        self.mask = np.full(gray.shape,255,np.uint8)
        # Exclude score graphics and moving people in the reference image.
        self.mask[:int(.13*h*ratio)] = 0
        self.mask[int(.95*h*ratio):] = 0
        for x1,y1,x2,y2 in players:
            cv2.rectangle(self.mask,(int(x1*ratio)-3,int(y1*ratio)-3),
                          (int(x2*ratio)+3,int(y2*ratio)+3),0,-1)
        if cut or previous is None or previous.shape != gray.shape:
            return None
        points = cv2.goodFeaturesToTrack(previous,180,.008,10,mask=mask)
        if points is None or len(points)<12:
            return None
        nxt,ok,err = cv2.calcOpticalFlowPyrLK(previous,gray,points,None,winSize=(19,19),maxLevel=3)
        good = (ok.ravel()==1) & (err.ravel()<22)
        if good.sum()<12:
            return None
        src = points[good].reshape(-1,2)
        mat, valid = cv2.estimateAffinePartial2D(src,nxt[good].reshape(-1,2),
                                                 ransacReprojThreshold=1.7)
        if mat is None or valid.sum()<10 or valid.mean()<.55:
            return None
        inliers = src[valid.ravel()==1]
        if np.ptp(inliers[:,0]) < .25*gray.shape[1]:
            return None
        # Reject cuts, large rotations and implausible scale changes.
        if not (.92 < mat[0,0] < 1.08 and abs(mat[1,0]) < .06):
            return None
        mat[:,2] /= ratio
        if np.linalg.norm(mat[:,2])>.2*w:
            return None
        return mat.tolist()
