"""Short-horizon, constant-velocity association in image coordinates."""
from math import hypot, log
import cv2


def center(box):
    return ((box[1]+box[3])/2, (box[2]+box[4])/2)


def diameter(box):
    return max(1, box[3]-box[1], box[4]-box[2])


def near_foot(point, players):
    x,y = point
    return any(hypot(x-(l+r)/2,y-b) <= .42*(b-t) for l,t,r,b in players if b>t)


def warp_box(box, matrix):
    (a,b,tx),(c,d,ty) = matrix
    x,y = center(box)
    u,v = a*x+b*y+tx,c*x+d*y+ty
    scale = hypot(a,c)
    w,h = scale*(box[3]-box[1])/2,scale*(box[4]-box[2])/2
    return box[0],u-w,v-h,u+w,v+h


class BallMotion:
    """Return (observed box, extrapolated centre). Never treat prediction as evidence."""

    def __init__(self, width, height, confidence):
        self.width, self.height = width, height
        self.scale = height/1080
        self.threshold = confidence
        self.reset()

    def reset(self):
        self.last = None
        self.velocity = (0., 0.)
        self.hits = 0
        self.seeds = []

        self.contact = False
        self.patch = None

    def _refine(self, frame, px, py):
        """Check the last observed patch locally, never update from guesses."""
        if frame is None or self.patch is None:
            return round(px),round(py)
        side = self.patch.shape[0]
        radius = min(round(36*self.scale),side*2)
        size = side+2*radius
        window = cv2.getRectSubPix(frame,(size,size),(px,py))
        match = cv2.matchTemplate(window,self.patch,cv2.TM_CCOEFF_NORMED)
        _,score,_,(u,v) = cv2.minMaxLoc(match)
        if score >= .75:
            px += u-radius
            py += v-radius
        return round(px),round(py)

    def step(self, t, boxes, cut=False, *, camera=None, players=(), frame=None):
        if cut or (self.last is not None and not 0 < t-self.last <= .32):
            self.reset()
        elif camera is not None:
            # Move the previous state into this frame even during a detection gap.
            self.seeds = [(stamp,warp_box(b,camera)) for stamp,b in self.seeds]
            if self.last is not None:
                self.box = warp_box(self.box,camera)
                (a,b,_),(c,d,_) = camera
                vx,vy = self.velocity
                self.velocity = (a*vx+b*vy,c*vx+d*vy)
        if self.last is None:
            # Require a second nearby observation before accepting a new track.
            pairs = []
            pending = [(stamp, old) for stamp,old in self.seeds if 0 < t-stamp <= .120001]
            peak = max((b[0] for _,b in pending), default=0.)
            for stamp, old in pending:
                if old[0] < peak * .65:
                    continue
                dt = t-stamp
                x,y = center(old)
                for box in boxes:
                    a,b = center(box)
                    d = hypot(a-x,b-y)
                    radius = (14 + 1500*dt)*self.scale
                    if max(box[0], old[0]) >= .25 and d <= radius and abs(log(diameter(box)/diameter(old))) < .9:
                        pairs.append((box[0]+old[0]-.6*d/radius, box, (a-x)/dt, (b-y)/dt))
            if not pairs:
                self.seeds = pending + [(t,b) for b in boxes if b[0] >= self.threshold]
                return None, None
            self.seeds = []
            _, box, vx, vy = max(pairs, key=lambda p:p[0])
            self.velocity = (vx,vy)
            self.hits = 2
        else:
            dt = t-self.last
            x,y = center(self.box)
            vx,vy = self.velocity
            px,py = x+vx*dt,y+vy*dt
            radius = self.scale*(14+700*dt)+min(30*self.scale,diameter(self.box))
            ranked = []
            for box in boxes:
                a,b = center(box)
                dist = hypot(a-px,b-py)
                change = abs(log(diameter(box)/diameter(self.box)))
                # A kick can reverse velocity. Allow an alternative centred at
                # the last contact, while keeping an absolute displacement cap.
                travel = hypot(a-x,b-y)
                if self.contact and dt <= .12 and box[0] >= .25:
                    dist = min(dist, .6*travel + .14*radius)
                if dist <= radius and change < 1 and travel <= self.scale*(20+1800*dt):
                    bonus = .08 if near_foot((a,b),players) else 0
                    ranked.append((box[0] + bonus - .85*dist/radius - .22*change, box))
            if not ranked:
                if self.hits >= 3 and dt <= .120001 and 0 <= px < self.width and 0 <= py < self.height:
                    u,v = self._refine(frame,px,py)
                    if 0 <= u < self.width and 0 <= v < self.height:
                        return None,(u,v)
                return None, None
            box = max(ranked, key=lambda p:p[0])[1]
            a,b = center(box)
            gain = .9 if self.contact and hypot(a-px,b-py) > radius*.65 else .55
            self.velocity = ((1-gain)*vx+gain*(a-x)/dt, (1-gain)*vy+gain*(b-y)/dt)
            self.hits += 1
        self.patch = None
        if frame is not None and diameter(box) <= self.height*.08:
            side = max(11,round(1.45*diameter(box)) | 1)
            patch = cv2.getRectSubPix(frame,(side,side),center(box))
            if patch.std() > 10:
                self.patch = patch
        self.contact = near_foot(center(box), players)
        self.last, self.box = t, box
        return box, None
