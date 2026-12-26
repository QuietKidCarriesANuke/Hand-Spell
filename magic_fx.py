"""HANDSPELL magic effects: Infinite Void and gesture helpers."""
from collections import deque
import math
import random
import cv2
import numpy as np


def _clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))


def _blend(frame, overlay, alpha):
    alpha = _clamp(alpha)
    if alpha >= .999:
        frame[:] = overlay
    elif alpha > .001:
        cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0, frame)


def classify_magic_pose(hand, fingers, width, height):
    if not (fingers.get("index") and fingers.get("middle") and
            not fingers.get("ring") and not fingers.get("pinky")):
        return None
    gap = math.hypot((hand[8].x-hand[12].x)*width,
                     (hand[8].y-hand[12].y)*height)
    scale = max(24.0, math.hypot((hand[0].x-hand[9].x)*width,
                                (hand[0].y-hand[9].y)*height))
    if gap <= max(7.0, scale*.115):
        return "CROSS"
    if gap >= scale*.17:
        return "PEACE"
    return None


class MagicFX:
    DOMAIN_HOLD_SECONDS = .85
    DOMAIN_DURATION_SECONDS = 7.2
    DOMAIN_COOLDOWN_SECONDS = 2.0

    def __init__(self, width=640, height=480):
        self.width, self.height = int(width), int(height)
        self.path = deque(maxlen=64)
        self.last_circle_cast = -10.0
        self.spark_until = 0.0
        self.spark_center = (self.width//2, self.height//2)
        self.spark_radius = 65.0
        self.domain_since = None
        self.domain_hold_since = None
        self.domain_latched = False
        self.domain_cooldown_until = 0.0
        rng = random.Random(73191)
        self.stars = [(rng.uniform(0, math.tau), rng.random(),
                       rng.uniform(.65, 1), rng.uniform(0, math.tau))
                      for _ in range(150)]
        self.paint_splats = [(rng.random(), rng.random(),
                              rng.uniform(.045, .105), rng.uniform(0, .62),
                              rng.uniform(-1, 1)) for _ in range(58)]

    def reset(self):
        self.path.clear(); self.spark_until = 0.0
        self.domain_since = None; self.domain_hold_since = None
        self.domain_latched = False

    def update_peace(self, peace_points, now):
        # Kept for compatibility with existing callers. Eraser uses Peace separately.
        if not peace_points:
            if self.path and now-self.path[-1][0] > .22: self.path.clear()
            return False
        x = sum(p[0] for p in peace_points)/len(peace_points)
        y = sum(p[1] for p in peace_points)/len(peace_points)
        self.path.append((now, x, y))
        while self.path and now-self.path[0][0] > 1.65: self.path.popleft()
        if len(self.path) < 16 or now-self.last_circle_cast < .75: return False
        pts = list(self.path)
        if pts[-1][0]-pts[0][0] < .42: return False
        xs = np.asarray([p[1] for p in pts], np.float32)
        ys = np.asarray([p[2] for p in pts], np.float32)
        cx, cy = float(xs.mean()), float(ys.mean())
        radii = np.hypot(xs-cx, ys-cy); radius = float(radii.mean())
        if radius < 18 or radius > min(self.width, self.height)*.34: return False
        if float(np.std(radii))/max(radius, 1) > .48: return False
        angles = np.arctan2(ys-cy, xs-cx)
        d = np.diff(angles); d = (d+math.pi)%math.tau-math.pi
        if abs(float(np.sum(d))) < 5: return False
        self.last_circle_cast = now; self.spark_until = now+1.65
        self.spark_center = (int(cx), int(cy)); self.spark_radius = radius
        self.path.clear(); return True

    def update_domain(self, cross_detected, now):
        if not cross_detected:
            self.domain_hold_since = None; self.domain_latched = False
            return False
        if self.domain_hold_since is None: self.domain_hold_since = now
        if (not self.domain_latched and self.domain_since is None and
            now >= self.domain_cooldown_until and
            now-self.domain_hold_since >= self.DOMAIN_HOLD_SECONDS):
            self.domain_since = now; self.domain_latched = True
            self.path.clear(); self.spark_until = 0.0
            return True
        return False

    def domain_active(self, now):
        if self.domain_since is None: return False
        if now-self.domain_since >= self.DOMAIN_DURATION_SECONDS:
            self.domain_since = None
            self.domain_cooldown_until = now+self.DOMAIN_COOLDOWN_SECONDS
            return False
        return True

    def render_peace(self, frame, peace_points, now):
        # Legacy spark renderer retained; the Peace sign is not a Magic trigger.
        if now >= self.spark_until: return frame
        fade = _clamp((self.spark_until-now)/.42)
        cx, cy = self.spark_center; r = int(self.spark_radius)
        for k, scale in enumerate((.72, 1, 1.24)):
            cv2.ellipse(frame, (cx, cy), (int(r*scale), int(r*scale*.78)),
                        0, int(now*180+k*40), int(now*180+k*40+220),
                        (int(220*fade), int(235*fade), int(255*fade)), 2, cv2.LINE_AA)
        return frame

    def render_domain(self, camera_frame, now):
        h, w = camera_frame.shape[:2]; cx, cy = w//2, h//2
        t = max(0.0, now-(self.domain_since if self.domain_since is not None else now))
        duration = self.DOMAIN_DURATION_SECONDS
        opacity = min(_clamp(t/.42), _clamp((duration-t)/.42))
        yy, xx = np.mgrid[0:h, 0:w]
        nx=(xx-cx)/(w*.72); ny=(yy-cy)/(h*.72)
        rad=np.sqrt(nx*nx+ny*ny)
        halo=np.exp(-((rad-.48)/.27)**2)
        scene=np.zeros((h,w,3),np.uint8)
        glow=np.clip(2+halo*15,0,255).astype(np.uint8)
        scene[:]=glow[...,None]

        # Travel through successive colourful starfields, then decelerate into the void.
        travel=_clamp(t/2.35); rush=(1-travel)**1.1
        palette=((255,75,30),(35,90,255),(220,65,190),(245,235,220),(255,150,45))
        maxr=math.hypot(w,h)*.72
        for i,(a0,p0,b,phase) in enumerate(self.stars):
            a=a0 + t*(.75+(i%9)*.055) + math.sin(t*.8+phase)*.16
            depth=(p0+t*(.62+(i%7)*.09))%1
            radius=20+depth*maxr
            x=cx+math.cos(a)*radius; y=cy+math.sin(a)*radius*.76
            tail=4+rush*(18+depth*130)
            x1=int(x-math.cos(a)*tail); y1=int(y-math.sin(a)*tail*.76)
            col=palette[(i//9)%len(palette)]
            strength=.35+.65*b
            color=tuple(int(c*strength*(.55+.45*rush)) for c in col)
            cv2.line(scene,(x1,y1),(int(x),int(y)),color,1 if i%4 else 2,cv2.LINE_AA)
            if i%13==0:
                cv2.circle(scene,(int(x),int(y)),1,(245,245,255),-1,cv2.LINE_AA)

        # Layered warped galaxy bands, with red/blue/violet light trails.
        spin=t*(1.9+1.2*(1-travel))
        arm_cols=((255,90,35),(45,85,255),(210,75,205),(235,235,255))
        for arm in range(4):
            pts=[]
            for j in range(100):
                q=j/99
                ang=spin+arm*math.tau/4+q*5.4+math.sin(q*8+t*1.8)*.12
                rr=45+q*min(w,h)*.62
                pts.append((int(cx+math.cos(ang)*rr),int(cy+math.sin(ang)*rr*.70)))
            col=arm_cols[arm]
            for j in range(1,len(pts)):
                f=.18+.72*j/len(pts)
                c=tuple(int(v*f) for v in col)
                cv2.line(scene,pts[j-1],pts[j],c,2 if arm==0 else 1,cv2.LINE_AA)

        # Infinite Void motif: white circular ring, black outside/centre,
        # and a broad feathered white aura. Not an astrophysical accretion disk.
        pulse=1.0+.018*math.sin(t*5.5)
        radius=int(min(w,h)*.145*pulse)
        aura=np.zeros((h,w),np.uint8)
        cv2.circle(aura,(cx,cy),int(radius*1.85),255,-1,cv2.LINE_AA)
        aura=cv2.GaussianBlur(aura,(0,0),max(8,int(radius*.42)))
        a=(aura.astype(np.float32)/255*.42)[...,None]
        scene=np.clip(scene.astype(np.float32)*(1-a)+255*a,0,255).astype(np.uint8)
        cv2.circle(scene,(cx,cy),radius+5,(255,255,255),2,cv2.LINE_AA)
        cv2.circle(scene,(cx,cy),radius,(255,255,255),max(3,int(radius*.075)),cv2.LINE_AA)
        cv2.circle(scene,(cx,cy),int(radius*.84),(0,0,0),-1,cv2.LINE_AA)
        cv2.circle(scene,(cx,cy),int(radius*.80),(3,3,5),2,cv2.LINE_AA)
        # A faint outer ring breathes into the black field.
        cv2.circle(scene,(cx,cy),int(radius*1.20),(185,185,195),1,cv2.LINE_AA)

        # Preserve the signature white paint-splatter finale.
        paint_t=_clamp((t-1.35)/5.15)
        if paint_t>0:
            for u,v,size,delay,drift in self.paint_splats:
                growth=_clamp((paint_t-delay)/max(.12,.88-delay))
                if growth<=0: continue
                px=int(u*w+math.sin(t*1.7+drift*5)*9*growth)
                py=int(v*h+math.cos(t*1.3+drift*4)*7*growth)
                r=max(1,int(size*max(w,h)*(.20+growth*1.9)))
                cv2.circle(scene,(px,py),r,(245,247,250),-1,cv2.LINE_AA)
                for lobe in range(5):
                    ang=lobe*math.tau/5+drift+t*.16
                    reach=r*(.58+.20*math.sin(lobe*2.7+drift))
                    lx=int(px+math.cos(ang)*reach); ly=int(py+math.sin(ang)*reach)
                    lr=max(1,int(r*(.22+.08*(lobe%3))))
                    cv2.circle(scene,(lx,ly),lr,(250,250,252),-1,cv2.LINE_AA)
                    if lobe%2==0 and growth>.35:
                        end=(int(lx+math.cos(ang)*r*.48),int(ly+math.sin(ang)*r*.48))
                        cv2.line(scene,(lx,ly),end,(250,250,252),max(2,lr//2),cv2.LINE_AA)
            wash=_clamp((paint_t-.78)/.22)
            if wash>0: _blend(scene,np.full_like(scene,255),wash)
        _blend(camera_frame,scene,opacity)
        return camera_frame

    def update(self, frame, peace_hands, cross_active, now):
        self.update_domain(bool(cross_active),now)
        if self.domain_active(now): self.render_domain(frame,now)
        return frame


MagicEffects = MagicFX
