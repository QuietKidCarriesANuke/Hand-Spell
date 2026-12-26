"""HANDSPELL magic-mode visual effects: mystic circle sparks and Infinite Void.

Designed for the project's 640x480 OpenCV frame and low-to-mid-range CPUs.
"""
from collections import deque
import math
import random

import cv2
import numpy as np


def _clamp(value, low=0.0, high=1.0):
    return max(low, min(high, value))


def _blend(frame, overlay, alpha):
    alpha = _clamp(alpha)
    if alpha >= 0.999:
        frame[:] = overlay
    elif alpha > 0.001:
        cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)


def classify_magic_pose(hand, fingers, width, height):
    """Return CROSS, PEACE, or None using IMAGE landmarks (not world points).

    A deliberate CROSS requires the index/middle tips to be very close.
    A PEACE sign requires a clearly separated V. The gap between thresholds
    is intentionally neutral to prevent accidental domain activation.
    """
    if not (fingers.get("index") and fingers.get("middle")
            and not fingers.get("ring") and not fingers.get("pinky")):
        return None

    dx = (hand[8].x - hand[12].x) * width
    dy = (hand[8].y - hand[12].y) * height
    gap = math.hypot(dx, dy)
    palm_dx = (hand[0].x - hand[9].x) * width
    palm_dy = (hand[0].y - hand[9].y) * height
    hand_scale = max(24.0, math.hypot(palm_dx, palm_dy))

    if gap <= max(7.0, hand_scale * 0.115):
        return "CROSS"
    if gap >= hand_scale * 0.17:
        return "PEACE"
    return None


class MagicFX:
    """Stateful, lightweight effects for peace-circle sparks and Domain Expansion."""

    DOMAIN_HOLD_SECONDS = 0.85
    DOMAIN_DURATION_SECONDS = 7.2
    DOMAIN_COOLDOWN_SECONDS = 2.0

    def __init__(self, width=640, height=480):
        self.width = int(width)
        self.height = int(height)
        self.path = deque(maxlen=64)
        self.last_circle_cast = -10.0
        self.spark_until = 0.0
        self.spark_center = (self.width // 2, self.height // 2)
        self.spark_radius = 65.0
        self.domain_since = None
        self.domain_hold_since = None
        self.domain_latched = False
        self.domain_cooldown_until = 0.0
        rng = random.Random(73191)
        self.stars = [
            (rng.uniform(0, math.tau), rng.uniform(0.0, 1.0),
             rng.uniform(0.65, 1.0), rng.uniform(0.0, math.tau))
            for _ in range(115)
        ]
        # Fixed splatter layout keeps the white-paint finale deterministic.
        self.paint_splats = [
            (rng.uniform(0.0, 1.0), rng.uniform(0.0, 1.0),
             rng.uniform(0.045, 0.105), rng.uniform(0.0, 0.62),
             rng.uniform(-1.0, 1.0))
            for _ in range(58)
        ]

    def reset(self):
        self.path.clear()
        self.spark_until = 0.0
        self.domain_since = None
        self.domain_hold_since = None
        self.domain_latched = False

    def update_peace(self, peace_points, now):
        """Detect a real circular hand movement while a peace sign is held."""
        if not peace_points:
            if self.path and now - self.path[-1][0] > 0.22:
                self.path.clear()
            return False

        # Use the midpoint between index and middle fingertips as the cursor.
        x = sum(p[0] for p in peace_points) / len(peace_points)
        y = sum(p[1] for p in peace_points) / len(peace_points)
        self.path.append((now, x, y))
        while self.path and now - self.path[0][0] > 1.65:
            self.path.popleft()

        if len(self.path) < 16 or now - self.last_circle_cast < 0.75:
            return False
        pts = list(self.path)
        duration = pts[-1][0] - pts[0][0]
        if duration < 0.42:
            return False

        xs = np.asarray([p[1] for p in pts], dtype=np.float32)
        ys = np.asarray([p[2] for p in pts], dtype=np.float32)
        cx, cy = float(xs.mean()), float(ys.mean())
        radii = np.hypot(xs - cx, ys - cy)
        radius = float(np.mean(radii))
        if radius < 18.0 or radius > min(self.width, self.height) * 0.34:
            return False
        if float(np.std(radii)) / max(radius, 1.0) > 0.48:
            return False

        angles = np.arctan2(ys - cy, xs - cx)
        deltas = np.diff(angles)
        deltas = (deltas + math.pi) % math.tau - math.pi
        winding = abs(float(np.sum(deltas)))
        if winding < 5.0:
            return False

        self.last_circle_cast = now
        self.spark_until = now + 1.65
        self.spark_center = (int(cx), int(cy))
        self.spark_radius = radius
        self.path.clear()
        return True

    def update_domain(self, cross_detected, now):
        """Require one sustained, clearly crossed-finger sign to activate."""
        if not cross_detected:
            self.domain_hold_since = None
            self.domain_latched = False
            return False

        if self.domain_hold_since is None:
            self.domain_hold_since = now
        if (not self.domain_latched and self.domain_since is None
                and now >= self.domain_cooldown_until
                and now - self.domain_hold_since >= self.DOMAIN_HOLD_SECONDS):
            self.domain_since = now
            self.domain_latched = True
            self.path.clear()
            self.spark_until = 0.0
            return True
        return False

    def domain_active(self, now):
        if self.domain_since is None:
            return False
        if now - self.domain_since >= self.DOMAIN_DURATION_SECONDS:
            self.domain_since = None
            self.domain_cooldown_until = now + self.DOMAIN_COOLDOWN_SECONDS
            return False
        return True

    def render_peace(self, frame, peace_points, now):
        """Draw Doctor-Strange-inspired amber rings and moving sparks."""
        if now >= self.spark_until:
            return frame
        remaining = self.spark_until - now
        fade = _clamp(remaining / 0.42)
        cx, cy = self.spark_center
        base = self.spark_radius
        spin = now * 4.8
        gold = (25, 155, 255)       # BGR amber
        bright = (130, 220, 255)
        pale = (220, 245, 255)

        # Several rotating concentric rings, broken into arc segments.
        for ring, scale in enumerate((0.72, 1.0, 1.24)):
            radius = max(8, int(base * scale))
            color = tuple(int(c * fade) for c in (gold if ring != 1 else bright))
            thickness = 2 if ring == 1 else 1
            for arc in range(4):
                start = int((spin * (1 if ring % 2 == 0 else -1)
                             + arc * 90 + ring * 23) % 360)
                cv2.ellipse(frame, (cx, cy), (radius, int(radius * 0.78)),
                            0, start, start + 56, color, thickness, cv2.LINE_AA)

        # Fine radial marks and rotating rune-like diamonds.
        for i in range(24):
            angle = spin * (-0.35 if i % 2 else 0.55) + i * math.tau / 24
            inner = base * 0.82
            outer = base * (0.91 if i % 3 else 1.10)
            p1 = (int(cx + math.cos(angle) * inner),
                  int(cy + math.sin(angle) * inner * 0.78))
            p2 = (int(cx + math.cos(angle) * outer),
                  int(cy + math.sin(angle) * outer * 0.78))
            cv2.line(frame, p1, p2, tuple(int(c * fade) for c in gold), 1, cv2.LINE_AA)
            if i % 3 == 0:
                r = 4
                px, py = p2
                diamond = np.array([[px, py-r], [px+r, py], [px, py+r], [px-r, py]], np.int32)
                cv2.polylines(frame, [diamond], True,
                              tuple(int(c * fade) for c in bright), 1, cv2.LINE_AA)

        # Sparks orbit and shoot off the outer ring.
        for i in range(52):
            angle = spin * 0.8 + i * math.tau / 52
            pulse = 0.72 + 0.28 * math.sin(now * 17.0 + i * 2.1)
            radius = base * (0.90 + 0.23 * math.sin(now * 5.5 + i))
            x = int(cx + math.cos(angle) * radius)
            y = int(cy + math.sin(angle) * radius * 0.78)
            size = 1 + int(2 * pulse)
            color = pale if i % 5 == 0 else bright
            cv2.circle(frame, (x, y), size, tuple(int(c * fade) for c in color), -1, cv2.LINE_AA)
            if i % 4 == 0:
                tail = (int(x - math.cos(angle) * 10), int(y - math.sin(angle) * 8))
                cv2.line(frame, tail, (x, y), tuple(int(c * fade) for c in gold), 1, cv2.LINE_AA)

        # Finger-tip sparks: only appear while the circle effect is alive.
        for tx, ty in peace_points:
            for i in range(9):
                angle = now * 9.0 + i * math.tau / 9
                reach = 7 + (i % 3) * 5
                x = int(tx + math.cos(angle) * reach)
                y = int(ty + math.sin(angle) * reach)
                cv2.line(frame, (x-2, y-2), (x+2, y+2), pale, 1, cv2.LINE_AA)
                cv2.line(frame, (x-2, y+2), (x+2, y-2), gold, 1, cv2.LINE_AA)
        return frame

    def render_domain(self, camera_frame, now):
        """Render gravity-tunnel entry, monochrome black hole, and white-paint finale."""
        h, w = camera_frame.shape[:2]
        cx, cy = w // 2, h // 2
        t = max(0.0, now - (self.domain_since or now))
        duration = self.DOMAIN_DURATION_SECONDS
        fade_in = _clamp(t / 0.55)
        fade_out = _clamp((duration - t) / 0.55)
        opacity = min(fade_in, fade_out)

        # Monochrome deep-space base: black, charcoal, silver and white.
        y_grid, x_grid = np.mgrid[0:h, 0:w]
        nx = (x_grid - cx) / max(1.0, w * 0.72)
        ny = (y_grid - cy) / max(1.0, h * 0.72)
        radial = np.sqrt(nx * nx + ny * ny)
        nebula = np.exp(-((radial - 0.48) / 0.28) ** 2)
        scene = np.zeros((h, w, 3), dtype=np.uint8)
        base_glow = np.clip(3 + nebula * 20, 0, 255).astype(np.uint8)
        scene[:, :, 0] = base_glow
        scene[:, :, 1] = base_glow
        scene[:, :, 2] = base_glow

        # GRAVITY TRAVEL: fast star streaks rush through a curved tunnel
        # toward the singularity, then settle into the orbiting galaxy.
        travel = _clamp(t / 1.55)
        travel_strength = (1.0 - travel) ** 1.35
        max_radius = math.hypot(w, h) * 0.72
        for index, (angle0, phase0, brightness, phase) in enumerate(self.stars):
            angle = angle0 + t * (0.50 + (index % 7) * 0.075)
            depth = (phase0 + t * (0.95 + (index % 5) * 0.12)) % 1.0
            radius = 24 + depth * max_radius
            tail_len = 5 + travel_strength * (24 + depth * 115)
            x = cx + math.cos(angle) * radius
            y = cy + math.sin(angle) * radius * 0.72
            x1 = int(x - math.cos(angle) * tail_len)
            y1 = int(y - math.sin(angle) * tail_len * 0.72)
            x2, y2 = int(x), int(y)
            glow = int(55 + 190 * brightness * (0.42 + 0.58 * travel_strength))
            cv2.line(scene, (x1, y1), (x2, y2), (glow, glow, glow),
                     1 if index % 4 else 2, cv2.LINE_AA)

        # Bright, warped spiral arms form a monochrome accretion flow.
        spin = t * 2.8
        for arm in range(3):
            points = []
            for step in range(112):
                q = step / 111.0
                angle = spin + arm * math.tau / 3 + q * 5.1
                radius = 64 + q * min(w, h) * 0.55
                points.append((int(cx + math.cos(angle) * radius),
                               int(cy + math.sin(angle) * radius * 0.70)))
            for j in range(1, len(points)):
                intensity = int(35 + 175 * (j / len(points)))
                cv2.line(scene, points[j-1], points[j],
                         (intensity, intensity, intensity), 2 if arm == 0 else 1, cv2.LINE_AA)

        # A genuinely black event horizon surrounded by a white photon ring
        # and a silver accretion disk. No red or purple portal colours.
        disk_angle = -12 + math.sin(t * 0.8) * 3
        cv2.ellipse(scene, (cx, cy), (91, 34), disk_angle, 0, 360,
                    (75, 75, 75), 18, cv2.LINE_AA)
        cv2.ellipse(scene, (cx, cy), (78, 29), disk_angle, 0, 360,
                    (155, 155, 155), 8, cv2.LINE_AA)
        cv2.ellipse(scene, (cx, cy), (66, 24), disk_angle, 0, 360,
                    (238, 238, 238), 3, cv2.LINE_AA)
        cv2.circle(scene, (cx, cy), 54, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(scene, (cx, cy), 56, (8, 8, 8), 2, cv2.LINE_AA)
        halo = 62 + int(2 * math.sin(t * 8.0))
        cv2.circle(scene, (cx, cy), halo, (205, 205, 205), 2, cv2.LINE_AA)
        cv2.ellipse(scene, (cx, cy), (70, 25), disk_angle, 0, 360,
                    (225, 225, 225), 1, cv2.LINE_AA)

        # White paint begins splattering over the galaxy, then spreads until
        # the entire frame is white. The fully-white beat is the spell ending.
        paint_t = _clamp((t - 1.35) / 5.15)
        if paint_t > 0.0:
            for u, v, size, delay, drift in self.paint_splats:
                growth = _clamp((paint_t - delay) / max(0.12, 0.88 - delay))
                if growth <= 0.0:
                    continue
                px = int(u * w + math.sin(t * 1.7 + drift * 5.0) * 9 * growth)
                py = int(v * h + math.cos(t * 1.3 + drift * 4.0) * 7 * growth)
                radius = max(1, int(size * max(w, h) * (0.20 + growth * 1.9)))
                cv2.circle(scene, (px, py), radius, (245, 247, 250), -1, cv2.LINE_AA)
                # Uneven lobes and short drips make it read as splattered paint.
                for lobe in range(5):
                    angle = (lobe * math.tau / 5.0) + drift + t * 0.16
                    reach = radius * (0.58 + 0.20 * math.sin(lobe * 2.7 + drift))
                    lx = int(px + math.cos(angle) * reach)
                    ly = int(py + math.sin(angle) * reach)
                    lr = max(1, int(radius * (0.22 + 0.08 * (lobe % 3))))
                    cv2.circle(scene, (lx, ly), lr, (250, 250, 252), -1, cv2.LINE_AA)
                    if lobe % 2 == 0 and growth > 0.35:
                        end = (int(lx + math.cos(angle) * radius * 0.48),
                               int(ly + math.sin(angle) * radius * 0.48))
                        cv2.line(scene, (lx, ly), end, (250, 250, 252),
                                 max(2, lr // 2), cv2.LINE_AA)

            # A final broad white wash closes the remaining gaps. It reaches
            # 100% before the effect timer expires, then the camera returns.
            wash = _clamp((paint_t - 0.78) / 0.22)
            if wash > 0.0:
                white = np.full_like(scene, 255)
                _blend(scene, white, wash)

        # Transition from live camera to the void, and back again.
        _blend(camera_frame, scene, opacity)
        return camera_frame


    def update(self, frame, peace_hands, cross_active, now):
        """Compatibility entry point used by main.py; update and render effects."""
        peace_points = []
        for _slot, tips, _palm in (peace_hands or []):
            if tips:
                peace_points.extend(tips)
        # Peace-sign sparks are intentionally disabled. Peace belongs to the
        # separate ERASER mode; Magic Mode only listens for the original CROSS.
        self.update_domain(bool(cross_active), now)
        if self.domain_active(now):
            self.render_domain(frame, now)
        return frame


# main.py's public name; retain MagicFX for older imports.
MagicEffects = MagicFX
