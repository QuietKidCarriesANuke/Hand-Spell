"""Particle field for PARTICLES mode.

A grid of glowing dots fills the screen. Hands pull the dots into swirling
streams. Closing a hand pulls the dots in harder, in a smooth line from open
to closed. A pinch that drags leaves a lasting gravitational dent. With no
hand, the dots settle back into the grid.
"""

import math
import time

import cv2
import numpy as np

PARTICLE_SPACING = 16
PARTICLE_SWIRL_SPEED = 10.0
PARTICLE_INFLOW = 2.2
PARTICLE_STEER = 0.14
PARTICLE_REACH = 190.0
PARTICLE_CORE = 46.0
PARTICLE_CORE_PUSH = 4.0
PARTICLE_DAMPING = 0.90
PARTICLE_HOME_PULL = 0.012
PARTICLE_MAX_SPEED = 14.0
PARTICLE_STREAK_SPEED = 2.5
# Fist attraction scales with how closed the hand is (0..1).
PARTICLE_FIST_CORE = 22.0
PARTICLE_FIST_PULL = 0.34
PARTICLE_FIST_PULL_MAX = 16.0
PARTICLE_FIST_ORBIT = 9.0
PARTICLE_FIST_STEER = 0.28
PARTICLE_FIST_DAMPING = 0.94
PARTICLE_FIST_MAX_SPEED = 30.0
PARTICLE_TWINKLE_SPEED = 3.6
PARTICLE_COLORS = (
    (150, 55, 25),
    (255, 110, 45),
    (255, 190, 70),
    (255, 245, 130),
    (225, 255, 210),
    (255, 225, 255),
    (255, 255, 255),
)


class ParticleField:
    """Grid of particles that swirl around hands and dents."""

    def __init__(self, width=640, height=480):
        self.width = int(width)
        self.height = int(height)
        xs = np.arange(PARTICLE_SPACING // 2, self.width, PARTICLE_SPACING,
                       dtype=np.float32)
        ys = np.arange(PARTICLE_SPACING // 2, self.height, PARTICLE_SPACING,
                       dtype=np.float32)
        grid_x, grid_y = np.meshgrid(xs, ys)
        self.home = np.stack(
            [grid_x.ravel(), grid_y.ravel()], axis=1
        ).astype(np.float32)
        self.count = self.home.shape[0]
        self.pos = self.home.copy()
        self.prev = self.home.copy()
        self.vel = np.zeros_like(self.home)
        rng = np.random.default_rng(7)
        self.bias = rng.uniform(0.65, 1.35, size=self.count).astype(np.float32)
        self.phase = rng.uniform(0.0, math.tau, size=self.count).astype(np.float32)
        self.fist_points = []   # (x, y, closedness)
        self.now = 0.0

    def reset(self):
        self.pos[:] = self.home
        self.prev[:] = self.home
        self.vel[:] = 0.0
        self.fist_points = []

    def update(self, dt, hands, now=0.0, strengths=None,
               closedness=None):
        """Step the physics.

        hands: list of (x, y) palm points.
        strengths: pull power per hand.
        closedness: 0..1 per hand, how closed the hand is.
        """
        self.now = now
        step = max(0.0, min(dt * 60.0, 2.5))
        self.prev[:] = self.pos

        if closedness is None:
            closedness = [0.0] * len(hands)
        max_closed = max(closedness) if closedness else 0.0
        self.fist_points = []
        for index, (hx, hy) in enumerate(hands):
            c = closedness[index] if index < len(closedness) else 0.0
            if c > 0.05:
                self.fist_points.append((float(hx), float(hy), float(c)))

        home_pull = PARTICLE_HOME_PULL * (1.0 - max_closed * 0.9)
        force_x = (self.home[:, 0] - self.pos[:, 0]) * home_pull
        force_y = (self.home[:, 1] - self.pos[:, 1]) * home_pull
        force_x += np.sin(now * 0.7 + self.phase) * 0.06
        force_y += np.cos(now * 0.6 + self.phase) * 0.06

        for index, (hx, hy) in enumerate(hands):
            power = 1.0
            if strengths is not None and index < len(strengths):
                power = float(strengths[index])
            dx = self.pos[:, 0] - hx
            dy = self.pos[:, 1] - hy
            dist = np.sqrt(dx * dx + dy * dy) + 1e-3
            reach = PARTICLE_REACH * min(1.35, 0.82 + 0.18 * power)
            falloff = np.clip(1.0 - dist / reach, 0.0, 1.0) ** 1.1
            if not np.any(falloff > 0.0):
                continue
            ux, uy = dx / dist, dy / dist
            spin = PARTICLE_SWIRL_SPEED * falloff * self.bias * power
            pull = PARTICLE_INFLOW * falloff * power
            target_x = -uy * spin - ux * pull
            target_y = ux * spin - uy * pull
            steer = PARTICLE_STEER * falloff * min(power, 1.6)
            force_x += (target_x - self.vel[:, 0]) * steer
            force_y += (target_y - self.vel[:, 1]) * steer
            core = dist < PARTICLE_CORE
            if np.any(core):
                push = (1.0 - dist[core] / PARTICLE_CORE) * PARTICLE_CORE_PUSH
                force_x[core] += ux[core] * push
                force_y[core] += uy[core] * push

            c = closedness[index] if (closedness is not None
                                     and index < len(closedness)) else 0.0
            if c > 0.05:
                # Linear attraction that grows with closedness.
                fx = hx
                fy = hy
                dx = fx - self.pos[:, 0]
                dy = fy - self.pos[:, 1]
                dist = np.sqrt(dx * dx + dy * dy) + 1e-3
                ux, uy = dx / dist, dy / dist
                orbit_radius = PARTICLE_FIST_CORE * self.bias
                pull_strength = c
                radial = np.where(
                    dist > orbit_radius,
                    np.minimum(dist * PARTICLE_FIST_PULL * pull_strength,
                               PARTICLE_FIST_PULL_MAX * pull_strength),
                    -(orbit_radius - dist) * 1.1 * pull_strength,
                )
                spin = PARTICLE_FIST_ORBIT * self.bias * pull_strength
                target_x = ux * radial - uy * spin
                target_y = uy * radial + ux * spin
                steer = PARTICLE_FIST_STEER * pull_strength
                force_x += (target_x - self.vel[:, 0]) * steer
                force_y += (target_y - self.vel[:, 1]) * steer

        damping = (PARTICLE_FIST_DAMPING if max_closed > 0.05
                   else PARTICLE_DAMPING) ** step
        if max_closed > 0.05:
            damping = (PARTICLE_FIST_DAMPING * max_closed
                       + PARTICLE_DAMPING * (1.0 - max_closed)) ** step
        self.vel[:, 0] = (self.vel[:, 0] + force_x * step) * damping
        self.vel[:, 1] = (self.vel[:, 1] + force_y * step) * damping
        speed = np.hypot(self.vel[:, 0], self.vel[:, 1])
        fast = max_closed > 0.5
        max_speed = (PARTICLE_FIST_MAX_SPEED if fast
                     else PARTICLE_MAX_SPEED)
        over = speed > max_speed
        if np.any(over):
            scale = max_speed / speed[over]
            self.vel[over, 0] *= scale
            self.vel[over, 1] *= scale
        self.pos[:, 0] = np.clip(self.pos[:, 0] + self.vel[:, 0] * step,
                                 0, self.width - 1)
        self.pos[:, 1] = np.clip(self.pos[:, 1] + self.vel[:, 1] * step,
                                 0, self.height - 1)

    def render(self, frame, now=0.0):
        speed = np.hypot(self.vel[:, 0], self.vel[:, 1])
        levels = len(PARTICLE_COLORS) - 1
        top = PARTICLE_MAX_SPEED * 0.55
        buckets = np.clip((speed * levels / top).astype(np.int32), 0, levels)
        twinkle = 0.72 + 0.28 * np.sin(now * PARTICLE_TWINKLE_SPEED + self.phase)
        pos = self.pos.astype(np.int32)
        prev = self.prev.astype(np.int32)
        for index in range(self.count):
            level = int(buckets[index])
            base = PARTICLE_COLORS[level]
            bright = float(twinkle[index])
            color = (
                min(255, int(base[0] * bright)),
                min(255, int(base[1] * bright)),
                min(255, int(base[2] * bright)),
            )
            x, y = int(pos[index][0]), int(pos[index][1])
            if speed[index] > PARTICLE_STREAK_SPEED:
                px, py = int(prev[index][0]), int(prev[index][1])
                if level >= 4:
                    glow = (base[0] // 3, base[1] // 3, base[2] // 3)
                    cv2.line(frame, (px, py), (x, y), glow,
                             4 if level >= 5 else 3, cv2.LINE_AA)
                cv2.line(frame, (px, py), (x, y), color,
                         2 if level >= 4 else 1, cv2.LINE_AA)
            else:
                radius = 2 if level >= 2 else 1
                if level >= 4:
                    glow = (base[0] // 3, base[1] // 3, base[2] // 3)
                    cv2.circle(frame, (x, y), radius + 3, glow, -1, cv2.LINE_AA)
                cv2.circle(frame, (x, y), radius, color, -1, cv2.LINE_AA)
        # Dents are invisible: only the gathered particles show them.
        # Bright pulsing core while a hand is closed.
        for fx, fy, c in self.fist_points:
            if c < 0.3:
                continue
            pulse = 0.5 + 0.5 * math.sin(now * 9.0)
            ring = int(PARTICLE_FIST_CORE + 8 + pulse * 7)
            cv2.circle(frame, (int(fx), int(fy)), ring + 7,
                       (120, 60, 25), 3, cv2.LINE_AA)
            cv2.circle(frame, (int(fx), int(fy)), ring,
                       (255, 235, 150), 2, cv2.LINE_AA)
            cv2.circle(frame, (int(fx), int(fy)), 4,
                       (255, 255, 255), -1, cv2.LINE_AA)
