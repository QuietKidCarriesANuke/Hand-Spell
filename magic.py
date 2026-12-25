import math
import random

import cv2
import numpy as np

# Spell animations for MAGIC mode. Every effect is a pure function of time,
# so the drawing stays smooth and needs no per-particle state. Particle tables
# are made once at cast time to keep the frame loop cheap.
SPELL_DURATIONS = {
    "FIREBALL": 1.0,
    "SHIELD": 1.5,
    "LIGHTNING": 0.5,
    "FROST": 1.4,
    "ARCANE ORB": 1.2,
    "SPARK RING": 1.2,
    # Two-hand combo spells (renderers live in combo.py).
    "INFERNO WAVE": 1.9,
    "PLASMA STORM": 1.7,
    "METEOR SHOWER": 2.0,
    "SUPERNOVA": 2.2,
    "GLACIER AEGIS": 2.0,
    "BLIZZARD STRIKE": 1.8,
    "FROZEN SINGULARITY": 2.2,
    "TESLA DOME": 1.9,
    "ASTRAL GATE": 2.2,
    "STARFALL": 2.0,
}

# Combo spell modules add their renderers and particle builders here.
PART_BUILDERS = {}


def _fade(color, factor):
    factor = max(0.0, min(1.0, factor))
    return (int(color[0] * factor), int(color[1] * factor),
            int(color[2] * factor))


def _ease_out(value):
    value = max(0.0, min(1.0, value))
    return 1.0 - (1.0 - value) ** 3


def _polygon_points(center, radius, sides, rotation):
    cx, cy = center
    step = math.tau / sides
    return [
        (int(cx + math.cos(rotation + i * step) * radius),
         int(cy + math.sin(rotation + i * step) * radius))
        for i in range(sides)
    ]


def _blend_tint(frame, x1, y1, mask, color, alpha):
    """Mix a color into the frame at (x1, y1) using a 0..255 mask."""
    height, width = frame.shape[:2]
    y2 = min(height, y1 + mask.shape[0])
    x2 = min(width, x1 + mask.shape[1])
    if x1 >= x2 or y1 >= y2:
        return
    mask = mask[:y2 - y1, :x2 - x1]
    blend = (mask.astype(np.float32) / 255.0)[..., None] * alpha
    roi = frame[y1:y2, x1:x2].astype(np.float32)
    tint = np.array(color, dtype=np.float32)
    frame[y1:y2, x1:x2] = np.clip(
        roi * (1.0 - blend) + tint * blend, 0, 255
    ).astype(np.uint8)


def _shade_polygon(frame, points, color, alpha):
    """Translucent tinted fill inside a polygon (clipped to the frame)."""
    if alpha <= 0.01 or len(points) < 3:
        return
    height, width = frame.shape[:2]
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x1, y1 = max(0, min(xs) - 1), max(0, min(ys) - 1)
    x2, y2 = min(width, max(xs) + 2), min(height, max(ys) + 2)
    if x1 >= x2 or y1 >= y2:
        return
    mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    shifted = np.array(
        [[p[0] - x1, p[1] - y1] for p in points], dtype=np.int32
    )
    cv2.fillPoly(mask, [shifted], 255, cv2.LINE_AA)
    _blend_tint(frame, x1, y1, mask, color, alpha)


def _sparkle(frame, center, size, color, angle=0.0, thickness=1):
    """Four-point star sparkle."""
    if size < 1.0:
        return
    cx, cy = center
    for cross in range(2):
        direction = angle + cross * math.pi / 2
        dx = math.cos(direction) * size
        dy = math.sin(direction) * size
        cv2.line(
            frame,
            (int(cx - dx), int(cy - dy)),
            (int(cx + dx), int(cy + dy)),
            color, thickness, cv2.LINE_AA,
        )


def _shade_circle(frame, center, radius, color, alpha):
    """Translucent tinted circle (clipped to the frame)."""
    if alpha <= 0.01 or radius <= 0:
        return
    height, width = frame.shape[:2]
    cx, cy = center
    x1, y1 = max(0, int(cx - radius)), max(0, int(cy - radius))
    x2 = min(width, int(cx + radius) + 1)
    y2 = min(height, int(cy + radius) + 1)
    if x1 >= x2 or y1 >= y2:
        return
    mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    cv2.circle(mask, (int(cx) - x1, int(cy) - y1), int(radius), 255, -1,
               cv2.LINE_AA)
    _blend_tint(frame, x1, y1, mask, color, alpha)


def _make_parts(spell, seed):
    """Random particle tables, built once when the spell is cast."""
    rng = random.Random(seed)
    if spell in PART_BUILDERS:
        return PART_BUILDERS[spell](rng)
    if spell == "FIREBALL":
        return {
            "sparks": [
                (rng.uniform(0.0, math.tau), rng.uniform(70.0, 190.0),
                 rng.choice((2, 3, 4)))
                for _ in range(34)
            ],
        }
    if spell == "FROST":
        return {
            "specks": [
                (rng.uniform(0.0, math.tau), rng.uniform(30.0, 80.0),
                 rng.choice((1, 2, 2)), rng.uniform(0.0, math.tau))
                for _ in range(18)
            ],
        }
    if spell == "ARCANE ORB":
        return {
            "sparkles": [
                (rng.uniform(0.0, math.tau), rng.uniform(34.0, 70.0),
                 rng.uniform(3.0, 6.0))
                for _ in range(6)
            ],
        }
    if spell == "SPARK RING":
        return {
            "sparks": [
                (rng.uniform(0.0, math.tau), rng.choice((2, 3)))
                for _ in range(40)
            ],
        }
    return {}


def _render_fireball(frame, origin, t, elapsed, seed, now, parts, anchors):
    ox, oy = origin
    heat = 1.0 - t
    burst = 190.0 * _ease_out(min(1.0, t / 0.45))
    _shade_circle(frame, origin,
                  int(24 + 78 * _ease_out(min(1.0, t / 0.5))),
                  (0, 90, 255), 0.22 * heat)
    # Small fireballs orbiting the blast.
    for flare in range(5):
        angle = seed * 0.9 + flare * math.tau / 5 + now * 2.4
        reach = 24.0 + 54.0 * _ease_out(min(1.0, t / 0.55))
        fx = int(ox + math.cos(angle) * reach)
        fy = int(oy + math.sin(angle) * reach)
        cv2.circle(frame, (fx, fy), int(6 * heat + 2),
                   _fade((0, 200, 255), heat), -1, cv2.LINE_AA)
        cv2.circle(frame, (fx, fy), int(3 * heat + 1),
                   _fade((180, 245, 255), heat), -1, cv2.LINE_AA)

    # Short starburst right after the cast.
    if t < 0.3:
        ray_t = t / 0.3
        ray_color = _fade((0, 200, 255), 1.0 - ray_t)
        for ray in range(10):
            angle = seed * 0.7 + ray * math.tau / 10
            inner = 18.0 + 70.0 * _ease_out(ray_t)
            outer = inner + 30.0 * (1.0 - ray_t) + 8.0
            cv2.line(
                frame,
                (int(ox + math.cos(angle) * inner),
                 int(oy + math.sin(angle) * inner)),
                (int(ox + math.cos(angle) * outer),
                 int(oy + math.sin(angle) * outer)),
                ray_color, 3, cv2.LINE_AA,
            )

    # Shockwave rings: orange, then deep red.
    for ring in range(2):
        radius = int(16 + burst * (1.0 + ring * 0.45))
        color = _fade((0, 140 + 60 * ring, 255),
                      heat * (0.9 - 0.3 * ring))
        cv2.circle(frame, (ox, oy), radius, color,
                   3 if ring == 0 else 2, cv2.LINE_AA)

    # Sparks fly out, cool down and fall with gravity.
    travel = _ease_out(min(1.0, t / 0.6))
    if t < 0.35:
        spark_color = (0, 220, 255)
    elif t < 0.7:
        spark_color = (0, 120, 255)
    else:
        spark_color = (0, 40, 210)
    spark_color = _fade(spark_color, min(1.0, heat * 1.4))
    for angle, speed, size in parts["sparks"]:
        x = ox + math.cos(angle) * speed * travel
        y = oy + math.sin(angle) * speed * travel + 210.0 * t * t
        cv2.circle(frame, (int(x), int(y)),
                   max(1, int(size * heat + 1)), spark_color, -1,
                   cv2.LINE_AA)

    # Flickering fire core.
    core = int(30 * heat ** 0.7)
    if core > 1:
        flicker = 0.85 + 0.15 * math.sin(now * 38.0)
        cv2.circle(frame, (ox, oy), int(core * 1.5 * flicker),
                   _fade((0, 70, 220), heat), -1, cv2.LINE_AA)
        cv2.circle(frame, (ox, oy), int(core * flicker),
                   _fade((0, 190, 255), heat), -1, cv2.LINE_AA)
        cv2.circle(frame, (ox, oy), max(1, int(core * 0.5 * flicker)),
                   _fade((225, 255, 255), min(1.0, heat * 1.4)),
                   -1, cv2.LINE_AA)


def _render_shield(frame, origin, t, elapsed, seed, now, parts, anchors):
    ox, oy = origin
    envelope = min(1.0, t * 8.0)
    fade_out = 1.0 if t < 0.7 else max(0.0, (1.0 - t) / 0.3)
    alpha = envelope * fade_out
    pulse = 1.0 + 0.06 * math.sin(now * 7.0)
    green = (110, 255, 170)
    light = (205, 255, 235)
    radius = 62 * pulse

    # Translucent barrier hexagon.
    outer = _polygon_points(origin, radius, 6, now * 0.6)
    _shade_polygon(frame, outer, green, 0.20 * alpha)
    _shade_polygon(frame, _polygon_points(origin, radius * 0.62, 6,
                                           -now * 0.9), light, 0.10 * alpha)

    # Rotating hexagon outlines and node points.
    for spin, scale, color, thick in (
        (0.6, 1.0, green, 3),
        (-0.9, 0.62, light, 2),
    ):
        points = _polygon_points(origin, radius * scale, 6, now * spin)
        faded = _fade(color, alpha)
        glow = _fade(color, alpha * 0.3)
        for index in range(len(points)):
            a, b = points[index], points[(index + 1) % len(points)]
            cv2.line(frame, a, b, glow, thick + 5, cv2.LINE_AA)
            cv2.line(frame, a, b, faded, thick, cv2.LINE_AA)
        if scale == 1.0:
            for point in points:
                cv2.circle(frame, point, 4, faded, -1, cv2.LINE_AA)

    # Three orbiting arcs outside the barrier.
    arc_color = _fade(light, alpha * 0.85)
    arc_radius = (int(radius * 1.16), int(radius * 1.16))
    for arc in range(3):
        start = (now * 90.0 + arc * 120.0) % 360.0
        cv2.ellipse(frame, origin, arc_radius, arc * 60.0, start,
                    start + 64.0, arc_color, 2, cv2.LINE_AA)

    # Rotating energy triangle and rim sparkles inside the barrier.
    triangle = _polygon_points(origin, radius * 0.44, 3, -now * 1.6)
    for index in range(3):
        cv2.line(frame, triangle[index], triangle[(index + 1) % 3],
                 _fade(light, alpha * 0.8), 2, cv2.LINE_AA)
    for mark in range(6):
        angle = now * 0.9 + mark * math.tau / 6
        point = (ox + math.cos(angle) * radius,
                 oy + math.sin(angle) * radius)
        _sparkle(frame, point, 6 * alpha, _fade(light, alpha * 0.9), angle)
    # Bright core in the palm.
    core = int(10 * alpha)
    if core > 1:
        cv2.circle(frame, (ox, oy), core + 5, _fade(green, alpha * 0.5),
                   2, cv2.LINE_AA)
        cv2.circle(frame, (ox, oy), core, _fade(light, alpha),
                   -1, cv2.LINE_AA)


def _draw_bolt(frame, points, strength, width=3):
    for thickness, color in (
        (width + 6, (150, 80, 20)),
        (width + 2, (255, 200, 90)),
        (width, (255, 250, 235)),
    ):
        faded = _fade(color, strength)
        for index in range(len(points) - 1):
            cv2.line(frame, points[index], points[index + 1], faded,
                     thickness, cv2.LINE_AA)


def _render_lightning(frame, origin, t, elapsed, seed, now, parts, anchors):
    ox, oy = origin
    # New random seed every 1/30 s makes the bolt flicker like a real strike.
    rng = random.Random(seed * 31 + int(now * 30.0))
    strength = 1.0 if t < 0.65 else max(0.0, (1.0 - t) / 0.35)

    start = (ox + rng.randint(-26, 26), 0)
    segments = 9
    points = [start]
    for step in range(1, segments + 1):
        ratio = step / segments
        x = (start[0] + (ox - start[0]) * ratio
             + rng.uniform(-18.0, 18.0) * (1.0 - abs(ratio - 0.5)))
        y = oy * ratio
        points.append((int(x), int(y)))
    points[-1] = (ox, oy)
    _draw_bolt(frame, points, strength)

    # Three small side branches.
    for _ in range(3):
        index = rng.randint(2, segments - 2)
        bx, by = points[index]
        side = rng.choice((-1, 1))
        branch = [(bx, by)]
        for step in range(1, 4):
            branch.append((
                int(bx + side * step * rng.uniform(10.0, 20.0)),
                int(by + step * rng.uniform(10.0, 22.0)),
            ))
        _draw_bolt(frame, branch, strength * 0.7, 2)

    # Impact ring, glow and star at the hand.
    if strength > 0.05:
        _shade_circle(frame, origin, int(18 + 26 * (1.0 - strength)),
                      (255, 200, 90), 0.30 * strength)
        cv2.circle(frame, (ox, oy), int(10 + 46 * t),
                   _fade((255, 220, 140), strength * (1.0 - t)), 2,
                   cv2.LINE_AA)
        cv2.circle(frame, (ox, oy), int(4 + 22 * t),
                   _fade((255, 245, 190), strength * (1.0 - t)), 1,
                   cv2.LINE_AA)
        for ray in range(8):
            angle = ray * math.tau / 8 + rng.uniform(-0.15, 0.15)
            length = rng.uniform(18.0, 34.0)
            end = (int(ox + math.cos(angle) * length),
                   int(oy + math.sin(angle) * length))
            cv2.line(frame, (ox, oy), end,
                     _fade((255, 245, 190), strength), 2, cv2.LINE_AA)
        cv2.circle(frame, (ox, oy), 8,
                   _fade((255, 255, 255), strength), -1, cv2.LINE_AA)


def _render_frost(frame, origin, t, elapsed, seed, now, parts, anchors):
    ox, oy = origin
    fade_out = 1.0 if t < 0.72 else max(0.0, (1.0 - t) / 0.28)
    grow = _ease_out(min(1.0, t / 0.3))
    ice = (255, 215, 100)
    light = (255, 245, 210)
    radius = 40.0 + 42.0 * grow
    _shade_circle(frame, origin, radius * 1.15, ice, 0.12 * fade_out)

    # Icy hexagon shade under the snowflake.
    hexagon = _polygon_points(origin, radius, 6, now * 0.7)
    _shade_polygon(frame, hexagon, ice, 0.16 * fade_out)

    # Six rotating snowflake arms with side forks.
    arm_color = _fade(ice, fade_out)
    arm_glow = _fade(ice, fade_out * 0.35)
    for arm in range(6):
        angle = now * 0.7 + arm * math.tau / 6
        end = (int(ox + math.cos(angle) * radius),
               int(oy + math.sin(angle) * radius))
        cv2.line(frame, (ox, oy), end, arm_glow, 5, cv2.LINE_AA)
        cv2.line(frame, (ox, oy), end, arm_color, 2, cv2.LINE_AA)
        fork_start = (
            int(ox + math.cos(angle) * radius * 0.58),
            int(oy + math.sin(angle) * radius * 0.58),
        )
        for side in (-1, 1):
            fork_angle = angle + side * math.pi / 3
            fork_end = (
                int(fork_start[0] + math.cos(fork_angle) * radius * 0.32),
                int(fork_start[1] + math.sin(fork_angle) * radius * 0.32),
            )
            cv2.line(frame, fork_start, fork_end, arm_color, 2,
                     cv2.LINE_AA)

    # Inner crystal snowflake spinning the other way.
    inner_r = radius * 0.45
    for arm in range(6):
        angle = -now * 1.3 + arm * math.tau / 6
        end = (int(ox + math.cos(angle) * inner_r),
               int(oy + math.sin(angle) * inner_r))
        cv2.line(frame, (ox, oy), end, _fade(ice, fade_out * 0.8), 2,
                 cv2.LINE_AA)
    ring_radius = int(18 + 82 * _ease_out(t))
    cv2.circle(frame, origin, ring_radius, _fade(ice, fade_out * 0.8),
               2, cv2.LINE_AA)
    cv2.circle(frame, origin, int(ring_radius * 0.72),
               _fade(light, fade_out * 0.5), 1, cv2.LINE_AA)

    # Drifting, twinkling snow specks.
    for angle, speed, size, phase in parts["specks"]:
        x = ox + math.cos(angle) * speed * t + math.sin(now * 2.0 + phase) * 4
        y = oy + math.sin(angle) * speed * t - 18.0 * t
        twinkle = 0.65 + 0.35 * math.sin(now * 5.0 + phase)
        cv2.circle(frame, (int(x), int(y)), size,
                   _fade(light, fade_out * twinkle * (1.0 - t * 0.4)),
                   -1, cv2.LINE_AA)


def _render_arcane_orb(frame, origin, t, elapsed, seed, now, parts, anchors):
    ox, oy = origin
    fade_out = 1.0 if t < 0.75 else max(0.0, (1.0 - t) / 0.25)
    grow = _ease_out(min(1.0, t / 0.35))
    violet = (255, 110, 235)
    pink = (255, 180, 250)
    white = (255, 245, 255)

    # Two spiraling arms of glowing dust.
    for arm in range(2):
        spin = now * 7.0 * (1 if arm == 0 else -1)
        for step in range(16):
            ratio = step / 15.0
            angle = spin + arm * math.pi + ratio * 4.2
            radius = (10.0 + 48.0 * grow) * ratio
            x = ox + math.cos(angle) * radius
            y = oy + math.sin(angle) * radius * 0.86
            size = 1 + int(3 * (1.0 - ratio))
            base = violet if (step + arm) % 2 == 0 else pink
            cv2.circle(frame, (int(x), int(y)), size,
                       _fade(base, fade_out * (0.4 + 0.6 * ratio)),
                       -1, cv2.LINE_AA)

    # Soft violet halo and a rune ring of orbiting sparkles.
    _shade_circle(frame, origin, 30 + 46 * grow, (190, 70, 210),
                  0.22 * fade_out)
    for rune in range(8):
        angle = now * 2.0 + rune * math.tau / 8
        point = (ox + math.cos(angle) * (34 + 26 * grow),
                 oy + math.sin(angle) * (34 + 26 * grow) * 0.9)
        _sparkle(frame, point, 6 * grow * fade_out,
                 _fade(pink, fade_out * 0.9), angle)
    pulse = 0.85 + 0.15 * math.sin(now * 14.0)
    core = int((14 + 8 * grow) * pulse)
    cv2.circle(frame, origin, core + 7, _fade((180, 60, 190),
                                               fade_out * 0.6), 2,
               cv2.LINE_AA)
    cv2.circle(frame, origin, core, _fade(violet, fade_out), -1,
               cv2.LINE_AA)
    cv2.circle(frame, origin, max(2, core // 2),
               _fade(white, fade_out), -1, cv2.LINE_AA)

    ring_radius = int(16 + 70 * _ease_out(t))
    cv2.circle(frame, origin, ring_radius, _fade(violet, fade_out * 0.7),
               2, cv2.LINE_AA)

    # Four-point sparkles around the orb.
    sparkle_color = _fade(pink, fade_out)
    for angle, dist, size in parts["sparkles"]:
        spin = angle + now * 0.4
        sx = ox + math.cos(spin) * dist * grow
        sy = oy + math.sin(spin) * dist * grow
        size = size * fade_out
        if size > 0.5:
            cv2.line(frame, (int(sx - size), int(sy)),
                     (int(sx + size), int(sy)), sparkle_color, 1,
                     cv2.LINE_AA)
            cv2.line(frame, (int(sx), int(sy - size)),
                     (int(sx), int(sy + size)), sparkle_color, 1,
                     cv2.LINE_AA)


def _render_spark_ring(frame, origin, t, elapsed, seed, now, parts, anchors):
    ox, oy = origin
    heat = 1.0 if t < 0.6 else max(0.0, (1.0 - t) / 0.4)
    radius = 30.0 + 90.0 * (1.0 - (1.0 - min(1.0, t / 0.4)) ** 2)
    ring_color = (120, 220, 255)
    for angle, size in parts["sparks"]:
        x = int(ox + math.cos(angle + now * 2.0) * radius)
        y = int(oy + math.sin(angle + now * 2.0) * radius)
        cv2.circle(frame, (x, y), size, _fade(ring_color, heat), -1, cv2.LINE_AA)
    cv2.circle(frame, origin, int(radius), _fade(ring_color, heat * 0.6),
               2, cv2.LINE_AA)


_RENDERERS = {
    "FIREBALL": _render_fireball,
    "SHIELD": _render_shield,
    "LIGHTNING": _render_lightning,
    "FROST": _render_frost,
    "ARCANE ORB": _render_arcane_orb,
    "SPARK RING": _render_spark_ring,
}


class MagicEngine:
    """Keeps active spell effects and draws them on the frame."""

    def __init__(self):
        self.effects = []
        self._next_seed = 1

    def reset(self):
        self.effects.clear()

    def cast(self, spell, origin, now, anchors=None):
        if spell not in SPELL_DURATIONS:
            return False
        seed = self._next_seed
        self._next_seed += 1
        self.effects.append({
            "spell": spell,
            "origin": (int(origin[0]), int(origin[1])),
            "start": now,
            "duration": SPELL_DURATIONS[spell],
            "seed": seed,
            "parts": _make_parts(spell, seed),
            "anchors": anchors,
        })
        return True

    def render(self, frame, now):
        alive = []
        for effect in self.effects:
            elapsed = now - effect["start"]
            if elapsed < 0.0 or elapsed >= effect["duration"]:
                continue
            alive.append(effect)
            progress = elapsed / effect["duration"]
            _RENDERERS[effect["spell"]](
                frame, effect["origin"], progress, elapsed,
                effect["seed"], now, effect["parts"], effect["anchors"],
            )
        self.effects = alive


def draw_fingertip_sparkles(frame, tips, now, color=(0, 255, 255)):
    """Yellow sparks pouring from the fingertips and falling off the bottom."""
    gravity = 580.0
    frame_h = frame.shape[0]
    for tx, ty in tips:
        # Bright yellow spark burst, lots of them, few fade.
        for i in range(90):
            life = 2.4
            age = (now * 1.7 + i * 0.025) % life
            # Only a few fade early: lots stay until they fall away.
            early_fade = 0.0
            if i % 13 == 0:
                early_fade = 0.5
            fade = max(0.0, 1.0 - (age / life) - early_fade)
            if fade <= 0.0:
                continue
            angle = i * 0.29 + (tx + ty) * 0.001
            speed = 60.0 + (i % 8) * 16.0
            vx = math.cos(angle) * speed
            vy = math.sin(angle) * speed - 28.0
            x = int(tx + vx * age)
            y = int(ty + vy * age + 0.5 * gravity * age * age)
            size = max(1, int(3 * fade))
            c = (0, 255, 255) if i % 3 != 0 else (255, 255, 120)
            cv2.circle(frame, (x, y), size, c, -1, cv2.LINE_AA)
            # Once a spark passes the bottom, it keeps falling off screen.
            if y > frame_h + 20:
                continue


# combo.py registers its renderers and particle builders into the tables above.
import combo  # noqa: E402,F401
