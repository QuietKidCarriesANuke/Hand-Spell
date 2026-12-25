"""Two-hand combo spell effects for MAGIC mode.

Each combo uses both hands: ``origin`` is the midpoint of the two hands and
``anchors`` are the left and right hand points, sorted by x. The renderers
and particle builders register themselves into the tables in magic.py.
"""

import math
import random

import cv2
import numpy as np

from magic import (
    PART_BUILDERS,
    _RENDERERS,
    _draw_bolt,
    _ease_out,
    _fade,
    _polygon_points,
    _shade_circle,
    _sparkle,
)


# ---------------------------------------------------------------- helpers
def _jagged_bolt_points(start, end, segments, jitter, rng):
    """Polyline from start to end with random side offsets."""
    points = [(start[0], start[1])]
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = max(math.hypot(dx, dy), 1.0)
    nx, ny = -dy / length, dx / length
    for step in range(1, segments):
        ratio = step / segments
        offset = (rng.uniform(-jitter, jitter)
                  * math.sin(ratio * math.pi) ** 0.5)
        points.append((
            int(start[0] + dx * ratio + nx * offset),
            int(start[1] + dy * ratio + ny * offset),
        ))
    points.append((end[0], end[1]))
    return points


def _flame_ring(frame, center, radius, strength, now, phase):
    """Wobbling fire wall ring."""
    if radius <= 4 or strength <= 0.02:
        return
    points = []
    steps = 40
    for step in range(steps + 1):
        angle = step * math.tau / steps
        wobble = (1.0
                  + 0.06 * math.sin(angle * 5 + now * 9.0 + phase)
                  + 0.04 * math.sin(angle * 9 - now * 13.0 + phase * 2))
        rr = radius * wobble
        points.append((int(center[0] + math.cos(angle) * rr),
                       int(center[1] + math.sin(angle) * rr)))
    array = np.array(points, dtype=np.int32)
    cv2.polylines(frame, [array], False,
                  _fade((0, 60, 220), strength * 0.45), 9, cv2.LINE_AA)
    cv2.polylines(frame, [array], False,
                  _fade((0, 140, 255), strength), 4, cv2.LINE_AA)
    cv2.polylines(frame, [array], False,
                  _fade((60, 230, 255), strength * 0.9), 1, cv2.LINE_AA)


# ------------------------------------------------------- particle tables
def _parts_inferno(rng):
    return {"embers": [
        (rng.uniform(0.0, math.tau), rng.uniform(30.0, 110.0),
         rng.choice((2, 3, 3)), rng.uniform(0.5, 1.4))
        for _ in range(30)
    ]}


def _parts_plasma(rng):
    return {"plasma": [
        (rng.uniform(0.0, math.tau), rng.uniform(30.0, 90.0),
         rng.choice((2, 3, 4)), rng.uniform(0.0, math.tau))
        for _ in range(22)
    ]}


def _parts_meteor(rng):
    return {
        "meteors": [
            (rng.uniform(-210.0, 210.0), rng.uniform(0.0, 0.34),
             rng.uniform(5.0, 8.0), rng.uniform(0.8, 1.15))
            for _ in range(7)
        ],
        "sparks": [
            (rng.uniform(0.0, math.tau), rng.uniform(40.0, 130.0),
             rng.choice((2, 3)), rng.uniform(0.5, 1.5))
            for _ in range(18)
        ],
    }


def _parts_supernova(rng):
    return {
        "burst": [
            (rng.uniform(0.0, math.tau), rng.uniform(40.0, 220.0),
             rng.choice((2, 3, 4, 5)), rng.randrange(3))
            for _ in range(42)
        ],
        "sparkles": [
            (rng.uniform(0.0, math.tau), rng.uniform(60.0, 130.0),
             rng.uniform(4.0, 9.0))
            for _ in range(10)
        ],
    }


PART_BUILDERS.update({
    "INFERNO WAVE": _parts_inferno,
    "PLASMA STORM": _parts_plasma,
    "METEOR SHOWER": _parts_meteor,
    "SUPERNOVA": _parts_supernova,
})


# ------------------------------------------------------ inferno wave
def _render_inferno_wave(frame, origin, t, elapsed, seed, now, parts, anchors):
    ox, oy = origin
    a, b = anchors or (origin, origin)
    fade = 1.0 if t < 0.75 else max(0.0, (1.0 - t) / 0.25)
    # Warm glow under the wave.
    _shade_circle(frame, origin, 55 + 55 * _ease_out(min(1.0, t / 0.5)),
                  (0, 90, 255), 0.18 * fade)
    # Three wobbling fire walls expanding outward.
    for ring in range(3):
        grow = _ease_out(min(1.0, t / (0.55 + ring * 0.15)))
        radius = 26.0 + (105.0 + ring * 35.0) * grow
        _flame_ring(frame, origin, radius, fade * (0.9 - ring * 0.18),
                    now, ring * 1.7 + seed)
    # Fire pillars on both hands.
    for anchor in (a, b):
        ax, ay = anchor
        for flame in range(5):
            phase = now * (6.0 + flame) + flame * 1.3 + seed
            fx = ax + math.sin(phase) * (6 + flame * 2)
            fy = ay - flame * (7 + 3 * math.sin(now * 5 + flame)) - 4
            radius = max(1, int((10 - flame * 1.4) * fade))
            color = ((0, 130 + flame * 22, 255) if flame < 3
                     else (60, 220, 255))
            cv2.circle(frame, (int(fx), int(fy)), radius,
                       _fade(color, fade * 0.9), -1, cv2.LINE_AA)
    # Heat beam between both hands.
    cv2.line(frame, a, b, _fade((0, 120, 255), fade * 0.35), 9, cv2.LINE_AA)
    cv2.line(frame, a, b, _fade((90, 225, 255), fade * 0.85), 2,
             cv2.LINE_AA)
    # Embers rising and swirling.
    travel = _ease_out(min(1.0, t / 0.6))
    ember_color = _fade((0, 200, 255), fade * (0.9 - 0.4 * t))
    for angle, speed, size, spin in parts["embers"]:
        px = ox + math.cos(angle + now * 0.8 * spin) * speed * travel
        py = (oy + math.sin(angle + now * 0.8 * spin) * speed * 0.5 * t
              - 60.0 * t * spin)
        cv2.circle(frame, (int(px), int(py)), size, ember_color, -1,
                   cv2.LINE_AA)
    # Bright core.
    core = int(26 * (1.0 - t) ** 0.6)
    if core > 1:
        cv2.circle(frame, origin, core, _fade((0, 170, 255), fade), -1,
                   cv2.LINE_AA)
        cv2.circle(frame, origin, max(1, core // 2),
                   _fade((160, 245, 255), fade), -1, cv2.LINE_AA)


# ------------------------------------------------------ plasma storm
def _render_plasma_storm(frame, origin, t, elapsed, seed, now, parts,
                         anchors):
    ox, oy = origin
    a, b = anchors or (origin, origin)
    rng = random.Random(seed * 53 + int(now * 30.0))
    fade = 1.0 if t < 0.7 else max(0.0, (1.0 - t) / 0.3)
    # Energy beam between the hands: blue aura, orange plasma, white core.
    beam = _jagged_bolt_points(a, b, 10, 20, rng)
    for thickness, color, strength in (
        (17, (200, 90, 20), 0.5),
        (11, (255, 160, 40), 0.85),
        (5, (255, 210, 90), 0.95),
        (2, (255, 255, 240), 1.0),
    ):
        faded = _fade(color, fade * strength)
        for index in range(len(beam) - 1):
            cv2.line(frame, beam[index], beam[index + 1], faded,
                     thickness, cv2.LINE_AA)
    # Arcs jumping off the beam.
    for _ in range(3):
        index = rng.randint(2, len(beam) - 3)
        sx, sy = beam[index]
        angle = rng.uniform(0.0, math.tau)
        reach = rng.uniform(28.0, 64.0)
        end = (int(sx + math.cos(angle) * reach),
               int(sy + math.sin(angle) * reach))
        arc = _jagged_bolt_points((sx, sy), end, 4, 10, rng)
        _draw_bolt(frame, arc, fade * 0.75, 2)
    # Plasma beads racing along the beam.
    beads = len(beam) - 1
    for bead in range(5):
        step = (int(now * 18.0) + bead * beads // 5) % beads
        bx, by = beam[step]
        _shade_circle(frame, (bx, by), 10, (60, 170, 255), 0.55 * fade)
        cv2.circle(frame, (bx, by), 3, _fade((255, 250, 235), fade),
                   -1, cv2.LINE_AA)
    # Pulsing plasma core at the midpoint.
    pulse = 0.8 + 0.2 * math.sin(now * 22.0)
    _shade_circle(frame, origin, int(36 * pulse), (60, 140, 255),
                  0.25 * fade)
    cv2.circle(frame, origin, int(20 * pulse),
               _fade((60, 150, 255), fade), 2, cv2.LINE_AA)
    cv2.circle(frame, origin, int(12 * pulse),
               _fade((60, 200, 255), fade), -1, cv2.LINE_AA)
    cv2.circle(frame, origin, max(2, int(6 * pulse)),
               _fade((240, 250, 255), fade), -1, cv2.LINE_AA)
    # Impact flares on both hands.
    for anchor in (a, b):
        for ray in range(8):
            angle = ray * math.tau / 8 + rng.uniform(-0.2, 0.2)
            length = rng.uniform(14.0, 30.0) * (0.6 + 0.4 * pulse)
            end = (int(anchor[0] + math.cos(angle) * length),
                   int(anchor[1] + math.sin(angle) * length))
            cv2.line(frame, anchor, end, _fade((255, 220, 140), fade), 2,
                     cv2.LINE_AA)
        cv2.circle(frame, anchor, 6, _fade((255, 250, 230), fade), -1,
                   cv2.LINE_AA)
    # Rising plasma embers.
    ember = _fade((80, 190, 255), fade * (1.0 - t * 0.6))
    for angle, speed, size, phase in parts["plasma"]:
        px = ox + math.cos(angle) * speed * t + math.sin(now * 3 + phase) * 6
        py = oy + math.sin(angle) * speed * 0.7 * t - 40.0 * t
        cv2.circle(frame, (int(px), int(py)), size, ember, -1, cv2.LINE_AA)


# ------------------------------------------------------ meteor shower
def _render_meteor_shower(frame, origin, t, elapsed, seed, now, parts,
                          anchors):
    ox, oy = origin
    fade = 1.0 if t < 0.8 else max(0.0, (1.0 - t) / 0.2)
    # Ground glow at the midpoint.
    _shade_circle(frame, origin, 90 * _ease_out(min(1.0, t / 0.6)),
                  (0, 120, 255), 0.14 * fade)
    # Impact shock rings once the meteors land.
    land = max(0.0, (t - 0.45) / 0.55)
    if land > 0.0:
        eased = _ease_out(min(1.0, land))
        for ring in range(2):
            cv2.circle(frame, origin, int(30 + (110 + ring * 45) * eased),
                       _fade((0, 170, 255),
                             (1.0 - land) * fade * (0.9 - 0.3 * ring)),
                       3 - ring, cv2.LINE_AA)
    # Falling meteors from the top toward the area around the midpoint.
    for index, (dx, delay, size, speed) in enumerate(parts["meteors"]):
        local = (t - delay) / (0.62 * speed)
        if local < 0.0:
            continue
        local = min(local, 1.15)
        start_x = ox + dx * 0.7 + 90
        target = (ox + dx, oy + (index % 3 - 1) * 30.0)
        px = start_x + (target[0] - start_x) * local
        py = -20.0 + (target[1] + 20.0) * local
        vx, vy = target[0] - start_x, target[1] + 20.0
        length = math.hypot(vx, vy) or 1.0
        tail = 46.0 + 20.0 * size / 8.0
        tail_point = (int(px - vx / length * tail),
                      int(py - vy / length * tail))
        _shade_circle(frame, (int(px), int(py)), int(14 + size),
                      (0, 140, 255), 0.35 * fade)
        cv2.line(frame, tail_point, (int(px), int(py)),
                 _fade((0, 140, 255), fade * 0.5), 8, cv2.LINE_AA)
        cv2.line(frame, tail_point, (int(px), int(py)),
                 _fade((60, 220, 255), fade), 3, cv2.LINE_AA)
        cv2.circle(frame, (int(px), int(py)), int(size),
                   _fade((60, 220, 255), fade), -1, cv2.LINE_AA)
        cv2.circle(frame, (int(px), int(py)), max(2, int(size / 2)),
                   (255, 250, 235), -1, cv2.LINE_AA)
        if local >= 1.0:
            burst = _ease_out(min(1.0, (local - 1.0) / 0.15))
            cv2.circle(frame, (int(target[0]), int(target[1])),
                       int(10 + 34 * burst),
                       _fade((0, 200, 255), (1.0 - burst) * fade), 2,
                       cv2.LINE_AA)
    # Embers kicked up near the ground.
    ember = _fade((0, 190, 255), fade * (1.0 - t * 0.7))
    for angle, speed, size, phase in parts["sparks"]:
        px = ox + math.cos(angle) * speed * t
        py = oy + math.sin(angle) * speed * 0.4 * t + 120.0 * t * t * phase
        cv2.circle(frame, (int(px), int(py)), size, ember, -1, cv2.LINE_AA)


# ------------------------------------------------------ supernova
def _render_supernova(frame, origin, t, elapsed, seed, now, parts, anchors):
    ox, oy = origin
    fade = 1.0 if t < 0.72 else max(0.0, (1.0 - t) / 0.28)
    grow = _ease_out(min(1.0, t / 0.35))
    # Translucent flash balls and rings.
    _shade_circle(frame, origin, 40 + 110 * grow, (80, 190, 255),
                  0.22 * fade)
    _shade_circle(frame, origin, 20 + 60 * grow, (200, 235, 255),
                  0.25 * fade)
    for ring in range(3):
        radius = int(18 + (120 + ring * 45) * grow)
        color = ((255, 235, 160), (0, 190, 255), (0, 110, 255))[ring]
        cv2.circle(frame, origin, radius,
                   _fade(color, fade * (0.95 - ring * 0.2)), 4 - ring,
                   cv2.LINE_AA)
    # Long starburst rays.
    ray_len = 40.0 + 150.0 * _ease_out(min(1.0, t / 0.5))
    ray_fade = max(0.0, 1.0 - t * 1.15)
    for ray in range(16):
        angle = ray * math.tau / 16 + seed * 0.39
        inner = ray_len * 0.32
        outer = ray_len * (1.0 if ray % 2 == 0 else 0.68)
        p1 = (int(ox + math.cos(angle) * inner),
              int(oy + math.sin(angle) * inner))
        p2 = (int(ox + math.cos(angle) * outer),
              int(oy + math.sin(angle) * outer))
        cv2.line(frame, p1, p2, _fade((0, 200, 255), ray_fade * 0.5), 7,
                 cv2.LINE_AA)
        cv2.line(frame, p1, p2, _fade((200, 245, 255), ray_fade), 2,
                 cv2.LINE_AA)
    # Flying star dust.
    travel = _ease_out(min(1.0, t / 0.65))
    palette = ((0, 170, 255), (60, 215, 255), (255, 240, 200))
    for angle, speed, size, pick in parts["burst"]:
        x = ox + math.cos(angle) * speed * travel
        y = oy + math.sin(angle) * speed * travel + 46.0 * t * t
        cv2.circle(frame, (int(x), int(y)), size,
                   _fade(palette[pick], fade), -1, cv2.LINE_AA)
    # Twinkling sparkles around the blast.
    for angle, dist, size in parts["sparkles"]:
        spin = angle + now * 0.5
        sx = ox + math.cos(spin) * dist * grow
        sy = oy + math.sin(spin) * dist * grow
        twinkle = 0.6 + 0.4 * math.sin(now * 9 + angle)
        _sparkle(frame, (sx, sy), size * fade * twinkle,
                 _fade((255, 245, 210), fade), spin)
    # Smaller secondary pops around the main blast.
    for pop in range(3):
        angle = seed * 1.3 + pop * math.tau / 3 + t * 1.2
        dist = 60.0 + 70.0 * grow
        px = int(ox + math.cos(angle) * dist)
        py = int(oy + math.sin(angle) * dist)
        pr = int(16 * (1.0 - t) * (0.7 + 0.3 * pop))
        if pr > 1:
            cv2.circle(frame, (px, py), pr + 6,
                       _fade((0, 160, 255), fade * 0.5), 2, cv2.LINE_AA)
            cv2.circle(frame, (px, py), pr, _fade((60, 225, 255), fade),
                       -1, cv2.LINE_AA)
            cv2.circle(frame, (px, py), max(1, pr // 2),
                       (255, 255, 245), -1, cv2.LINE_AA)
    # Hot core.
    core = int(42 * (1.0 - t) ** 0.55)
    if core > 1:
        cv2.circle(frame, origin, core + 8, _fade((0, 130, 255),
                                                   fade * 0.6), 2,
                   cv2.LINE_AA)
        cv2.circle(frame, origin, core, _fade((0, 205, 255), fade), -1,
                   cv2.LINE_AA)
        cv2.circle(frame, origin, max(2, core // 2),
                   _fade((255, 255, 250), fade), -1, cv2.LINE_AA)


_RENDERERS.update({
    "INFERNO WAVE": _render_inferno_wave,
    "PLASMA STORM": _render_plasma_storm,
    "METEOR SHOWER": _render_meteor_shower,
    "SUPERNOVA": _render_supernova,
})
# ------------------------------------------------------ glacier aegis

def _parts_glacier(rng):
    return {"glitter": [
        (rng.uniform(0.0, math.tau), rng.uniform(25.0, 105.0),
         rng.uniform(3.0, 7.0), rng.uniform(-1.0, 1.0))
        for _ in range(16)
    ]}


def _render_glacier_aegis(frame, origin, t, elapsed, seed, now, parts,
                          anchors):
    ox, oy = origin
    a, b = anchors or (origin, origin)
    fade = 1.0 if t < 0.75 else max(0.0, (1.0 - t) / 0.25)
    grow = _ease_out(min(1.0, t / 0.3))
    ice = (255, 220, 130)
    light = (255, 245, 215)
    radius = 42.0 + 60.0 * grow
    # Translucent ice dome.
    _shade_circle(frame, origin, radius, ice, 0.20 * fade)
    _shade_circle(frame, origin, radius * 0.62, light, 0.12 * fade)
    # Three crystal hexagon shields spinning at different speeds.
    for spin, scale, color, thick in (
        (0.5, 1.0, ice, 3),
        (-0.8, 0.68, light, 2),
        (1.3, 0.38, ice, 2),
    ):
        points = _polygon_points(origin, radius * scale, 6,
                                 now * spin + seed)
        faded = _fade(color, fade)
        glow = _fade(color, fade * 0.3)
        for index in range(len(points)):
            p1, p2 = points[index], points[(index + 1) % len(points)]
            cv2.line(frame, p1, p2, glow, thick + 5, cv2.LINE_AA)
            cv2.line(frame, p1, p2, faded, thick, cv2.LINE_AA)
        for point in points:
            _sparkle(frame, point, 6 * grow, faded, now * 0.8)
    # Ice crystal spikes pointing outward from the rim.
    spike_color = _fade(light, fade * 0.85)
    for spike in range(12):
        angle = now * 0.35 + spike * math.tau / 12
        base = (ox + math.cos(angle) * radius, oy + math.sin(angle) * radius)
        tip_len = (14.0 if spike % 2 == 0 else 8.0) * grow
        tip = (base[0] + math.cos(angle) * tip_len,
               base[1] + math.sin(angle) * tip_len)
        side = (base[0] + math.cos(angle + 1.4) * 5 * grow,
                base[1] + math.sin(angle + 1.4) * 5 * grow)
        cv2.line(frame, (int(side[0]), int(side[1])),
                 (int(tip[0]), int(tip[1])), spike_color, 2, cv2.LINE_AA)
    # Frozen ground line between the hands.
    cv2.line(frame, a, b, _fade(ice, fade * 0.4), 9, cv2.LINE_AA)
    cv2.line(frame, a, b, _fade(light, fade), 2, cv2.LINE_AA)
    # Glittering snow circling the dome.
    for angle, dist, size, phase in parts["glitter"]:
        spin = angle + now * 0.6 * (1 if phase > 0 else -1)
        gx = ox + math.cos(spin) * dist * grow
        gy = oy + math.sin(spin) * dist * grow * 0.8
        twinkle = 0.55 + 0.45 * math.sin(now * 6.0 + phase * 8)
        _sparkle(frame, (gx, gy), size * fade * twinkle,
                 _fade(light, fade), spin)
    # Inner snowflake spokes and an expanding frost ring.
    for spoke in range(6):
        angle = -now * 0.9 + spoke * math.tau / 6
        end = (int(ox + math.cos(angle) * radius * 0.55),
               int(oy + math.sin(angle) * radius * 0.55))
        cv2.line(frame, origin, end, _fade(light, fade * 0.55), 2,
                 cv2.LINE_AA)
    cv2.circle(frame, origin, int(radius * (1.05 + 0.35 * t)),
               _fade(light, fade * 0.55 * (1.0 - t)), 2, cv2.LINE_AA)
    # Core gem.
    core = int(16 * grow * fade)
    if core > 1:
        cv2.circle(frame, origin, core + 7, _fade(ice, fade * 0.5), 2,
                   cv2.LINE_AA)
        cv2.circle(frame, origin, core, _fade(light, fade), -1,
                   cv2.LINE_AA)
        cv2.circle(frame, origin, max(2, core // 2), (255, 255, 255), -1,
                   cv2.LINE_AA)


# ------------------------------------------------------ tesla dome
def _parts_tesla(rng):
    return {"sparks": [
        (rng.uniform(0.0, math.tau), rng.uniform(30.0, 115.0),
         rng.uniform(4.0, 8.0), rng.uniform(0.0, math.tau))
        for _ in range(14)
    ]}


def _render_tesla_dome(frame, origin, t, elapsed, seed, now, parts,
                       anchors):
    ox, oy = origin
    a, b = anchors or (origin, origin)
    rng = random.Random(seed * 71 + int(now * 30.0))
    fade = 1.0 if t < 0.72 else max(0.0, (1.0 - t) / 0.28)
    grow = _ease_out(min(1.0, t / 0.3))
    electric = (255, 235, 90)
    light = (255, 250, 215)
    radius = 46.0 + 58.0 * grow
    # Translucent static dome.
    _shade_circle(frame, origin, radius, (255, 210, 60), 0.14 * fade)
    # Rotating dome arcs.
    inner = (int(radius * 0.68), int(radius * 0.68))
    outer = (int(radius), int(radius))
    for arc in range(4):
        start = (now * 110.0 + arc * 90.0) % 360.0
        cv2.ellipse(frame, origin, outer, arc * 45.0, start, start + 72.0,
                    _fade(light, fade * 0.85), 3, cv2.LINE_AA)
        cv2.ellipse(frame, origin, inner, arc * 45.0, -start, -start + 52.0,
                    _fade(electric, fade * 0.75), 2, cv2.LINE_AA)
    # Electric bolts crawling along the rim.
    for _ in range(3):
        start_angle = rng.uniform(0.0, math.tau)
        span = rng.uniform(0.6, 1.3)
        start = (int(ox + math.cos(start_angle) * radius),
                 int(oy + math.sin(start_angle) * radius))
        end = (int(ox + math.cos(start_angle + span) * radius),
               int(oy + math.sin(start_angle + span) * radius))
        apex = (int(ox + math.cos(start_angle + span / 2) * radius * 1.18),
                int(oy + math.sin(start_angle + span / 2) * radius * 1.18))
        bolt = _jagged_bolt_points(start, apex, 4, 14, rng)
        bolt += _jagged_bolt_points(apex, end, 4, 14, rng)[1:]
        _draw_bolt(frame, bolt, fade, 2)
    # Bolts jump up from the dome.
    for _ in range(2 if t < 0.8 else 0):
        angle = rng.uniform(-math.pi, 0.0)
        edge = (int(ox + math.cos(angle) * radius),
                int(oy + math.sin(angle) * radius))
        reach = rng.uniform(70.0, 120.0)
        target = (int(edge[0] + math.cos(angle) * reach),
                  int(edge[1] + math.sin(angle) * reach))
        _draw_bolt(frame, _jagged_bolt_points(edge, target, 6, 16, rng),
                   fade * 0.85, 3)
    cv2.circle(frame, origin, int(radius * (1.0 + 0.4 * t)),
               _fade(electric, fade * 0.5 * (1.0 - t)), 2, cv2.LINE_AA)
    # Hand terminals.
    for anchor in (a, b):
        cv2.circle(frame, anchor, 18, _fade(electric, fade * 0.4), 2,
                   cv2.LINE_AA)
        cv2.circle(frame, anchor, 6, _fade(light, fade), -1, cv2.LINE_AA)
    # Pulsing core.
    pulse = 0.8 + 0.2 * math.sin(now * 18.0)
    core = int(18 * grow * pulse)
    if core > 1:
        cv2.circle(frame, origin, core + 8, _fade(electric, fade * 0.6), 2,
                   cv2.LINE_AA)
        cv2.circle(frame, origin, core, _fade(electric, fade), -1,
                   cv2.LINE_AA)
        cv2.circle(frame, origin, max(2, core // 2), (255, 255, 255), -1,
                   cv2.LINE_AA)
    # Electric sparks orbiting the dome.
    for angle, dist, size, phase in parts["sparks"]:
        spin = angle + now * 2.2
        sx = ox + math.cos(spin) * dist * grow
        sy = oy + math.sin(spin) * dist * grow
        twinkle = 0.5 + 0.5 * math.sin(now * 14 + phase)
        _sparkle(frame, (sx, sy), size * fade * twinkle,
                 _fade(electric, fade), spin)


# ------------------------------------------------------ astral gate
def _parts_astral(rng):
    return {"stars": [
        (rng.uniform(0.0, math.tau), rng.uniform(20.0, 100.0),
         rng.uniform(4.0, 8.0), rng.uniform(-1.0, 1.0))
        for _ in range(14)
    ]}


def _render_astral_gate(frame, origin, t, elapsed, seed, now, parts,
                        anchors):
    ox, oy = origin
    a, b = anchors or (origin, origin)
    fade = 1.0 if t < 0.75 else max(0.0, (1.0 - t) / 0.25)
    grow = _ease_out(min(1.0, t / 0.35))
    violet = (255, 120, 235)
    pink = (255, 190, 250)
    white = (255, 245, 255)
    rx = 40.0 + 52.0 * grow
    ry = 34.0 + 44.0 * grow
    # Portal disc and halo.
    _shade_circle(frame, origin, rx, (190, 70, 200), 0.26 * fade)
    _shade_circle(frame, origin, rx * 0.55, (120, 40, 150), 0.30 * fade)
    # Swirling galaxy arms inside the gate.
    for arm in range(3):
        spin = now * 3.0 * (1.0 if arm % 2 == 0 else 0.7) + arm * math.tau / 3
        for step in range(14):
            ratio = step / 13.0
            angle = spin + ratio * 3.8
            radius = ratio * rx * 0.92
            x = ox + math.cos(angle) * radius
            y = oy + math.sin(angle) * radius * (ry / rx)
            size = 1 + int(3 * (1.0 - ratio))
            color = pink if (step + arm) % 2 == 0 else violet
            cv2.circle(frame, (int(x), int(y)), size,
                       _fade(color, fade * (0.35 + 0.65 * ratio)), -1,
                       cv2.LINE_AA)
    # Gate rim rings.
    rim = (int(rx + 8), int(ry + 8))
    cv2.ellipse(frame, origin, rim, 0, 0, 360,
                _fade(violet, fade * 0.35), 8, cv2.LINE_AA)
    cv2.ellipse(frame, origin, rim, 0, 0, 360,
                _fade(pink, fade), 3, cv2.LINE_AA)
    cv2.ellipse(frame, origin, (int(rx * 0.62), int(ry * 0.62)),
                now * 40.0, 0, 360, _fade(white, fade * 0.8), 2,
                cv2.LINE_AA)
    # Rune stars circling the rim.
    for index in range(10):
        angle = now * 1.1 + index * math.tau / 10
        point = (ox + math.cos(angle) * (rx + 14),
                 oy + math.sin(angle) * (ry + 14))
        twinkle = 0.7 + 0.3 * math.sin(now * 7 + index)
        _sparkle(frame, point, 5 * grow * twinkle, _fade(pink, fade),
                 angle)
    # Stars drifting inside and outside the gate.
    for angle, dist, size, phase in parts["stars"]:
        spin = angle + now * 0.5 * (1 if phase > 0 else -1)
        sx = ox + math.cos(spin) * dist * grow
        sy = oy + math.sin(spin) * dist * grow * 0.75
        twinkle = 0.5 + 0.5 * math.sin(now * 8 + phase * 9)
        _sparkle(frame, (sx, sy), size * fade * twinkle,
                 _fade(white, fade), spin)
    # Expanding portal waves.
    aspect = ry / rx
    for wave in range(2):
        wr = int((rx + 8) * (1.0 + 0.3 * wave + t * 0.55))
        cv2.ellipse(frame, origin, (wr, int(wr * aspect)), 0, 0, 360,
                    _fade(pink, fade * (0.45 - wave * 0.18) * (1.0 - t)),
                    1, cv2.LINE_AA)
    # Bright core.
    pulse = 0.85 + 0.15 * math.sin(now * 10.0)
    _shade_circle(frame, origin, 14 * grow * pulse, white, 0.55 * fade)
    cv2.circle(frame, origin, max(2, int(8 * grow * pulse)),
               _fade(white, fade), -1, cv2.LINE_AA)
    # Light beams from both hands to the gate.
    for anchor in (a, b):
        cv2.line(frame, anchor, origin, _fade(violet, fade * 0.45), 3,
                 cv2.LINE_AA)
        cv2.circle(frame, anchor, 12, _fade(pink, fade * 0.7), 2,
                   cv2.LINE_AA)


PART_BUILDERS.update({
    "GLACIER AEGIS": _parts_glacier,
    "TESLA DOME": _parts_tesla,
    "ASTRAL GATE": _parts_astral,
})

_RENDERERS.update({
    "GLACIER AEGIS": _render_glacier_aegis,
    "TESLA DOME": _render_tesla_dome,
    "ASTRAL GATE": _render_astral_gate,
})
# ------------------------------------------------------ blizzard strike

def _parts_blizzard(rng):
    return {
        "strikes": [
            (rng.uniform(-160.0, 160.0), 0.0),
            (rng.uniform(-180.0, 180.0), 0.14),
            (rng.uniform(-150.0, 150.0), 0.28),
            (rng.uniform(-170.0, 170.0), 0.42),
        ],
        "flakes": [
            (rng.uniform(0.0, math.tau), rng.uniform(25.0, 110.0),
             rng.choice((1, 2, 2, 3)), rng.uniform(0.7, 1.6))
            for _ in range(26)
        ],
    }


def _render_blizzard_strike(frame, origin, t, elapsed, seed, now, parts,
                            anchors):
    ox, oy = origin
    a, b = anchors or (origin, origin)
    rng = random.Random(seed * 89 + int(now * 30.0))
    fade = 1.0 if t < 0.72 else max(0.0, (1.0 - t) / 0.28)
    grow = _ease_out(min(1.0, t / 0.3))
    ice = (255, 220, 130)
    light = (255, 245, 215)
    # Blizzard cloud and spinning frost ring.
    _shade_circle(frame, origin, 56 + 44 * grow, ice, 0.16 * fade)
    cv2.circle(frame, origin, int(26 + 62 * _ease_out(t)),
               _fade(ice, fade * 0.75), 2, cv2.LINE_AA)
    # Four icy lightning bolts strike around the hands, one after another.
    for index, (dx, delay) in enumerate(parts["strikes"]):
        local = (t - delay) / 0.38
        if local < 0.0 or local > 1.25:
            continue
        strength = (fade if local < 0.55
                    else max(0.0, 1.0 - (local - 0.55) / 0.7) * fade)
        if strength <= 0.02:
            continue
        target = (int(ox + dx), int(oy + (index % 2) * 20 - 10))
        start = (target[0] + rng.randint(-30, 30), 0)
        bolt = _jagged_bolt_points(start, target, 9, 20, rng)
        for thickness, color in ((10, (255, 180, 80)),
                                 (5, (255, 235, 170)),
                                 (2, (255, 255, 255))):
            faded = _fade(color, strength)
            for step in range(len(bolt) - 1):
                cv2.line(frame, bolt[step], bolt[step + 1], faded,
                         thickness, cv2.LINE_AA)
        burst = _ease_out(min(1.0, local))
        _sparkle(frame, target, 16 * burst, _fade(light, strength),
                 now * 2.0)
        cv2.circle(frame, target, int(8 + 26 * min(1.0, local)),
                   _fade(ice, strength * 0.8), 2, cv2.LINE_AA)
    # Swirling snow around the hands.
    for angle, dist, size, speed in parts["flakes"]:
        spin = angle + now * 2.6 * speed
        fx = ox + math.cos(spin) * dist * (0.5 + 0.5 * grow)
        fy = oy + math.sin(spin) * dist * 0.6 * (0.5 + 0.5 * grow)
        twinkle = 0.5 + 0.5 * math.sin(now * 6 + angle)
        cv2.circle(frame, (int(fx), int(fy)), size,
                   _fade(light, fade * twinkle), -1, cv2.LINE_AA)
    # Snow storm swirl arcs.
    for swirl in range(3):
        start = (now * 150.0 + swirl * 120.0) % 360.0
        cv2.ellipse(frame, origin, (int(30 + 50 * grow), int(18 + 30 * grow)),
                    swirl * 60.0, start, start + 80.0,
                    _fade(light, fade * 0.6), 2, cv2.LINE_AA)
    # Icy glow on the hands.
    for anchor in (a, b):
        cv2.circle(frame, anchor, 14, _fade(ice, fade * 0.5), 2,
                   cv2.LINE_AA)
        _sparkle(frame, anchor, 8 * grow, _fade(light, fade), now * 1.5)


# ------------------------------------------------------ starfall

def _parts_starfall(rng):
    return {"stars": [
        (rng.uniform(-200.0, 200.0), rng.uniform(0.0, 0.34),
         rng.uniform(5.0, 8.0), rng.uniform(0.8, 1.2))
        for _ in range(9)
    ]}


def _render_starfall(frame, origin, t, elapsed, seed, now, parts, anchors):
    ox, oy = origin
    a, b = anchors or (origin, origin)
    fade = 1.0 if t < 0.78 else max(0.0, (1.0 - t) / 0.22)
    grow = _ease_out(min(1.0, t / 0.35))
    violet = (255, 170, 250)
    white = (255, 245, 255)
    gold = (150, 235, 255)
    # Cosmic ring at the midpoint with orbiting stars.
    _shade_circle(frame, origin, 44 + 40 * grow, (200, 110, 220),
                  0.20 * fade)
    cv2.circle(frame, origin, int(30 + 52 * grow),
               _fade(violet, fade * 0.8), 2, cv2.LINE_AA)
    cv2.circle(frame, origin, int(16 + 30 * grow),
               _fade(white, fade * 0.6), 1, cv2.LINE_AA)
    for orb in range(4):
        angle = now * 2.6 + orb * math.tau / 4
        radius = 34.0 + 26.0 * grow
        point = (ox + math.cos(angle) * radius,
                 oy + math.sin(angle) * radius * 0.78)
        color = gold if orb % 2 else white
        _sparkle(frame, point, 8 * grow * fade, _fade(color, fade), angle)
    # Falling stars with glowing trails.
    for index, (dx, delay, size, speed) in enumerate(parts["stars"]):
        local = (t - delay) / (0.55 * speed)
        if local < 0.0:
            continue
        local = min(local, 1.2)
        start_x = ox + dx * 0.8 - 60
        target = (ox + dx, oy + (index % 3 - 1) * 26.0)
        px = start_x + (target[0] - start_x) * local
        py = -20.0 + (target[1] + 20.0) * local
        vx, vy = target[0] - start_x, target[1] + 20.0
        length = math.hypot(vx, vy) or 1.0
        trail = 60.0 + size * 6.0
        tail = (int(px - vx / length * trail), int(py - vy / length * trail))
        cv2.line(frame, tail, (int(px), int(py)), _fade(violet, fade * 0.45),
                 6, cv2.LINE_AA)
        cv2.line(frame, tail, (int(px), int(py)), _fade(white, fade * 0.9),
                 2, cv2.LINE_AA)
        _sparkle(frame, (px, py), size * 1.4, _fade(gold, fade),
                 now * 3.0 + index)
        _sparkle(frame, (px, py), size * 0.7, _fade(white, fade),
                 now * 3.0 + index)
        if local >= 1.0:
            burst = min(1.0, (local - 1.0) / 0.15)
            cv2.circle(frame, (int(target[0]), int(target[1])),
                       int(10 + 30 * _ease_out(burst)),
                       _fade(violet, (1.0 - burst) * fade), 2, cv2.LINE_AA)
    # Galaxy dust spiraling inside the cosmic ring.
    for dust in range(12):
        ratio = dust / 11.0
        angle = now * 1.6 + ratio * 5.0
        dr = ratio * (20.0 + 34.0 * grow)
        cv2.circle(frame, (int(ox + math.cos(angle) * dr),
                           int(oy + math.sin(angle) * dr * 0.7)), 2,
                   _fade(gold, fade * 0.8), -1, cv2.LINE_AA)
    # Center starburst growing with the cast.
    _sparkle(frame, origin, (26 + 34 * grow) * fade, _fade(white, fade),
             now * 1.2)
    _sparkle(frame, origin, (18 + 22 * grow) * fade, _fade(violet, fade),
             now * 1.2 + 0.6)
    # Starlight on the hands.
    for anchor in (a, b):
        cv2.line(frame, anchor, origin, _fade(gold, fade * 0.35), 2,
                 cv2.LINE_AA)
        _sparkle(frame, anchor, 9 * grow, _fade(white, fade), now * 2.0)


# ------------------------------------------------------ frozen singularity

def _parts_frozen(rng):
    return {"shards": [
        (rng.uniform(0.0, math.tau), rng.uniform(55.0, 140.0),
         rng.uniform(3.0, 7.0), rng.uniform(0.5, 1.8))
        for _ in range(24)
    ]}


def _render_frozen_singularity(frame, origin, t, elapsed, seed, now, parts,
                               anchors):
    ox, oy = origin
    a, b = anchors or (origin, origin)
    fade = 1.0 if t < 0.78 else max(0.0, (1.0 - t) / 0.22)
    grow = _ease_out(min(1.0, t / 0.35))
    ice = (255, 220, 140)
    light = (255, 245, 215)
    violet = (255, 130, 210)
    core_r = 22.0 + 16.0 * grow
    # Dark event horizon with an icy rim.
    _shade_circle(frame, origin, core_r * 1.9, (30, 20, 40), 0.55 * fade)
    _shade_circle(frame, origin, core_r, (5, 5, 12), 0.90 * fade)
    # Accretion ellipse rings spinning at different speeds.
    for spin, scale, color, thick in (
        (2.6, 1.0, ice, 3),
        (-3.4, 0.78, violet, 2),
        (4.2, 0.56, light, 2),
    ):
        rx = int((core_r * 1.9 + 34.0 * grow) * scale)
        ry = int(rx * 0.48)
        angle = now * 40.0 * spin
        cv2.ellipse(frame, origin, (rx, ry), angle, 0, 360,
                    _fade(color, fade * 0.35), thick + 6, cv2.LINE_AA)
        for arc in range(2):
            start = (now * 140.0 * spin + arc * 180.0) % 360.0
            cv2.ellipse(frame, origin, (rx, ry), angle, start,
                        start + 110.0, _fade(color, fade), thick,
                        cv2.LINE_AA)
    # Ice shards spiraling inward.
    for angle, dist, size, spin in parts["shards"]:
        radius = dist * (1.0 - 0.55 * t) * grow
        if radius < core_r:
            continue
        theta = angle + now * (2.0 + spin)
        sx = ox + math.cos(theta) * radius
        sy = oy + math.sin(theta) * radius * 0.55
        color = ice if spin > 1.0 else light
        _sparkle(frame, (sx, sy), size * fade, _fade(color, fade),
                 theta * 1.5)
    # Frozen spikes on the rim.
    for spike in range(6):
        angle = now * 0.5 + spike * math.tau / 6
        p1 = (int(ox + math.cos(angle) * core_r * 1.05),
              int(oy + math.sin(angle) * core_r * 1.05))
        p2 = (int(ox + math.cos(angle) * (core_r * 1.6 + 10 * grow)),
              int(oy + math.sin(angle) * (core_r * 1.6 + 10 * grow)))
        cv2.line(frame, p1, p2, _fade(ice, fade * 0.85), 2, cv2.LINE_AA)
        cv2.circle(frame, p2, 3, _fade(light, fade), -1, cv2.LINE_AA)
    # Rim glow and bright center dot.
    cv2.circle(frame, origin, int(core_r), _fade(ice, fade * 0.85), 2,
               cv2.LINE_AA)
    cv2.circle(frame, origin, max(2, int(core_r * 0.35)),
               _fade((235, 245, 255), fade * 0.7), -1, cv2.LINE_AA)
    # Expanding frost halo and orbiting ice dots.
    for layer in range(2):
        halo = int((core_r * 2.2 + 40.0 * t) * (1.0 + layer * 0.35))
        cv2.circle(frame, origin, halo,
                   _fade(ice if layer == 0 else violet,
                         fade * 0.55 * (1.0 - t) * (1.0 - layer * 0.4)),
                   1, cv2.LINE_AA)
    for dot in range(8):
        angle = now * 3.0 + dot * math.tau / 8
        point = (int(ox + math.cos(angle) * core_r * 2.0),
                 int(oy + math.sin(angle) * core_r * 2.0 * 0.5))
        cv2.circle(frame, point, 2, _fade(light, fade * 0.9), -1,
                   cv2.LINE_AA)
    # Energy tether from both hands to the singularity.
    for anchor in (a, b):
        cv2.line(frame, anchor, origin, _fade(violet, fade * 0.35), 2,
                 cv2.LINE_AA)
        _sparkle(frame, anchor, 7 * grow, _fade(ice, fade), now * 1.8)


PART_BUILDERS.update({
    "BLIZZARD STRIKE": _parts_blizzard,
    "STARFALL": _parts_starfall,
    "FROZEN SINGULARITY": _parts_frozen,
})

_RENDERERS.update({
    "BLIZZARD STRIKE": _render_blizzard_strike,
    "STARFALL": _render_starfall,
    "FROZEN SINGULARITY": _render_frozen_singularity,
})
