import math
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from drawing import DrawingEngine
from magic import MagicEngine


# ==========================================
# HANDSPELL CONFIGURATION
# ==========================================
WIDTH, HEIGHT = 640, 480
# Pinch = gap between thumb and index tips, compared to the hand size.
# A fixed pixel limit is wrong when the hand is far from the camera.
PINCH_RATIO = 0.30
PINCH_MIN_PIXELS = 12
FIST_CONFIRM_FRAMES = 5
CLEAR_FISTS_NEEDED = 2
CLEAR_FIST_WINDOW = 2.5
# Geometry mode: a double fist (same as clear) unlocks more fingertips.
# The tracked fingertips are the geometry points of an open hand.
GEOMETRY_FINGERS = [
    (4, "THUMB"),
    (8, "INDEX"),
    (12, "MIDDLE"),
    (16, "RING"),
    (20, "PINKY"),
]
GEOMETRY_FINGER_COLORS = {
    4: (0, 220, 255),
    8: (90, 255, 120),
    12: (255, 190, 60),
    16: (255, 110, 210),
    20: (70, 150, 255),
}
GEOMETRY_FLASH_TIME = 1.2
# Geometry look: shape outline color per unlock level, smoothed fingertips.
GEO_SHAPE_COLORS = [
    (255, 220, 40),
    (120, 255, 190),
    (60, 200, 255),
    (255, 120, 220),
]
GEO_SMOOTH_ALPHA = 0.55
GEO_MIN_POLYGON_AREA = 300
GEO_FLASH_Y = 200
HUD_PANEL_COLOR = (20, 18, 28)
HUD_PANEL_ALPHA = 0.62
# A closed fist moved sideways undoes (left) or redoes (right).
SWING_DISTANCE = 90        # pixels sideways
SWING_TIME_WINDOW = 0.45   # ...within this many seconds
SWING_COOLDOWN = 0.5       # ignore all fist motion after a swing
SWING_STILL_SPAN = 0.30    # window for the still-fist hold check
SWING_STILL_RANGE = 22     # max sideways spread in that window = still fist
FIST_GAP_GRACE = 0.15      # keep fist state across short detection gaps
# MediaPipe hand model settings. Higher tracking confidence = fewer wrong hands.
HAND_DETECTION_CONFIDENCE = 0.45
HAND_PRESENCE_CONFIDENCE = 0.45
HAND_TRACKING_CONFIDENCE = 0.55
CAMERA_INDEX = 0
# Virtual camera: send the HANDSPELL picture to video calls.
# Needs the pyvirtualcam package and the OBS Virtual Camera driver.
VIRTUAL_CAMERA_ENABLED = True
VIRTUAL_CAMERA_FPS = 30

FREE_DRAW = 0
GEOMETRY = 1
MAGIC = 2
mode = FREE_DRAW

# Magic mode: hold a hand sign to cast its spell.
MAGIC_SIGNS = [
    ("FIST", "FIREBALL", (0, 80, 255)),
    ("PALM", "SHIELD", (110, 255, 170)),
    ("PEACE", "LIGHTNING", (255, 240, 110)),
    ("HORNS", "FROST", (255, 215, 90)),
    ("PINCH", "ARCANE ORB", (255, 120, 235)),
]
MAGIC_SIGN_HOLD = 0.22       # seconds a sign must stay up to cast
MAGIC_SIGN_GRACE = 0.15      # short sign dropout that keeps the charge
MAGIC_CAST_COOLDOWN = 1.0    # one full second before the next spell
MAGIC_FLASH_TIME = 1.0
MAGIC_FLASH_Y = 150          # above the hand, so the spell stays visible
MAGIC_RING_RADIUS = 34
# Two hands with two different signs cast one stronger combo spell.
MAGIC_COMBO_HOLD = 0.30
MAGIC_COMBO_COOLDOWN = 1.0
COMBO_FLASH_TIME = 1.4
COMBO_SPELLS = {
    "FIST+PALM": ("INFERNO WAVE", (0, 115, 255)),
    "FIST+PEACE": ("PLASMA STORM", (70, 190, 255)),
    "FIST+HORNS": ("METEOR SHOWER", (0, 175, 255)),
    "FIST+PINCH": ("SUPERNOVA", (130, 225, 255)),
    "HORNS+PALM": ("GLACIER AEGIS", (255, 225, 140)),
    "HORNS+PEACE": ("BLIZZARD STRIKE", (255, 240, 170)),
    "HORNS+PINCH": ("FROZEN SINGULARITY", (255, 205, 130)),
    "PALM+PEACE": ("TESLA DOME", (255, 235, 90)),
    "PALM+PINCH": ("ASTRAL GATE", (255, 130, 240)),
    "PEACE+PINCH": ("STARFALL", (255, 185, 250)),
}

drawing = DrawingEngine(WIDTH, HEIGHT)

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"

# Index-finger toolbar targets. Thickness is a continuous slider.
TOOLBAR = {
    "eraser": (WIDTH - 184, 24, WIDTH - 104, 82),
    "color":  (WIDTH - 94, 24, WIDTH - 14, 82),
}
SLIDER_BOX = (18, 24, WIDTH - 208, 82)
MIN_BRUSH_SIZE = 2
MAX_BRUSH_SIZE = 24

COLORS = [
    ("CYAN", (255, 220, 40)),
    ("PINK", (210, 60, 255)),
    ("GREEN", (70, 255, 120)),
    ("ORANGE", (0, 145, 255)),
    ("WHITE", (245, 245, 245)),
    ("PURPLE", (190, 80, 255)),
    ("RED", (50, 50, 255)),
    ("BLUE", (255, 90, 40)),
    ("YELLOW", (40, 235, 255)),
    ("MAGENTA", (255, 60, 220)),
    ("TEAL", (170, 170, 30)),
    ("GOLD", (30, 190, 255)),
    ("SKY", (255, 210, 120)),
    ("MINT", (170, 255, 190)),
    ("LAVENDER", (255, 180, 230)),
    ("CRIMSON", (40, 20, 210)),
    ("AZURE", (255, 150, 30)),
    ("TURQUOISE", (200, 230, 60)),
    ("VIOLET", (255, 110, 190)),
    ("PEACH", (140, 200, 255)),
    ("INDIGO", (170, 40, 90)),
    ("LIME", (40, 255, 170)),
    ("SALMON", (100, 140, 255)),
    ("SILVER", (190, 190, 190)),
    ("BRONZE", (40, 110, 180)),
    ("DARK", (45, 45, 45)),
]
color_index = 0
# Swatch row under the toolbar. Index finger points at a swatch to pick it.
SWATCH_SIZE = 18
SWATCH_GAP = 4
PALETTE_X = 18
PALETTE_Y = 90

# Geometry shape shading: transparent gray with //// hatch lines.
HATCH_FILL_COLOR = (200, 200, 200)
HATCH_FILL_ALPHA = 0.35
HATCH_LINE_COLOR = (60, 60, 60)
HATCH_LINE_ALPHA = 0.55
HATCH_SPACING = 8
BRUSH_SIZES = [3, 5, 8, 12, 18]
size_index = 1


# ==========================================
# LANDMARK / GESTURE HELPERS
# ==========================================
def distance(a, b, width, height):
    ax, ay = a.x * width, a.y * height
    bx, by = b.x * width, b.y * height
    return math.hypot(ax - bx, ay - by)


def normalized_distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def is_pinching(hand, width, height):
    gap = distance(hand[4], hand[8], width, height)
    # Hand size = wrist to middle finger base.
    hand_size = distance(hand[0], hand[9], width, height)
    limit = max(PINCH_MIN_PIXELS, hand_size * PINCH_RATIO)
    return gap < limit


def pinch_position(hand, width, height):
    return (
        int((hand[4].x + hand[8].x) * 0.5 * width),
        int((hand[4].y + hand[8].y) * 0.5 * height),
    )


def tracked_finger_ids(level):
    """Fingertips used as geometry points: thumb + index, plus unlocked ones."""
    count = min(len(GEOMETRY_FINGERS), 2 + level)
    return [index for index, _ in GEOMETRY_FINGERS[:count]]


def index_tip_position(hand, width, height):
    return int(hand[8].x * width), int(hand[8].y * height)


# Finger chains: (name, MCP, PIP, DIP, TIP) landmark ids.
FINGER_JOINTS = (
    ("index", 5, 6, 7, 8),
    ("middle", 9, 10, 11, 12),
    ("ring", 13, 14, 15, 16),
    ("pinky", 17, 18, 19, 20),
)


def _point3(point):
    return (point.x, point.y, getattr(point, "z", 0.0))


def _distance3(a, b):
    return math.sqrt(
        (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2
    )


def finger_states(hand, world=None):
    """Which fingers are extended. Uses 3D hand points when available.

    World points come from MediaPipe in meters and do not change with the
    camera angle. A tilted hand therefore reads the same as a hand that
    faces the camera. Image points are the fallback.
    """
    if world is not None and len(world) == len(hand):
        source = world
    else:
        source = hand
    points = [_point3(point) for point in source]
    wrist = points[0]
    states = {}
    for name, mcp, pip, dip, tip in FINGER_JOINTS:
        reach_pip = _distance3(wrist, points[pip])
        reach_tip = _distance3(wrist, points[tip])
        states[name] = reach_tip > reach_pip * 1.08
    return states


def fist_from_fingers(fingers):
    return not (fingers["index"] or fingers["middle"]
                or fingers["ring"] or fingers["pinky"])


def index_pointing_from_fingers(fingers):
    return (fingers["index"] and not fingers["middle"]
            and not fingers["ring"] and not fingers["pinky"])


def is_index_pointing(hand, world=None):
    """Index extended; middle, ring and pinky folded. Thumb may rest naturally."""
    return index_pointing_from_fingers(finger_states(hand, world))


def is_fist(hand, world=None):
    return fist_from_fingers(finger_states(hand, world))


def slider_pose_from_fingers(hand, fingers):
    if not (fingers["index"] and fingers["middle"]
            and not fingers["ring"] and not fingers["pinky"]):
        return False
    return normalized_distance(hand[8], hand[12]) < 0.095


def is_two_finger_slider_pose(hand, world=None):
    """Index and middle extended together; ring and pinky folded."""
    return slider_pose_from_fingers(hand, finger_states(hand, world))


def detect_magic_sign(fingers, pinching):
    """Map finger states to a magic sign name, or None."""
    index = fingers["index"]
    middle = fingers["middle"]
    ring = fingers["ring"]
    pinky = fingers["pinky"]
    # OK sign: thumb and index touch, other three fingers open.
    if pinching and middle and ring and pinky:
        return "PINCH"
    if index and middle and ring and pinky:
        return "PALM"
    if index and middle and not ring and not pinky:
        return "PEACE"
    if index and not middle and not ring and pinky:
        return "HORNS"
    if not (index or middle or ring or pinky):
        return "FIST"
    return None


def next_mode(current):
    """Both fists cycle: Free Draw -> Geometry -> Magic -> Free Draw."""
    if current == FREE_DRAW:
        return GEOMETRY
    if current == GEOMETRY:
        return MAGIC
    return FREE_DRAW


def magic_sign_info(sign):
    for name, spell, color in MAGIC_SIGNS:
        if name == sign:
            return spell, color
    return "", (160, 165, 180)


def combo_key(sign_a, sign_b):
    return "+".join(sorted((sign_a, sign_b)))


def combo_info(key):
    return COMBO_SPELLS.get(key, ("", (255, 210, 120)))


def combo_spell_lookup(key):
    return combo_info(key)[0]


class SpellCaster:
    """Turns a held hand sign into one spell cast.

    A sign must stay up for MAGIC_SIGN_HOLD seconds. A dropout shorter than
    MAGIC_SIGN_GRACE keeps the charge. The same sign cannot cast again until
    it is released or another sign takes its place.
    """

    def __init__(self, hold=MAGIC_SIGN_HOLD, cooldown=MAGIC_CAST_COOLDOWN,
                 spell_lookup=None):
        self.hold = hold
        self.cooldown = cooldown
        self.spell_lookup = spell_lookup or (
            lambda name: magic_sign_info(name)[0]
        )
        self.reset()

    def reset(self):
        self.sign = None
        self.since = 0.0
        self.last_seen = None
        self.latch = None
        self.last_cast = -10.0
        self.charge = 0.0

    def update(self, sign, now):
        """Return the spell name on a cast, else None."""
        if sign is None:
            if (self.sign is not None and self.last_seen is not None
                    and now - self.last_seen > MAGIC_SIGN_GRACE):
                self.sign = None
                self.latch = None
                self.charge = 0.0
            return None
        self.last_seen = now
        if sign != self.sign:
            # New sign: start the charge again and drop the old latch.
            self.sign = sign
            self.since = now
            self.latch = None
        self.charge = min(1.0, (now - self.since) / self.hold)
        if (self.charge >= 1.0 and self.latch != sign
                and now - self.last_cast >= self.cooldown):
            self.latch = sign
            self.last_cast = now
            return self.spell_lookup(sign)
        return None

    def cooldown_left(self, now):
        return max(0.0, self.cooldown - (now - self.last_cast))


def palm_center(hand, width, height):
    ids = (0, 5, 9, 13, 17)
    x = sum(hand[i].x for i in ids) / len(ids)
    y = sum(hand[i].y for i in ids) / len(ids)
    return int(x * width), int(y * height)


def two_finger_midpoint(hand, width, height):
    return (
        int((hand[8].x + hand[12].x) * 0.5 * width),
        int((hand[8].y + hand[12].y) * 0.5 * height),
    )


def point_in_box(point, box):
    x, y = point
    x1, y1, x2, y2 = box
    return x1 <= x <= x2 and y1 <= y <= y2


# ==========================================
# DRAWING / GEOMETRY HELPERS
# ==========================================
def draw_glow_point(frame, point, color, pulse=0.0):
    """Bright fingertip marker with a soft pulsing ring."""
    radius = 10 + int(3 * pulse)
    cv2.circle(frame, point, radius + 7, color, 1, cv2.LINE_AA)
    cv2.circle(frame, point, radius, color, 2, cv2.LINE_AA)
    cv2.circle(frame, point, 4, (255, 255, 255), -1, cv2.LINE_AA)


def put_label(frame, text, org, scale, color, thickness=1,
              font=cv2.FONT_HERSHEY_SIMPLEX):
    """Text with a dark shadow so it stays readable on bright video."""
    cv2.putText(frame, text, (org[0] + 1, org[1] + 1), font, scale,
                (10, 10, 14), thickness, cv2.LINE_AA)
    cv2.putText(frame, text, org, font, scale, color, thickness, cv2.LINE_AA)


def blend_panel(frame, p1, p2, color=HUD_PANEL_COLOR, alpha=HUD_PANEL_ALPHA):
    """Dark glass panel: the video stays visible under it."""
    h, w = frame.shape[:2]
    x1, y1 = max(0, p1[0]), max(0, p1[1])
    x2, y2 = min(w, p2[0]), min(h, p2[1])
    if x1 >= x2 or y1 >= y2:
        return
    roi = frame[y1:y2, x1:x2]
    overlay = np.empty_like(roi)
    overlay[:] = color
    frame[y1:y2, x1:x2] = cv2.addWeighted(
        overlay, alpha, roi, 1.0 - alpha, 0
    )


def draw_corner_marks(frame, p1, p2, color, length=9, thickness=2):
    """Four bright corner marks for a tech-panel look."""
    x1, y1 = p1
    x2, y2 = p2
    for cx, cy, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1),
                           (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(frame, (cx, cy), (cx + dx * length, cy), color,
                 thickness, cv2.LINE_AA)
        cv2.line(frame, (cx, cy), (cx, cy + dy * length), color,
                 thickness, cv2.LINE_AA)


class PointSmoother:
    """Exponential smoothing for fingertip points to remove hand jitter."""

    def __init__(self, alpha=GEO_SMOOTH_ALPHA):
        self.alpha = alpha
        self.points = {}

    def clear(self):
        self.points.clear()

    def smooth(self, key, point):
        old = self.points.get(key)
        if old is None:
            self.points[key] = (float(point[0]), float(point[1]))
            return (int(point[0]), int(point[1]))
        x = old[0] + (point[0] - old[0]) * self.alpha
        y = old[1] + (point[1] - old[1]) * self.alpha
        self.points[key] = (x, y)
        return (int(round(x)), int(round(y)))


def clean_polygon_points(points, min_gap=6):
    """Drop points that sit almost on top of an earlier point."""
    result = []
    for point in points:
        if all((point[0] - other[0]) ** 2 + (point[1] - other[1]) ** 2
               >= min_gap * min_gap for other in result):
            result.append(point)
    return result


def polygon_area(points):
    area = 0.0
    count = len(points)
    for index in range(count):
        x1, y1 = points[index]
        x2, y2 = points[(index + 1) % count]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def draw_glow_line(frame, start, end, color, thickness=2):
    """Bright line with a soft darker glow under it."""
    glow = tuple(int(c * 0.35) for c in color)
    cv2.line(frame, start, end, glow, thickness + 5, cv2.LINE_AA)
    cv2.line(frame, start, end, color, thickness, cv2.LINE_AA)


def draw_glowing_polygon(frame, points, color, pulse=0.0):
    count = len(points)
    for index in range(count):
        draw_glow_line(frame, points[index], points[(index + 1) % count],
                       color, 2)
    for point in points:
        draw_glow_point(frame, point, color, pulse)


def draw_geometry_hud(frame, geometry_level, pending, now, flash_text, flash_until):
    """Compact glass panel with fingertip chips. It hides very little video."""
    tracked = tracked_finger_ids(geometry_level)
    x1, y1, x2, y2 = 14, 12, 306, 76
    blend_panel(frame, (x1, y1), (x2, y2))
    cv2.rectangle(frame, (x1, y1), (x2, y2), (50, 110, 130), 1)
    draw_corner_marks(frame, (x1, y1), (x2, y2), (0, 210, 240))

    title = "GEOMETRY TRACKING"
    put_label(frame, title, (x1 + 10, y1 + 19), 0.36, (0, 235, 255), 1)
    title_w = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)[0][0]

    # Two pips show the double-fist progress. Both lit = level up.
    pip_x = x1 + 18 + title_w
    pip_y = y1 + 14
    for pip in range(CLEAR_FISTS_NEEDED):
        center = (pip_x + pip * 18, pip_y)
        if pip < pending:
            cv2.circle(frame, center, 5, (0, 150, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, center, 8, (0, 110, 200), 1, cv2.LINE_AA)
        else:
            cv2.circle(frame, center, 5, (95, 100, 120), 1, cv2.LINE_AA)

    if geometry_level >= len(GEOMETRY_FINGERS) - 2:
        hint, hint_color = "ALL FINGERS TRACKED", (100, 255, 140)
    else:
        next_name = GEOMETRY_FINGERS[geometry_level + 2][1]
        if pending:
            hint, hint_color = f"1 MORE FIST: {next_name}", (0, 160, 255)
        else:
            hint, hint_color = f"2 FISTS: ADD {next_name}", (220, 225, 235)
    hint_w = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)[0][0]
    hint_x = max(x2 - 10 - hint_w, pip_x + 36)
    put_label(frame, hint, (hint_x, y1 + 19), 0.36, hint_color, 1)

    chip_w, chip_h, gap = 50, 24, 6
    chip_x0 = x1 + 10
    chip_y = y1 + 30
    for position, (finger_index, name) in enumerate(GEOMETRY_FINGERS):
        cx = chip_x0 + position * (chip_w + gap)
        color = GEOMETRY_FINGER_COLORS[finger_index]
        if finger_index in tracked:
            glow = tuple(int(c * 0.4) for c in color)
            cv2.rectangle(frame, (cx - 2, chip_y - 2),
                          (cx + chip_w + 2, chip_y + chip_h + 2), glow, 1)
            cv2.rectangle(frame, (cx, chip_y), (cx + chip_w, chip_y + chip_h),
                          (52, 48, 66), -1)
            cv2.rectangle(frame, (cx, chip_y), (cx + chip_w, chip_y + chip_h),
                          color, 2)
            text_color = (248, 248, 248)
        else:
            cv2.rectangle(frame, (cx, chip_y), (cx + chip_w, chip_y + chip_h),
                          (30, 30, 40), -1)
            cv2.rectangle(frame, (cx, chip_y), (cx + chip_w, chip_y + chip_h),
                          (75, 80, 100), 1)
            text_color = (105, 110, 128)
        name_w = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)[0][0]
        put_label(frame, name, (cx + (chip_w - name_w) // 2, chip_y + 17),
                  0.36, text_color, 1)

    if flash_text and now < flash_until:
        draw_spell_flash(frame, flash_text, now, flash_until,
                         GEOMETRY_FLASH_TIME, (40, 200, 255))


def draw_spell_flash(frame, text, now, until, duration, color, y=GEO_FLASH_Y):
    """Big centered text with two expanding rings, used for mode messages."""
    progress = 1.0 - (until - now) / duration
    remaining = 1.0 - progress
    ring_color = _fade_color(color, remaining)
    center = (frame.shape[1] // 2, y - 12)
    for ring in range(2):
        radius = int(24 + (progress + ring * 0.25) * 90)
        cv2.circle(frame, center, radius, ring_color, 2, cv2.LINE_AA)
    pulse = 1.0 if int(now * 10) % 2 == 0 else 0.8
    text_color = _fade_color(color, pulse + 0.2)
    text_w = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.9, 2)[0][0]
    tx = (frame.shape[1] - text_w) // 2
    cv2.putText(frame, text, (tx + 2, y + 2),
                cv2.FONT_HERSHEY_DUPLEX, 0.9, (10, 10, 20), 5, cv2.LINE_AA)
    cv2.putText(frame, text, (tx, y),
                cv2.FONT_HERSHEY_DUPLEX, 0.9, text_color, 2, cv2.LINE_AA)


def _fade_color(color, factor):
    factor = max(0.0, min(1.0, factor))
    return (int(color[0] * factor), int(color[1] * factor),
            int(color[2] * factor))


def draw_cast_ring(frame, origin, color, charge, charged, now):
    """Charge ring with three orbiting sparks around one hand."""
    ring = color if charged else _fade_color(color, 0.4)
    radius = MAGIC_RING_RADIUS
    cv2.circle(frame, origin, radius + 4, _fade_color(color, 0.25), 1,
               cv2.LINE_AA)
    arc_ratio = 1.0 if charged else charge
    if arc_ratio > 0.0:
        cv2.ellipse(frame, origin, (radius, radius), 0,
                    -90, -90 + int(360 * arc_ratio), ring, 3, cv2.LINE_AA)
    for dot in range(3):
        angle = now * (5.0 if charged else 2.5) + dot * math.tau / 3
        point = (int(origin[0] + math.cos(angle) * radius),
                 int(origin[1] + math.sin(angle) * radius))
        cv2.circle(frame, point, 3, ring, -1, cv2.LINE_AA)


def draw_combo_link(frame, anchors, color, charge, charged, now):
    """Energy link between two hands while a combo spell charges."""
    first, second = anchors
    strength = 1.0 if charged else charge
    glow = _fade_color(color, 0.35 + 0.35 * strength)
    cv2.line(frame, first, second, glow, 2 + int(2 * strength), cv2.LINE_AA)
    for spark in range(4):
        phase = (now * (2.2 if charged else 1.2) + spark / 4.0) % 1.0
        point = (
            int(first[0] + (second[0] - first[0]) * phase),
            int(first[1] + (second[1] - first[1]) * phase),
        )
        cv2.circle(frame, point, 4, _fade_color(color, 0.95), -1, cv2.LINE_AA)
    for anchor in anchors:
        cv2.circle(frame, anchor, MAGIC_RING_RADIUS, glow, 2, cv2.LINE_AA)
    midpoint = ((first[0] + second[0]) // 2, (first[1] + second[1]) // 2)
    orb = int(8 + 14 * strength)
    cv2.circle(frame, midpoint, orb + 6, _fade_color(color, 0.35), 2,
               cv2.LINE_AA)
    cv2.circle(frame, midpoint, orb, _fade_color(color, 0.85), -1,
               cv2.LINE_AA)
    cv2.circle(frame, midpoint, max(2, orb // 2), (255, 255, 255), -1,
               cv2.LINE_AA)


def draw_magic_hud(frame, active_signs, charge, now, flash_text, flash_until,
                   flash_color=(235, 120, 255), combo_name="",
                   combo_color=(255, 210, 120),
                   flash_duration=MAGIC_FLASH_TIME, cooldown=0.0):
    """Compact glass panel with the five signs and cast progress."""
    active = set(active_signs)
    x1, y1, x2, y2 = 14, 12, 306, 76
    blend_panel(frame, (x1, y1), (x2, y2))
    cv2.rectangle(frame, (x1, y1), (x2, y2), (120, 70, 140), 1)
    draw_corner_marks(frame, (x1, y1), (x2, y2), (235, 120, 255))

    title = "MAGIC SIGNS"
    put_label(frame, title, (x1 + 10, y1 + 19), 0.36, (235, 160, 255), 1)
    title_w = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)[0][0]
    if combo_name:
        hint, hint_color = f"COMBO: {combo_name}", combo_color
    elif active_signs:
        hint, hint_color = magic_sign_info(next(iter(active_signs)))
    elif cooldown > 0.0:
        hint, hint_color = "RECHARGING", (90, 180, 255)
    else:
        hint, hint_color = "HOLD A SIGN TO CAST", (220, 225, 235)
    hint_scale = 0.36
    left_limit = x1 + 20 + title_w
    hint_w = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, hint_scale,
                             1)[0][0]
    if x2 - 10 - hint_w < left_limit:
        hint_scale = 0.30
        hint_w = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, hint_scale,
                                 1)[0][0]
    hint_x = max(x2 - 10 - hint_w, left_limit)
    put_label(frame, hint, (hint_x, y1 + 19), hint_scale, hint_color, 1)

    chip_w, chip_h, gap = 50, 24, 6
    chip_x0 = x1 + 10
    chip_y = y1 + 30
    for position, (sign, _, sign_color) in enumerate(MAGIC_SIGNS):
        cx = chip_x0 + position * (chip_w + gap)
        if sign in active:
            glow = tuple(int(c * 0.4) for c in sign_color)
            cv2.rectangle(frame, (cx - 2, chip_y - 2),
                          (cx + chip_w + 2, chip_y + chip_h + 2), glow, 1)
            cv2.rectangle(frame, (cx, chip_y), (cx + chip_w, chip_y + chip_h),
                          (52, 48, 66), -1)
            cv2.rectangle(frame, (cx, chip_y), (cx + chip_w, chip_y + chip_h),
                          sign_color, 2)
            bar_w = int((chip_w - 2) * max(0.0, min(1.0, charge)))
            if bar_w > 0:
                bar_color = combo_color if combo_name else sign_color
                cv2.rectangle(frame, (cx + 1, chip_y + chip_h - 4),
                              (cx + 1 + bar_w, chip_y + chip_h - 1),
                              bar_color, -1)
            text_color = (248, 248, 248)
        else:
            cv2.rectangle(frame, (cx, chip_y), (cx + chip_w, chip_y + chip_h),
                          (30, 30, 40), -1)
            cv2.rectangle(frame, (cx, chip_y), (cx + chip_w, chip_y + chip_h),
                          (75, 80, 100), 1)
            text_color = (150, 155, 175)
        name_w = cv2.getTextSize(sign, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)[0][0]
        put_label(frame, sign, (cx + (chip_w - name_w) // 2, chip_y + 16),
                  0.36, text_color, 1)

    if cooldown > 0.0:
        # Recharge bar along the bottom edge of the panel.
        total = max(MAGIC_CAST_COOLDOWN, 0.001)
        fill = int((x2 - x1 - 16) * max(0.0, min(1.0, 1.0 - cooldown / total)))
        cv2.rectangle(frame, (x1 + 8, y2 - 7), (x2 - 8, y2 - 4),
                      (45, 40, 58), -1)
        if fill > 0:
            cv2.rectangle(frame, (x1 + 8, y2 - 7),
                          (x1 + 8 + fill, y2 - 4), (90, 180, 255), -1)

    if flash_text and now < flash_until:
        draw_spell_flash(frame, flash_text, now, flash_until,
                         flash_duration, flash_color, MAGIC_FLASH_Y)


def sort_polygon_points(points):
    if len(points) < 3:
        return points
    center_x = sum(p[0] for p in points) / len(points)
    center_y = sum(p[1] for p in points) / len(points)
    return sorted(
        points,
        key=lambda p: math.atan2(p[1] - center_y, p[0] - center_x),
    )


def fill_hatched_polygon(frame, points):
    """Fill a closed shape with transparent gray and //// hatch lines."""
    if len(points) < 3:
        return
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x1 = max(0, min(xs) - 1)
    y1 = max(0, min(ys) - 1)
    x2 = min(frame.shape[1], max(xs) + 2)
    y2 = min(frame.shape[0], max(ys) + 2)
    if x1 >= x2 or y1 >= y2:
        return
    w, h = x2 - x1, y2 - y1
    mask = np.zeros((h, w), dtype=np.uint8)
    polygon = np.array([[p[0] - x1, p[1] - y1] for p in points], dtype=np.int32)
    cv2.fillPoly(mask, [polygon], 255, cv2.LINE_8)
    inside = mask > 0
    if not inside.any():
        return

    roi = frame[y1:y2, x1:x2]
    result = roi.astype(np.float32)
    # Transparent gray shade, inside the shape only.
    fill = np.array(HATCH_FILL_COLOR, dtype=np.float32)
    result[inside] = (
        result[inside] * (1.0 - HATCH_FILL_ALPHA) + fill * HATCH_FILL_ALPHA
    )
    # Hatch lines in the "/" direction, clipped to the shape.
    hatch = np.zeros((h, w), dtype=np.uint8)
    for offset in range(0, w + h, HATCH_SPACING):
        cv2.line(hatch, (offset, 0), (0, offset), 255, 1, cv2.LINE_AA)
    strength = (hatch.astype(np.float32) / 255.0) * HATCH_LINE_ALPHA
    strength[~inside] = 0.0
    line_color = np.array(HATCH_LINE_COLOR, dtype=np.float32)
    result = result * (1.0 - strength[..., None]) + line_color * strength[..., None]
    frame[y1:y2, x1:x2] = np.clip(result, 0, 255).astype(np.uint8)


def draw_hand_skeleton(frame, hand, color=(255, 180, 0), thickness=2):
    points = [
        (int(point.x * frame.shape[1]), int(point.y * frame.shape[0]))
        for point in hand
    ]
    for connection in mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS:
        cv2.line(
            frame, points[connection.start], points[connection.end],
            color, thickness, cv2.LINE_AA,
        )
    for point in points:
        cv2.circle(frame, point, 3, (0, 255, 255), -1, cv2.LINE_AA)


FINGER_CHAINS = (
    ({0, 5, 9, 13, 17}, (85, 95, 60)),
    ({1, 2, 3, 4}, (0, 150, 210)),
    ({5, 6, 7, 8}, (70, 185, 110)),
    ({9, 10, 11, 12}, (205, 145, 45)),
    ({13, 14, 15, 16}, (185, 75, 165)),
    ({17, 18, 19, 20}, (60, 115, 205)),
)


def _skeleton_links():
    links = []
    for connection in mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS:
        a, b = connection.start, connection.end
        color = (120, 100, 40)
        for members, chain_color in FINGER_CHAINS:
            if a in members and b in members:
                color = chain_color
                break
        links.append((a, b, color))
    return links


SKELETON_LINKS = _skeleton_links()


def draw_finger_skeleton(frame, hand):
    """Thin skeleton with one color per finger."""
    points = [
        (int(point.x * frame.shape[1]), int(point.y * frame.shape[0]))
        for point in hand
    ]
    for a, b, color in SKELETON_LINKS:
        cv2.line(frame, points[a], points[b], color, 1, cv2.LINE_AA)
    for index in (4, 8, 12, 16, 20):
        cv2.circle(frame, points[index], 2, (230, 230, 230), -1, cv2.LINE_AA)


# ==========================================
# INDEX-FINGER TOOLBAR UI
# ==========================================
def draw_toolbar_icon(frame, key, x1, y1, color):
    cx, cy = x1 + 17, y1 + 29
    if key == "eraser":
        pts = [(cx - 7, cy + 4), (cx - 1, cy - 7), (cx + 9, cy - 2), (cx + 3, cy + 9)]
        cv2.fillConvexPoly(frame, np.array(pts, dtype=np.int32), color, cv2.LINE_AA)
        cv2.line(frame, (cx - 4, cy + 1), (cx + 6, cy + 6), (245, 245, 245), 1, cv2.LINE_AA)
    elif key == "color":
        cv2.circle(frame, (cx, cy), 9, color, -1, cv2.LINE_AA)
        for dx, dy, dot in [(-3, -3, (0, 255, 255)), (4, -4, (255, 100, 180)), (4, 4, (80, 255, 120))]:
            cv2.circle(frame, (cx + dx, cy + dy), 2, dot, -1, cv2.LINE_AA)


def palette_box(index):
    x1 = PALETTE_X + index * (SWATCH_SIZE + SWATCH_GAP)
    return (x1, PALETTE_Y, x1 + SWATCH_SIZE, PALETTE_Y + SWATCH_SIZE)


def draw_toolbar(frame):
    """Free-draw controls only. Geometry mode deliberately has a clean HUD."""
    labels = [
        ("eraser", "ERASE", (80, 80, 255)),
        ("color", "COLOR", drawing.color),
    ]
    for key, label, color in labels:
        x1, y1, x2, y2 = TOOLBAR[key]
        active = key == "eraser" and drawing.eraser
        border = (0, 255, 120) if active else color
        fill = (35, 65, 48) if active else (35, 35, 48)
        cv2.rectangle(frame, (x1, y1), (x2, y2), fill, -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), border, 2)
        cv2.line(frame, (x1 + 2, y1 + 1), (x2 - 2, y1 + 1),
                 tuple(min(255, c + 55) for c in border), 1, cv2.LINE_AA)
        draw_toolbar_icon(frame, key, x1, y1, border)
        put_label(frame, label, (x1 + 31, y1 + 34), 0.36, (245, 245, 245), 1)

    x1, y1, x2, y2 = SLIDER_BOX
    cv2.rectangle(frame, (x1, y1), (x2, y2), (35, 35, 48), -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (110, 130, 150), 1)
    track_y = y1 + 39
    left, right = x1 + 16, x2 - 16
    cv2.line(frame, (left, track_y), (right, track_y), (150, 150, 150), 4, cv2.LINE_AA)
    ratio = (drawing.base_width - MIN_BRUSH_SIZE) / (MAX_BRUSH_SIZE - MIN_BRUSH_SIZE)
    knob_x = int(left + ratio * (right - left))
    cv2.line(frame, (left, track_y), (knob_x, track_y), (0, 200, 220), 4, cv2.LINE_AA)
    cv2.circle(frame, (knob_x, track_y), 13, (0, 110, 150), 1, cv2.LINE_AA)
    cv2.circle(frame, (knob_x, track_y), 9, (0, 255, 220), -1, cv2.LINE_AA)
    cv2.circle(frame, (knob_x, track_y), 3, (255, 255, 255), -1, cv2.LINE_AA)
    put_label(frame, f"BRUSH SIZE: {drawing.base_width}px  |  INDEX + MIDDLE TOUCH, SLIDE",
              (x1 + 12, y1 + 20), 0.43, (245, 245, 245), 1)

    # All color swatches. Point with the index finger to pick one.
    for index, (_, color) in enumerate(COLORS):
        sx1, sy1, sx2, sy2 = palette_box(index)
        cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), color, -1)
        if index == color_index:
            cv2.rectangle(frame, (sx1 - 2, sy1 - 2), (sx2 + 2, sy2 + 2),
                          (245, 245, 245), 2)
        else:
            cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), (90, 90, 90), 1)


def set_thickness_from_x(x):
    x1, _, x2, _ = SLIDER_BOX
    left, right = x1 + 16, x2 - 16
    ratio = max(0.0, min(1.0, (x - left) / max(1, right - left)))
    width = round(MIN_BRUSH_SIZE + ratio * (MAX_BRUSH_SIZE - MIN_BRUSH_SIZE))
    drawing.set_width(width)

def activate_toolbar(target):
    global color_index
    drawing.stop_drawing()
    if target == "eraser":
        drawing.eraser = not drawing.eraser
        print("ERASER:", "ON" if drawing.eraser else "OFF")
    elif target == "color":
        color_index = (color_index + 1) % len(COLORS)
        name, color = COLORS[color_index]
        drawing.set_color(color)
        drawing.eraser = False
        print("COLOR:", name)
    elif target.startswith("swatch:"):
        color_index = int(target.split(":", 1)[1])
        name, color = COLORS[color_index]
        drawing.set_color(color)
        drawing.eraser = False
        print("COLOR:", name)


# ==========================================
# CAMERA + MAIN LOOP
# ==========================================
class CameraReader:
    """Read frames in a background thread and keep only the newest frame.

    Windows often ignores CAP_PROP_BUFFERSIZE, so the camera driver can queue
    old frames. Reading in a thread lets the app skip the queue and always
    draw with the latest frame.
    """

    def __init__(self, camera):
        self.camera = camera
        self._lock = threading.Lock()
        self._frame = None
        self._has_new_frame = False
        self._running = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def _read_loop(self):
        while self._running:
            ok, frame = self.camera.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame = frame
                self._has_new_frame = True

    def read(self):
        """Return (True, frame) once per new frame, else (False, None)."""
        with self._lock:
            if not self._has_new_frame:
                return False, None
            self._has_new_frame = False
            return True, self._frame

    def release(self):
        self._running = False
        self.camera.release()
        self._thread.join(timeout=1.0)


def open_virtual_camera():
    """Open the virtual camera for video calls, or return None."""
    if not VIRTUAL_CAMERA_ENABLED:
        return None
    try:
        import pyvirtualcam
    except ImportError:
        print("VIRTUAL CAMERA: pyvirtualcam is not installed (optional).")
        print("  To use it: pip install pyvirtualcam, then install OBS Studio")
        print("  and start its Virtual Camera driver once.")
        return None
    try:
        virtual_camera = pyvirtualcam.Camera(
            WIDTH, HEIGHT, VIRTUAL_CAMERA_FPS,
            fmt=pyvirtualcam.PixelFormat.BGR,
        )
    except Exception as error:
        print("VIRTUAL CAMERA: could not start:", error)
        print("  Check that OBS Virtual Camera is installed and not in use.")
        return None
    print(f"VIRTUAL CAMERA: live as '{virtual_camera.device}'.")
    print("  Pick that camera in your video call app.")
    return virtual_camera


def open_camera():
    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        camera.release()
        # DirectShow fallback can help on some Windows camera drivers.
        camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            "HANDSPELL could not open camera 0. Close other camera apps and try again."
        )
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    # Keep only the newest frame in the camera queue to reduce latency.
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return CameraReader(camera)


class FistTracker:
    """Follow one closed fist over time.

    update(fist_x, now) returns:
      "undo" / "redo": the fist swung left / right
      "hold": the fist is still and can count for the clear gesture
      None: no usable fist, cooldown, or movement
    """

    def __init__(self):
        self.samples = deque()   # (time, x) while a fist is visible
        self.last_seen = None
        self.cooldown_until = 0.0
        self.must_open = False   # after a swing, clear needs an open hand

    def reset(self):
        self.samples.clear()
        self.last_seen = None
        self.cooldown_until = 0.0
        self.must_open = False

    def _lose_fist(self):
        # Fist gone: drop swing samples and unlock holds, but keep the cooldown
        # timer. The cooldown must always last SWING_COOLDOWN seconds.
        self.samples.clear()
        self.last_seen = None
        self.must_open = False

    def update(self, fist_x, now):
        if fist_x is None:
            # Keep state across very short gaps (motion blur can drop a frame).
            if self.last_seen is not None and now - self.last_seen > FIST_GAP_GRACE:
                self._lose_fist()
            return None

        if self.last_seen is not None and now - self.last_seen > FIST_GAP_GRACE:
            self._lose_fist()
        self.last_seen = now

        if now < self.cooldown_until:
            self.samples.clear()
            return None

        self.samples.append((now, fist_x))
        while now - self.samples[0][0] > SWING_TIME_WINDOW:
            self.samples.popleft()

        # Swing = moved SWING_DISTANCE sideways within SWING_TIME_WINDOW.
        dx = fist_x - self.samples[0][1]
        if abs(dx) >= SWING_DISTANCE:
            self.samples.clear()
            self.cooldown_until = now + SWING_COOLDOWN
            self.must_open = True
            return "undo" if dx < 0 else "redo"

        if self.must_open:
            return None
        return "hold" if self._is_still(now) else None

    def _is_still(self, now):
        recent = [x for t, x in self.samples if now - t <= SWING_STILL_SPAN]
        return max(recent) - min(recent) < SWING_STILL_RANGE


def main():
    global mode
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing hand_landmarker.task at: {MODEL_PATH}\n"
            "Keep the model file in the same folder as main.py."
        )

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=HAND_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=HAND_PRESENCE_CONFIDENCE,
        min_tracking_confidence=HAND_TRACKING_CONFIDENCE,
    )

    camera = open_camera()
    virtual_camera = open_virtual_camera()
    cv2.namedWindow("HANDSPELL", cv2.WINDOW_NORMAL)
    # The window is larger than the 640x480 frame, so the footage is easier to see.
    cv2.resizeWindow("HANDSPELL", 1100, 825)
    print("HANDSPELL READY")
    print("FREE DRAW: Pinch and move to draw or erase.")
    print("INDEX POINT: Select ERASE/COLOR. INDEX + MIDDLE touching: slide across top bar.")
    print("FREE DRAW: Make a fist twice to clear the canvas.")
    print("FREE DRAW: Swing a fist left to undo, right to redo.")
    print("GEOMETRY: Two pinches = line; pinch + open hands = shaded shape.")
    print("GEOMETRY: Make a fist twice to track the next finger (thumb + index first).")
    print("MAGIC: Hold a sign to cast: fist=fire, palm=shield, peace=storm, horns=frost, pinch=orb.")
    print("MAGIC COMBO: Hold two different signs with both hands for a combo spell.")
    print("BOTH FISTS: Switch modes (Free Draw, Geometry, Magic) | C: Clear | Q: Quit")

    fist_frames = 0
    fist_was_active = False
    clear_frames = 0
    clear_was_active = False
    clear_fists_done = 0
    last_clear_fist_time = 0.0
    fist_tracker = FistTracker()
    # Geometry mode: each confirmed double fist adds one more fingertip.
    geometry_level = 0
    geo_fist_frames = 0
    geo_fist_active = False
    geo_fists_done = 0
    last_geo_fist_time = 0.0
    geo_flash_text = ""
    geo_flash_until = 0.0
    smoother = PointSmoother()
    # Magic mode: single signs, two-hand combos and active spell effects.
    magic_engine = MagicEngine()
    caster = SpellCaster()
    combo_caster = SpellCaster(
        MAGIC_COMBO_HOLD, MAGIC_COMBO_COOLDOWN, combo_spell_lookup
    )
    magic_signs = ()
    magic_origin = None
    magic_anchors = None
    magic_charge = 0.0
    magic_flash_text = ""
    magic_flash_until = 0.0
    magic_flash_color = (235, 120, 255)
    magic_flash_duration = MAGIC_FLASH_TIME
    magic_combo_name = ""
    magic_combo_color = (255, 210, 120)
    magic_cooldown = 0.0

    # Track the currently hovered target. Moving directly to another button
    # selects it immediately; returning to the same button requires leaving it.
    last_toolbar_target = None
    last_timestamp_ms = 0
    failed_reads = 0
    previous_time = time.perf_counter()

    try:
        with HandLandmarker.create_from_options(options) as landmarker:
            while True:
                success, frame = camera.read()
                if not success or frame is None:
                    failed_reads += 1
                    if failed_reads >= 10:
                        print("ERROR: Camera stopped returning frames (10 failed reads).")
                        break
                    time.sleep(0.03)
                    continue
                failed_reads = 0

                # Mirror the preview so hand movement feels natural.
                frame = cv2.flip(frame, 1)
                if frame.shape[1] != WIDTH or frame.shape[0] != HEIGHT:
                    frame = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
                height, width = frame.shape[:2]

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = max(int(time.monotonic() * 1000), last_timestamp_ms + 1)
                last_timestamp_ms = timestamp_ms
                result = landmarker.detect_for_video(mp_image, timestamp_ms)
                hands = result.hand_landmarks or []

                worlds = result.hand_world_landmarks or []
                hand_states = []
                for hand_number, hand in enumerate(hands):
                    world = (
                        worlds[hand_number]
                        if hand_number < len(worlds) else None
                    )
                    fingers = finger_states(hand, world)
                    hand_states.append({
                        "landmarks": hand,
                        "fingers": fingers,
                        "pinching": is_pinching(hand, width, height),
                        "fist": fist_from_fingers(fingers),
                        "index_pointing": index_pointing_from_fingers(fingers),
                        "pinch_point": pinch_position(hand, width, height),
                        "index_tip": index_tip_position(hand, width, height),
                        "slider_pose": slider_pose_from_fingers(hand, fingers),
                        "slider_point": two_finger_midpoint(hand, width, height),
                    })

                # ---------------- FREE-DRAW TOOLBAR ----------------
                toolbar_target = None
                index_toolbar_hand = None
                slider_hand = None
                if mode == FREE_DRAW:
                    for hand_data in hand_states:
                        if hand_data["slider_pose"] and point_in_box(
                            hand_data["slider_point"], SLIDER_BOX
                        ):
                            slider_hand = hand_data
                            break

                    for hand_data in hand_states:
                        if not hand_data["index_pointing"]:
                            continue
                        tip = hand_data["index_tip"]
                        for name in ("eraser", "color"):
                            if point_in_box(tip, TOOLBAR[name]):
                                toolbar_target = name
                                index_toolbar_hand = hand_data
                                break
                        if toolbar_target is None:
                            for index in range(len(COLORS)):
                                if point_in_box(tip, palette_box(index)):
                                    toolbar_target = f"swatch:{index}"
                                    index_toolbar_hand = hand_data
                                    break
                        if toolbar_target:
                            break

                if toolbar_target is not None and toolbar_target != last_toolbar_target:
                    activate_toolbar(toolbar_target)
                if slider_hand is not None:
                    set_thickness_from_x(slider_hand["slider_point"][0])
                    drawing.stop_drawing()
                last_toolbar_target = toolbar_target
                toolbar_hand_present = (
                    index_toolbar_hand is not None or slider_hand is not None
                )

                # ---------------- BOTH FISTS: SWITCH MODES ----------------
                both_fists = (
                    len(hand_states) == 2 and all(h["fist"] for h in hand_states)
                )
                if both_fists:
                    fist_frames += 1
                else:
                    fist_frames = 0

                if fist_frames >= FIST_CONFIRM_FRAMES and not fist_was_active:
                    mode = next_mode(mode)
                    drawing.stop_drawing()
                    clear_frames = 0
                    clear_was_active = False
                    clear_fists_done = 0
                    geometry_level = 0
                    geo_fist_frames = 0
                    geo_fist_active = False
                    geo_fists_done = 0
                    geo_flash_text = ""
                    geo_flash_until = 0.0
                    smoother.clear()
                    fist_tracker.reset()
                    magic_engine.reset()
                    caster.reset()
                    combo_caster.reset()
                    magic_signs = ()
                    magic_origin = None
                    magic_anchors = None
                    magic_charge = 0.0
                    magic_flash_text = ""
                    magic_flash_until = 0.0
                    magic_combo_name = ""
                    magic_cooldown = 0.0
                    mode_label = (
                        "GEOMETRY" if mode == GEOMETRY
                        else "MAGIC" if mode == MAGIC
                        else "FREE DRAW"
                    )
                    print("MODE:", mode_label)
                    fist_was_active = True
                if not both_fists:
                    fist_was_active = False

                # ---------------- ONE FIST: SWING = UNDO/REDO, HOLD = CLEAR ----------------
                single_fist = (
                    len(hand_states) >= 1
                    and sum(h["fist"] for h in hand_states) == 1
                    and not both_fists
                    and not toolbar_hand_present
                )
                now_fist = time.monotonic()
                pulse = 0.5 + 0.5 * math.sin(now_fist * 6.0)
                fist_x = None
                if single_fist:
                    fist_hand = next(h for h in hand_states if h["fist"])
                    # Middle finger base is a stable point on a closed fist.
                    fist_x = int(fist_hand["landmarks"][9].x * width)

                fist_event = fist_tracker.update(fist_x, now_fist)
                # Left swing = undo, right swing = redo (free draw only). The
                # tracker ignores other fist motion for SWING_COOLDOWN seconds.
                if mode == FREE_DRAW:
                    if fist_event == "undo":
                        print("UNDO" if drawing.undo() else "UNDO: NOTHING TO UNDO")
                    elif fist_event == "redo":
                        print("REDO" if drawing.redo() else "REDO: NOTHING TO REDO")
                if fist_event in ("undo", "redo"):
                    # A swinging fist is not a calm fist: drop any pending count.
                    clear_fists_done = 0
                    geo_fists_done = 0

                if mode == FREE_DRAW and fist_event == "hold":
                    clear_frames += 1
                else:
                    clear_frames = 0
                    clear_was_active = False

                if (
                    mode == FREE_DRAW
                    and clear_frames >= FIST_CONFIRM_FRAMES
                    and not clear_was_active
                ):
                    clear_was_active = True
                    # Each confirmed fist counts once. Two fast fists clear the canvas.
                    if now_fist - last_clear_fist_time > CLEAR_FIST_WINDOW:
                        clear_fists_done = 0
                    clear_fists_done += 1
                    last_clear_fist_time = now_fist
                    if clear_fists_done >= CLEAR_FISTS_NEEDED:
                        drawing.clear()
                        clear_fists_done = 0
                        print("CANVAS CLEARED")
                    else:
                        print(
                            f"FIST {clear_fists_done}/{CLEAR_FISTS_NEEDED}: "
                            "make one more fist to clear"
                        )

                # ---------------- GEOMETRY FIST: ADD MORE FINGERS ----------------
                if mode == GEOMETRY and fist_event == "hold":
                    geo_fist_frames += 1
                else:
                    geo_fist_frames = 0
                    geo_fist_active = False

                if (
                    mode == GEOMETRY
                    and geo_fist_frames >= FIST_CONFIRM_FRAMES
                    and not geo_fist_active
                ):
                    geo_fist_active = True
                    # Same confirm rule as clear: two fists within the window.
                    if now_fist - last_geo_fist_time > CLEAR_FIST_WINDOW:
                        geo_fists_done = 0
                    geo_fists_done += 1
                    last_geo_fist_time = now_fist
                    if geo_fists_done >= CLEAR_FISTS_NEEDED:
                        geo_fists_done = 0
                        max_level = len(GEOMETRY_FINGERS) - 2
                        if geometry_level < max_level:
                            geometry_level += 1
                            added = GEOMETRY_FINGERS[geometry_level + 1][1]
                            geo_flash_text = (
                                "ALL FINGERS TRACKED!"
                                if geometry_level == max_level
                                else f"{added} FINGER TRACKED!"
                            )
                            print("GEOMETRY:", geo_flash_text)
                        else:
                            geo_flash_text = "ALL FINGERS ALREADY TRACKED"
                        geo_flash_until = now_fist + GEOMETRY_FLASH_TIME
                    else:
                        print("GEOMETRY FIST 1/2: make one more fist")

                # ---------------- FREE DRAW MODE ----------------
                if mode == FREE_DRAW:
                    drawing_active = False
                    for hand_data in hand_states:
                        draw_hand_skeleton(frame, hand_data["landmarks"])

                    # Index pointing is reserved for toolbar interaction.
                    # Two simultaneous pinches make one straight, persistent line.
                    if not toolbar_hand_present:
                        active_pinches = [
                            h for h in hand_states
                            if h["pinching"] and not h["fist"]
                        ]
                        thickness = drawing.base_width
                        if len(active_pinches) == 2:
                            a, b = active_pinches[0]["pinch_point"], active_pinches[1]["pinch_point"]
                            drawing.draw_line(a, b, thickness=thickness)
                            drawing_active = True
                            draw_glow_point(frame, a, (80, 255, 120), pulse)
                            draw_glow_point(frame, b, (80, 255, 120), pulse)
                        elif len(active_pinches) == 1:
                            position = active_pinches[0]["pinch_point"]
                            drawing.draw(position, thickness=thickness)
                            drawing_active = True
                            cursor_color = (80, 80, 255) if drawing.eraser else (80, 255, 120)
                            radius = 13 + int(2 * pulse)
                            glow = tuple(int(c * 0.4) for c in cursor_color)
                            cv2.circle(frame, position, radius + 5, glow, 1, cv2.LINE_AA)
                            cv2.circle(frame, position, radius, cursor_color, 2, cv2.LINE_AA)
                            cv2.circle(frame, position, 3, (255, 255, 255), -1, cv2.LINE_AA)

                    if not drawing_active:
                        drawing.stop_drawing()
                    frame = drawing.render(frame)

                # ---------------- GEOMETRY MODE ----------------
                elif mode == GEOMETRY:
                    geometry_points = []
                    pinching_hands = []
                    finger_ids = tracked_finger_ids(geometry_level)
                    tracked_set = set(finger_ids)
                    shape_color = GEO_SHAPE_COLORS[
                        min(geometry_level, len(GEO_SHAPE_COLORS) - 1)
                    ]

                    for hand_slot, hand_data in enumerate(hand_states):
                        hand = hand_data["landmarks"]
                        draw_finger_skeleton(frame, hand)
                        if hand_data["fist"] or hand_data["index_pointing"]:
                            continue
                        if hand_data["pinching"]:
                            point = smoother.smooth(
                                ("pinch", hand_slot), hand_data["pinch_point"]
                            )
                            pinching_hands.append(point)
                            draw_glow_point(frame, point, shape_color, pulse)
                        else:
                            for finger_index, _ in GEOMETRY_FINGERS:
                                if finger_index not in tracked_set:
                                    continue
                                raw = (
                                    int(hand[finger_index].x * width),
                                    int(hand[finger_index].y * height),
                                )
                                point = smoother.smooth(
                                    ("finger", hand_slot, finger_index), raw
                                )
                                geometry_points.append(point)
                                draw_glow_point(
                                    frame, point,
                                    GEOMETRY_FINGER_COLORS[finger_index], pulse,
                                )

                    if len(pinching_hands) == 2:
                        # Two pinched hands create a line between pinch points.
                        draw_glow_line(frame, pinching_hands[0],
                                       pinching_hands[1], shape_color, 2)
                    else:
                        # Pinch points + tracked fingertips make a shaded shape.
                        polygon = sort_polygon_points(clean_polygon_points(
                            pinching_hands + geometry_points
                        ))
                        if (len(polygon) >= 3
                                and polygon_area(polygon) >= GEO_MIN_POLYGON_AREA):
                            fill_hatched_polygon(frame, polygon)
                            draw_glowing_polygon(frame, polygon, shape_color, pulse)
                        else:
                            for point in geometry_points:
                                draw_glow_point(frame, point, shape_color, pulse)

                # ---------------- MAGIC MODE ----------------
                else:
                    candidates = []
                    for hand_slot, hand_data in enumerate(hand_states):
                        hand = hand_data["landmarks"]
                        draw_finger_skeleton(frame, hand)
                        sign = detect_magic_sign(
                            hand_data["fingers"], hand_data["pinching"]
                        )
                        if sign is None:
                            continue
                        if sign == "PINCH":
                            raw_origin = hand_data["pinch_point"]
                        else:
                            raw_origin = palm_center(hand, width, height)
                        candidates.append((
                            sign,
                            smoother.smooth(("magic", hand_slot), raw_origin),
                        ))

                    # Both fists is the mode switch gesture, not a spell.
                    if (len(candidates) == 2
                            and candidates[0][0] == "FIST"
                            and candidates[1][0] == "FIST"):
                        candidates = []

                    # Two hands with two different signs start a combo spell.
                    pair_key = None
                    if (len(candidates) >= 2
                            and candidates[0][0] != candidates[1][0]):
                        key = combo_key(candidates[0][0], candidates[1][0])
                        if key in COMBO_SPELLS:
                            pair_key = key
                            magic_anchors = tuple(sorted(
                                (candidates[0][1], candidates[1][1]),
                                key=lambda point: point[0],
                            ))

                    magic_signs = ()
                    magic_combo_name = ""
                    if pair_key is not None or combo_caster.sign is not None:
                        # Combo charge: the single-sign caster waits.
                        spell = combo_caster.update(pair_key, now_fist)
                        caster.update(None, now_fist)
                        active_combo = combo_caster.sign
                        magic_charge = combo_caster.charge
                        if active_combo is not None:
                            magic_combo_name, magic_combo_color = combo_info(
                                active_combo
                            )
                            magic_signs = tuple(active_combo.split("+"))
                        if spell is not None and magic_anchors is not None:
                            first, second = magic_anchors
                            midpoint = (
                                (first[0] + second[0]) // 2,
                                (first[1] + second[1]) // 2,
                            )
                            magic_engine.cast(spell, midpoint, now_fist,
                                              anchors=magic_anchors)
                            magic_flash_color = magic_combo_color
                            magic_flash_duration = COMBO_FLASH_TIME
                            magic_flash_text = spell
                            magic_flash_until = now_fist + COMBO_FLASH_TIME
                            print("COMBO:", spell)
                        if (active_combo is not None
                                and magic_anchors is not None):
                            draw_combo_link(
                                frame, magic_anchors, magic_combo_color,
                                magic_charge,
                                combo_caster.latch == active_combo,
                                now_fist,
                            )
                    else:
                        # One sign: keep the sign that is already charging
                        # when two hands show the same sign.
                        chosen = None
                        if caster.sign is not None:
                            chosen = next(
                                (item for item in candidates
                                 if item[0] == caster.sign), None
                            )
                        if chosen is None and candidates:
                            chosen = candidates[0]
                        if chosen is not None:
                            magic_origin = chosen[1]
                        spell = caster.update(
                            chosen[0] if chosen else None, now_fist
                        )
                        magic_sign = caster.sign
                        magic_charge = caster.charge
                        if magic_sign is not None:
                            magic_signs = (magic_sign,)
                        if spell is not None and magic_origin is not None:
                            magic_engine.cast(spell, magic_origin, now_fist)
                            _, magic_flash_color = magic_sign_info(magic_sign)
                            magic_flash_duration = MAGIC_FLASH_TIME
                            magic_flash_text = spell
                            magic_flash_until = now_fist + MAGIC_FLASH_TIME
                            print("SPELL:", spell)
                        if magic_sign is not None and magic_origin is not None:
                            _, sign_color = magic_sign_info(magic_sign)
                            draw_cast_ring(
                                frame, magic_origin, sign_color, magic_charge,
                                caster.latch == magic_sign, now_fist,
                            )
                    # One second recharge time between two spells.
                    magic_cooldown = 0.0
                    if not magic_signs:
                        magic_cooldown = max(
                            caster.cooldown_left(now_fist),
                            combo_caster.cooldown_left(now_fist),
                        )
                    magic_engine.render(frame, now_fist)

                # ---------------- INTERFACE ----------------
                now = time.perf_counter()
                fps = 1.0 / max(now - previous_time, 0.001)
                previous_time = now
                mode_title = (
                    "GEOMETRY MODE" if mode == GEOMETRY
                    else "MAGIC MODE" if mode == MAGIC
                    else "FREE DRAW MODE"
                )
                title = f"HANDSPELL | {mode_title}"
                fps_text = f"FPS: {int(fps)}"
                if mode != FREE_DRAW:
                    # Top-right corner: the HUD panel owns the top-left.
                    title_w = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)[0][0]
                    put_label(frame, title, (width - 15 - title_w, 34), 0.65,
                              (0, 255, 255), 2)
                    fps_w = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)[0][0]
                    put_label(frame, fps_text, (width - 15 - fps_w, 60), 0.55,
                              (0, 235, 255), 2)
                else:
                    put_label(frame, title, (15, 134), 0.65, (0, 255, 255), 2)
                    put_label(frame, fps_text, (15, 160), 0.6, (0, 235, 255), 2)
                if mode == FREE_DRAW:
                    instruction_lines = (
                        "PINCH: DRAW/ERASE | FIST TWICE: CLEAR",
                        "FIST SWING LEFT: UNDO | RIGHT: REDO",
                        "BOTH FISTS: SWITCH | C: CLEAR | Q: QUIT",
                    )
                elif mode == GEOMETRY:
                    instruction_lines = (
                        "PINCH: LINE | OPEN: SHAPE",
                        "FIST TWICE: ADD NEXT FINGER",
                        "BOTH FISTS: SWITCH | C: CLEAR | Q: QUIT",
                    )
                else:
                    instruction_lines = (
                        "HOLD SIGN: CAST | 2 SIGNS: COMBO | Q: QUIT",
                        "FIST: FIREBALL | PALM: SHIELD | PEACE: LIGHTNING",
                        "HORNS: FROST | PINCH: ORB | BOTH FISTS: SWITCH",
                    )
                for line_index, line_text in enumerate(instruction_lines):
                    put_label(frame, line_text,
                              (15, height - 55 + line_index * 20), 0.45,
                              (228, 232, 238), 1)

                if (
                    mode == FREE_DRAW
                    and clear_fists_done == 1
                    and now_fist - last_clear_fist_time < CLEAR_FIST_WINDOW
                ):
                    put_label(frame, "MAKE ONE MORE FIST TO CLEAR", (15, 188),
                              0.6, (0, 140, 255), 2)

                if mode == FREE_DRAW:
                    draw_toolbar(frame)
                elif mode == GEOMETRY:
                    pending = (
                        geo_fists_done
                        if now_fist - last_geo_fist_time < CLEAR_FIST_WINDOW
                        else 0
                    )
                    flash = (
                        geo_flash_text
                        if geo_flash_text and now_fist < geo_flash_until
                        else ""
                    )
                    draw_geometry_hud(frame, geometry_level, pending, now_fist,
                                      flash, geo_flash_until)
                else:
                    flash = (
                        magic_flash_text
                        if magic_flash_text and now_fist < magic_flash_until
                        else ""
                    )
                    draw_magic_hud(frame, magic_signs, magic_charge, now_fist,
                                   flash, magic_flash_until,
                                   magic_flash_color, magic_combo_name,
                                   magic_combo_color, magic_flash_duration,
                                   magic_cooldown)
                for hand_data in hand_states:
                    if hand_data["index_pointing"]:
                        cv2.circle(frame, hand_data["index_tip"],
                                   9 + int(2 * pulse), (255, 255, 255), 2,
                                   cv2.LINE_AA)
                        cv2.circle(frame, hand_data["index_tip"], 3,
                                   (255, 255, 255), -1, cv2.LINE_AA)

                # Send the finished picture to video calls when available.
                if virtual_camera is not None:
                    try:
                        virtual_camera.send(frame)
                    except Exception as error:
                        print("VIRTUAL CAMERA stopped:", error)
                        try:
                            virtual_camera.close()
                        except Exception:
                            pass
                        virtual_camera = None

                cv2.imshow("HANDSPELL", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("c"):
                    drawing.clear()
                    clear_frames = 0
                    clear_was_active = False
                    clear_fists_done = 0

    finally:
        if virtual_camera is not None:
            virtual_camera.close()
        camera.release()
        cv2.destroyAllWindows()

    print("HANDSPELL stopped.")


if __name__ == "__main__":
    main()
