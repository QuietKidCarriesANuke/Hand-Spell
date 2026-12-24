import math
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from drawing import DrawingEngine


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
# A closed fist moved sideways undoes (left) or redoes (right).
SWING_DISTANCE = 90        # pixels sideways
SWING_TIME_WINDOW = 0.45   # ...within this many seconds
SWING_COOLDOWN = 0.5       # ignore all fist motion after a swing
SWING_STILL_SPAN = 0.30    # window for the still-fist hold check
SWING_STILL_RANGE = 22     # max sideways spread in that window = still fist
FIST_GAP_GRACE = 0.15      # keep fist state across short detection gaps
CAMERA_INDEX = 0

FREE_DRAW = 0
GEOMETRY = 1
mode = FREE_DRAW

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


def fingertip_positions(hand, width, height):
    # Thumb tip and index tip are the two geometry vertices for an open hand.
    return [
        (int(hand[4].x * width), int(hand[4].y * height)),
        (int(hand[8].x * width), int(hand[8].y * height)),
    ]


def index_tip_position(hand, width, height):
    return int(hand[8].x * width), int(hand[8].y * height)


def is_index_pointing(hand):
    """Index extended; middle, ring and pinky folded. Thumb may rest naturally."""
    wrist = hand[0]

    def wrist_distance(index):
        return normalized_distance(hand[index], wrist)

    index_extended = wrist_distance(8) > wrist_distance(6) * 1.12
    other_fingers_folded = all(
        wrist_distance(tip) < wrist_distance(pip) * 1.10
        for tip, pip in ((12, 10), (16, 14), (20, 18))
    )
    return index_extended and other_fingers_folded


def is_fist(hand):
    # Retains the existing upright-hand fist gesture.
    tips = (8, 12, 16, 20)
    pips = (6, 10, 14, 18)
    folded = sum(hand[tip].y > hand[pip].y for tip, pip in zip(tips, pips))
    return folded == 4


def is_two_finger_slider_pose(hand):
    """Index and middle extended together; ring and pinky folded."""
    wrist = hand[0]

    def wrist_distance(index):
        return normalized_distance(hand[index], wrist)

    index_extended = wrist_distance(8) > wrist_distance(6) * 1.08
    middle_extended = wrist_distance(12) > wrist_distance(10) * 1.06
    ring_folded = wrist_distance(16) < wrist_distance(14) * 1.12
    pinky_folded = wrist_distance(20) < wrist_distance(18) * 1.12
    fingertips_together = normalized_distance(hand[8], hand[12]) < 0.095
    return (index_extended and middle_extended and ring_folded
            and pinky_folded and fingertips_together)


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
def draw_vertex(frame, point, color=(0, 255, 255)):
    cv2.circle(frame, point, 7, color, -1, cv2.LINE_AA)
    cv2.circle(frame, point, 12, color, 1, cv2.LINE_AA)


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


def draw_polygon(frame, points, color=(255, 220, 40), closed=False):
    if len(points) < 2:
        return
    for index in range(len(points) - 1):
        cv2.line(frame, points[index], points[index + 1], color, 2, cv2.LINE_AA)
    if closed and len(points) > 2:
        cv2.line(frame, points[-1], points[0], color, 2, cv2.LINE_AA)
    for point in points:
        draw_vertex(frame, point)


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
        draw_toolbar_icon(frame, key, x1, y1, border)
        cv2.putText(frame, label, (x1 + 31, y1 + 34), cv2.FONT_HERSHEY_SIMPLEX,
                    0.36, (245, 245, 245), 1, cv2.LINE_AA)

    x1, y1, x2, y2 = SLIDER_BOX
    cv2.rectangle(frame, (x1, y1), (x2, y2), (35, 35, 48), -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (110, 130, 150), 1)
    track_y = y1 + 39
    left, right = x1 + 16, x2 - 16
    cv2.line(frame, (left, track_y), (right, track_y), (150, 150, 150), 4, cv2.LINE_AA)
    ratio = (drawing.base_width - MIN_BRUSH_SIZE) / (MAX_BRUSH_SIZE - MIN_BRUSH_SIZE)
    knob_x = int(left + ratio * (right - left))
    cv2.circle(frame, (knob_x, track_y), 9, (0, 255, 220), -1, cv2.LINE_AA)
    cv2.putText(frame, f"BRUSH SIZE: {drawing.base_width}px  |  INDEX + MIDDLE TOUCH, SLIDE",
                (x1 + 12, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.43, (245, 245, 245), 1, cv2.LINE_AA)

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
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
        min_tracking_confidence=0.40,
    )

    camera = open_camera()
    cv2.namedWindow("HANDSPELL", cv2.WINDOW_NORMAL)
    # The window is larger than the 640x480 frame, so the footage is easier to see.
    cv2.resizeWindow("HANDSPELL", 1100, 825)
    print("HANDSPELL READY")
    print("FREE DRAW: Pinch and move to draw or erase.")
    print("INDEX POINT: Select ERASE/COLOR. INDEX + MIDDLE touching: slide across top bar.")
    print("FREE DRAW: Make a fist twice to clear the canvas.")
    print("FREE DRAW: Swing a fist left to undo, right to redo.")
    print("GEOMETRY: Two pinches = line; one pinch + one open hand = triangle;")
    print("          both open hands = quadrilateral.")
    print("BOTH FISTS: Switch modes | C: Clear | Q: Quit")

    fist_frames = 0
    fist_was_active = False
    clear_frames = 0
    clear_was_active = False
    clear_fists_done = 0
    last_clear_fist_time = 0.0
    fist_tracker = FistTracker()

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

                hand_states = []
                for hand in hands:
                    hand_states.append({
                        "landmarks": hand,
                        "pinching": is_pinching(hand, width, height),
                        "fist": is_fist(hand),
                        "index_pointing": is_index_pointing(hand),
                        "pinch_point": pinch_position(hand, width, height),
                        "tips": fingertip_positions(hand, width, height),
                        "index_tip": index_tip_position(hand, width, height),
                        "slider_pose": is_two_finger_slider_pose(hand),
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
                    mode = GEOMETRY if mode == FREE_DRAW else FREE_DRAW
                    drawing.stop_drawing()
                    clear_frames = 0
                    clear_was_active = False
                    clear_fists_done = 0
                    fist_tracker.reset()
                    print("MODE:", "GEOMETRY" if mode == GEOMETRY else "FREE DRAW")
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
                fist_x = None
                if mode == FREE_DRAW and single_fist:
                    fist_hand = next(h for h in hand_states if h["fist"])
                    # Middle finger base is a stable point on a closed fist.
                    fist_x = int(fist_hand["landmarks"][9].x * width)

                fist_event = fist_tracker.update(fist_x, now_fist)
                # Left swing = undo, right swing = redo. The tracker ignores all
                # other fist motion for SWING_COOLDOWN seconds after a swing.
                if fist_event == "undo":
                    print("UNDO" if drawing.undo() else "UNDO: NOTHING TO UNDO")
                elif fist_event == "redo":
                    print("REDO" if drawing.redo() else "REDO: NOTHING TO REDO")
                if fist_event in ("undo", "redo"):
                    # A swinging fist is not a clear fist: drop any pending count.
                    clear_fists_done = 0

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
                            cv2.circle(frame, a, 10, (0, 255, 0), 2, cv2.LINE_AA)
                            cv2.circle(frame, b, 10, (0, 255, 0), 2, cv2.LINE_AA)
                        elif len(active_pinches) == 1:
                            position = active_pinches[0]["pinch_point"]
                            drawing.draw(position, thickness=thickness)
                            drawing_active = True
                            cursor_color = (0, 80, 255) if drawing.eraser else (0, 255, 0)
                            cv2.circle(frame, position, 12, cursor_color, 2, cv2.LINE_AA)

                    if not drawing_active:
                        drawing.stop_drawing()
                    frame = drawing.render(frame)

                # ---------------- GEOMETRY MODE ----------------
                else:
                    geometry_points = []
                    pinching_hands = []

                    for hand_data in hand_states:
                        hand = hand_data["landmarks"]
                        draw_hand_skeleton(frame, hand, color=(120, 100, 40), thickness=1)
                        if hand_data["fist"] or hand_data["index_pointing"]:
                            continue
                        if hand_data["pinching"]:
                            pinching_hands.append(hand_data["pinch_point"])
                        else:
                            geometry_points.extend(hand_data["tips"])

                    if len(pinching_hands) == 2:
                        # Two pinched hands create a line between pinch points.
                        draw_polygon(frame, pinching_hands, closed=False)
                    elif len(pinching_hands) == 1 and len(geometry_points) == 2:
                        # One pinched hand + one unpinched hand create a triangle.
                        triangle = sort_polygon_points(geometry_points + [pinching_hands[0]])
                        fill_hatched_polygon(frame, triangle)
                        draw_polygon(frame, triangle, closed=True)
                    elif len(pinching_hands) == 0 and len(geometry_points) == 4:
                        # Both hands unpinched: four thumb/index vertices.
                        quadrilateral = sort_polygon_points(geometry_points)
                        fill_hatched_polygon(frame, quadrilateral)
                        draw_polygon(frame, quadrilateral, closed=True)
                    else:
                        for point in geometry_points:
                            draw_vertex(frame, point)

                # ---------------- INTERFACE ----------------
                now = time.perf_counter()
                fps = 1.0 / max(now - previous_time, 0.001)
                previous_time = now
                mode_name = "GEOMETRY MODE" if mode == GEOMETRY else "FREE DRAW MODE"
                cv2.putText(frame, f"HANDSPELL | {mode_name}", (15, 134),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
                cv2.putText(frame, f"FPS: {int(fps)}", (15, 160),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                instruction = (
                    "PINCH: DRAW/ERASE | FIST TWICE: CLEAR"
                    if mode == FREE_DRAW else "PINCH: LINE | OPEN: SHAPE"
                )
                cv2.putText(frame, instruction, (15, height - 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
                second_line = (
                    "FIST SWING LEFT: UNDO | RIGHT: REDO"
                    if mode == FREE_DRAW else "BOTH FISTS: SWITCH | C: CLEAR | Q: QUIT"
                )
                cv2.putText(frame, second_line, (15, height - 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
                if mode == FREE_DRAW:
                    cv2.putText(frame, "BOTH FISTS: SWITCH | C: CLEAR | Q: QUIT",
                                (15, height - 15), cv2.FONT_HERSHEY_SIMPLEX,
                                0.45, (220, 220, 220), 1)

                if (
                    mode == FREE_DRAW
                    and clear_fists_done == 1
                    and now_fist - last_clear_fist_time < CLEAR_FIST_WINDOW
                ):
                    cv2.putText(frame, "MAKE ONE MORE FIST TO CLEAR", (15, 188),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2)

                if mode == FREE_DRAW:
                    draw_toolbar(frame)
                for hand_data in hand_states:
                    if hand_data["index_pointing"]:
                        cv2.circle(frame, hand_data["index_tip"], 9,
                                   (255, 255, 255), 2, cv2.LINE_AA)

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
        camera.release()
        cv2.destroyAllWindows()

    print("HANDSPELL stopped.")


if __name__ == "__main__":
    main()
