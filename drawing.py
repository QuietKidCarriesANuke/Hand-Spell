import cv2
import numpy as np
import random
import time

# How many undo steps to keep. Each step holds one canvas copy (about 1.2 MB).
HISTORY_LIMIT = 25


class DrawingEngine:
    """Persistent transparent drawing layer for the HANDSPELL camera view."""

    def __init__(self, width=640, height=480):
        self.width = int(width)
        self.height = int(height)
        self.canvas = np.zeros((self.height, self.width, 4), dtype=np.uint8)
        self.previous_point = None
        self.color = (255, 220, 40)
        self.base_width = 5
        self.eraser = False
        self._eraser_lock_until = 0.0
        # Box (x1, y1, x2, y2) around the paint. None means the canvas is empty.
        # After an erase the box can be too large until render() reshapes it.
        self.bounds = None
        self.bounds_need_refresh = False
        # Each undo step is the canvas before one stroke or one clear.
        self.undo_stack = []
        self.redo_stack = []
        self._stroke_open = False

    def set_color(self, color):
        if len(color) != 3:
            raise ValueError("Color must be a 3-value BGR tuple")
        self.color = tuple(max(0, min(255, int(v))) for v in color)

    def set_width(self, width):
        self.base_width = max(1, int(width))

    def _add_to_bounds(self, start, end, thickness):
        # Padding covers the line radius and antialiased edges.
        pad = int(thickness) + 2
        x1 = int(min(start[0], end[0])) - pad
        y1 = int(min(start[1], end[1])) - pad
        x2 = int(max(start[0], end[0])) + pad
        y2 = int(max(start[1], end[1])) + pad
        if self.bounds is None:
            self.bounds = (x1, y1, x2, y2)
        else:
            bx1, by1, bx2, by2 = self.bounds
            self.bounds = (min(bx1, x1), min(by1, y1), max(bx2, x2), max(by2, y2))

    def _erase_line(self, start, end, thickness):
        # Erase only the area around the segment instead of the full canvas.
        pad = int(thickness) + 2
        x1 = max(0, min(start[0], end[0]) - pad)
        y1 = max(0, min(start[1], end[1]) - pad)
        x2 = min(self.width, max(start[0], end[0]) + pad + 1)
        y2 = min(self.height, max(start[1], end[1]) + pad + 1)
        if x1 >= x2 or y1 >= y2:
            return
        mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        cv2.line(mask, (start[0] - x1, start[1] - y1),
                 (end[0] - x1, end[1] - y1), 255, thickness, cv2.LINE_AA)
        region = self.canvas[y1:y2, x1:x2]
        region[mask > 0] = 0
        self.bounds_need_refresh = True

    def _paint(self, start, end, thickness):
        self._add_to_bounds(start, end, thickness)
        if self.eraser:
            self._erase_line(start, end, thickness)
        else:
            cv2.line(self.canvas, start, end, (*self.color, 255),
                     thickness, cv2.LINE_AA)

    def _push_undo(self):
        self.undo_stack.append(self.canvas.copy())
        if len(self.undo_stack) > HISTORY_LIMIT:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def begin_stroke(self):
        """Save one undo step at the start of a new stroke."""
        if self._stroke_open:
            return
        self._push_undo()
        self._stroke_open = True

    def _fit_canvas(self, canvas):
        if canvas.shape[:2] != (self.height, self.width):
            canvas = cv2.resize(canvas, (self.width, self.height),
                                interpolation=cv2.INTER_NEAREST)
        return canvas

    def undo(self):
        """Remove the last stroke or clear. Return True if something changed."""
        self.stop_drawing()
        if not self.undo_stack:
            return False
        self.redo_stack.append(self.canvas.copy())
        self.canvas = self._fit_canvas(self.undo_stack.pop())
        self.bounds_need_refresh = True
        return True

    def redo(self):
        """Put back the last undone stroke or clear. Return True if something changed."""
        self.stop_drawing()
        if not self.redo_stack:
            return False
        self.undo_stack.append(self.canvas.copy())
        if len(self.undo_stack) > HISTORY_LIMIT:
            self.undo_stack.pop(0)
        self.canvas = self._fit_canvas(self.redo_stack.pop())
        self.bounds_need_refresh = True
        return True

    def draw(self, point, thickness=None):
        point = (int(point[0]), int(point[1]))
        thickness = max(1, int(thickness or self.base_width))
        if self.previous_point is not None:
            self.begin_stroke()
            self._paint(self.previous_point, point, thickness)
        self.previous_point = point

    def draw_line(self, start, end, thickness=None):
        start = (int(start[0]), int(start[1]))
        end = (int(end[0]), int(end[1]))
        thickness = max(1, int(thickness or self.base_width))
        self.begin_stroke()
        self._paint(start, end, thickness)
        self.previous_point = None

    def stop_drawing(self):
        self.previous_point = None
        self._stroke_open = False

    def clear(self):
        # Only store an undo step when there is paint to bring back.
        if self.bounds_need_refresh:
            self._refresh_bounds()
        if self.bounds is not None:
            self._push_undo()
        self.canvas[:] = 0
        self.previous_point = None
        self._stroke_open = False
        self.bounds = None
        self.bounds_need_refresh = False

    def _refresh_bounds(self):
        self.bounds_need_refresh = False
        points = cv2.findNonZero(self.canvas[:, :, 3])
        if points is None:
            self.bounds = None
            return
        x, y, w, h = cv2.boundingRect(points)
        self.bounds = (x, y, x + w, y + h)

    def render(self, frame):
        if frame.shape[:2] != (self.height, self.width):
            self.height, self.width = frame.shape[:2]
            self.canvas = cv2.resize(self.canvas, (self.width, self.height),
                                     interpolation=cv2.INTER_NEAREST)
            self.bounds_need_refresh = True
        if self.bounds_need_refresh:
            self._refresh_bounds()
        if self.bounds is None:
            return frame

        # Blend only the box that contains paint.
        x1 = max(0, self.bounds[0])
        y1 = max(0, self.bounds[1])
        x2 = min(self.width, self.bounds[2])
        y2 = min(self.height, self.bounds[3])
        if x1 >= x2 or y1 >= y2:
            return frame

        overlay = self.canvas[y1:y2, x1:x2, :3].astype(np.float32)
        alpha = self.canvas[y1:y2, x1:x2, 3:4].astype(np.float32) / 255.0
        region = frame[y1:y2, x1:x2].astype(np.float32)
        result = region * (1.0 - alpha) + overlay * alpha
        frame[y1:y2, x1:x2] = np.clip(result, 0, 255).astype(np.uint8)
        return frame


class BlurLayer:
    """Persistent blur mask for ERASER mode.

    The peace sign paints on this mask. Every frame the masked area of the
    camera picture is blurred, so the blur stays until it is cleared.
    """

    def __init__(self, width=640, height=480):
        self.width = int(width)
        self.height = int(height)
        self.mask = np.zeros((self.height, self.width), dtype=np.uint8)
        self.previous_point = None
        # Box (x1, y1, x2, y2) around the mask. None means no blur.
        self.bounds = None
        self.bounds_need_refresh = False
        self.undo_stack = []
        self.redo_stack = []
        self._stroke_open = False
        # Lightweight animated smoke puffs for the ERASER-mode brush.
        self.mist_particles = []
        self._mist_rng = random.Random(48271)
        self._last_mist_spawn = 0.0

    def _add_to_bounds(self, start, end, radius):
        pad = int(radius) + 2
        x1 = int(min(start[0], end[0])) - pad
        y1 = int(min(start[1], end[1])) - pad
        x2 = int(max(start[0], end[0])) + pad
        y2 = int(max(start[1], end[1])) + pad
        if self.bounds is None:
            self.bounds = (x1, y1, x2, y2)
        else:
            bx1, by1, bx2, by2 = self.bounds
            self.bounds = (min(bx1, x1), min(by1, y1), max(bx2, x2), max(by2, y2))

    def _push_undo(self):
        self.undo_stack.append(self.mask.copy())
        if len(self.undo_stack) > HISTORY_LIMIT:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def begin_stroke(self):
        if self._stroke_open:
            return
        self._push_undo()
        self._stroke_open = True

    def blur_at(self, point, radius):
        """Add a round blur spot. Spots made in one stroke are joined."""
        point = (int(point[0]), int(point[1]))
        radius = max(1, int(radius))
        self.begin_stroke()
        if self.previous_point is None:
            self._add_to_bounds(point, point, radius)
            cv2.circle(self.mask, point, radius, 255, -1, cv2.LINE_AA)
        else:
            self._add_to_bounds(self.previous_point, point, radius)
            cv2.line(self.mask, self.previous_point, point, 255,
                     radius * 2, cv2.LINE_AA)
        self.previous_point = point
        now = time.perf_counter()
        if now - self._last_mist_spawn >= 0.035:
            self._last_mist_spawn = now
            # Three overlapping puffs create a soft, billowing smoke trail.
            for _ in range(3):
                self.mist_particles.append([
                    float(point[0] + self._mist_rng.uniform(-8, 8)),
                    float(point[1] + self._mist_rng.uniform(-7, 7)),
                    self._mist_rng.uniform(-13.0, 13.0),
                    self._mist_rng.uniform(-28.0, -9.0),
                    self._mist_rng.uniform(22.0, 40.0),
                    self._mist_rng.uniform(0.0, 0.22),
                    self._mist_rng.uniform(0.85, 1.45),
                    self._mist_rng.uniform(0.38, 0.58),
                ])

    def stop_drawing(self):
        self.previous_point = None
        self._stroke_open = False

    def _fit(self, mask):
        if mask.shape[:2] != (self.height, self.width):
            mask = cv2.resize(mask, (self.width, self.height),
                              interpolation=cv2.INTER_NEAREST)
        return mask

    def undo(self):
        self.stop_drawing()
        if not self.undo_stack:
            return False
        self.redo_stack.append(self.mask.copy())
        self.mask = self._fit(self.undo_stack.pop())
        self.bounds_need_refresh = True
        return True

    def redo(self):
        self.stop_drawing()
        if not self.redo_stack:
            return False
        self.undo_stack.append(self.mask.copy())
        if len(self.undo_stack) > HISTORY_LIMIT:
            self.undo_stack.pop(0)
        self.mask = self._fit(self.redo_stack.pop())
        self.bounds_need_refresh = True
        return True

    def clear(self):
        if self.bounds_need_refresh:
            self._refresh_bounds()
        if self.bounds is not None:
            self._push_undo()
        self.mask[:] = 0
        self.previous_point = None
        self._stroke_open = False
        self.bounds = None
        self.bounds_need_refresh = False
        self.mist_particles.clear()

    def _refresh_bounds(self):
        self.bounds_need_refresh = False
        points = cv2.findNonZero(self.mask)
        if points is None:
            self.bounds = None
            return
        x, y, w, h = cv2.boundingRect(points)
        self.bounds = (x, y, x + w, y + h)

    def render(self, frame, sigma=11.0):
        """Blur the picture only inside the painted mask."""
        if frame.shape[:2] != (self.height, self.width):
            self.height, self.width = frame.shape[:2]
            self.mask = cv2.resize(self.mask, (self.width, self.height),
                                   interpolation=cv2.INTER_NEAREST)
            self.bounds_need_refresh = True
        if self.bounds_need_refresh:
            self._refresh_bounds()
        if self.bounds is None:
            return frame
        x1 = max(0, self.bounds[0])
        y1 = max(0, self.bounds[1])
        x2 = min(self.width, self.bounds[2])
        y2 = min(self.height, self.bounds[3])
        if x1 >= x2 or y1 >= y2:
            return frame

        # Blur a padded box so the edge of the box adds no dark seam.
        # The box is blurred at 1/4 size, which is fast and looks the same.
        pad = int(sigma * 3)
        px1, py1 = max(0, x1 - pad), max(0, y1 - pad)
        px2, py2 = min(self.width, x2 + pad), min(self.height, y2 + pad)
        region = frame[py1:py2, px1:px2]
        h, w = region.shape[:2]
        small = cv2.resize(region, (max(1, w // 4), max(1, h // 4)),
                           interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), sigma / 4.0)
        blurred = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        alpha = (self.mask[y1:y2, x1:x2].astype(np.float32) / 255.0)[..., None]
        smooth = blurred[y1 - py1:y2 - py1, x1 - px1:x2 - px1].astype(np.float32)
        area = frame[y1:y2, x1:x2].astype(np.float32)
        frame[y1:y2, x1:x2] = np.clip(
            area * (1.0 - alpha) + smooth * alpha, 0, 255
        ).astype(np.uint8)

        # Render soft grey-white mist over the painted blur trail. Work at
        # quarter resolution to keep this effect inexpensive on integrated GPUs.
        if self.mist_particles:
            now = time.perf_counter()
            scale = 4
            sw, sh = max(1, self.width // scale), max(1, self.height // scale)
            smoke = np.zeros((sh, sw, 3), dtype=np.uint8)
            smoke_alpha = np.zeros((sh, sw), dtype=np.uint8)
            alive = []
            for particle in self.mist_particles:
                px, py, vx, vy, radius, age, life, strength = particle
                dt = 1.0 / 30.0
                age += dt
                if age >= life:
                    continue
                vx = vx * 0.985 + self._mist_rng.uniform(-1.5, 1.5)
                vy = vy * 0.985 - 0.35
                px += vx * dt
                py += vy * dt
                radius += 8.5 * dt
                fade = max(0.0, 1.0 - age / life)
                a = int(255 * strength * fade * 0.72)
                cx, cy = int(px / scale), int(py / scale)
                rr = max(2, int(radius / scale))
                if -rr < cx < sw + rr and -rr < cy < sh + rr:
                    tint = (int(174 + 34 * fade), int(183 + 34 * fade),
                            int(190 + 34 * fade))
                    cv2.circle(smoke, (cx, cy), rr, tint, -1, cv2.LINE_AA)
                    cv2.circle(smoke_alpha, (cx, cy), rr, a, -1, cv2.LINE_AA)
                alive.append([px, py, vx, vy, radius, age, life, strength])
            self.mist_particles = alive[-150:]
            if alive:
                smoke = cv2.GaussianBlur(smoke, (0, 0), 3.0)
                smoke_alpha = cv2.GaussianBlur(smoke_alpha, (0, 0), 2.6)
                smoke = cv2.resize(smoke, (self.width, self.height),
                                   interpolation=cv2.INTER_LINEAR)
                smoke_alpha = cv2.resize(smoke_alpha, (self.width, self.height),
                                          interpolation=cv2.INTER_LINEAR)
                blend = (smoke_alpha.astype(np.float32) / 255.0 * 0.78)[..., None]
                frame[:] = np.clip(
                    frame.astype(np.float32) * (1.0 - blend)
                    + smoke.astype(np.float32) * blend, 0, 255
                ).astype(np.uint8)
        return frame
