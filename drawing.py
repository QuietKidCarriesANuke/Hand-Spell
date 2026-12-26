import cv2
import numpy as np
import random
import time
import math

HISTORY_LIMIT = 25


class DrawingEngine:
    """Persistent transparent drawing layer for the HANDSPELL camera view."""

    def __init__(self, width=640, height=480):
        self.width = int(width)
        self.height = int(height)
        self.canvas = np.zeros((self.height, self.width, 4), np.uint8)
        self.previous_point = None
        self.color = (255, 220, 40)
        self.base_width = 5
        self.eraser = False
        self._eraser_lock_until = 0.0
        self.bounds = None
        self.bounds_need_refresh = False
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
        p = int(thickness) + 2
        box = (
            int(min(start[0], end[0])) - p,
            int(min(start[1], end[1])) - p,
            int(max(start[0], end[0])) + p,
            int(max(start[1], end[1])) + p,
        )
        if self.bounds is None:
            self.bounds = box
        else:
            a, b, c, d = self.bounds
            x, y, z, q = box
            self.bounds = (min(a, x), min(b, y), max(c, z), max(d, q))

    def _erase_line(self, start, end, thickness):
        p = int(thickness) + 2
        x1 = max(0, min(start[0], end[0]) - p)
        y1 = max(0, min(start[1], end[1]) - p)
        x2 = min(self.width, max(start[0], end[0]) + p + 1)
        y2 = min(self.height, max(start[1], end[1]) + p + 1)
        if x1 >= x2 or y1 >= y2:
            return
        mask = np.zeros((y2 - y1, x2 - x1), np.uint8)
        cv2.line(
            mask, (start[0] - x1, start[1] - y1),
            (end[0] - x1, end[1] - y1), 255, thickness, cv2.LINE_AA
        )
        self.canvas[y1:y2, x1:x2][mask > 0] = 0
        self.bounds_need_refresh = True

    def _paint(self, start, end, thickness):
        self._add_to_bounds(start, end, thickness)
        if self.eraser:
            self._erase_line(start, end, thickness)
        else:
            cv2.line(
                self.canvas, start, end, (*self.color, 255),
                thickness, cv2.LINE_AA
            )

    def _push_undo(self):
        self.undo_stack.append(self.canvas.copy())
        if len(self.undo_stack) > HISTORY_LIMIT:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def begin_stroke(self):
        if not self._stroke_open:
            self._push_undo()
            self._stroke_open = True

    def _fit_canvas(self, canvas):
        if canvas.shape[:2] != (self.height, self.width):
            canvas = cv2.resize(
                canvas, (self.width, self.height),
                interpolation=cv2.INTER_NEAREST
            )
        return canvas

    def undo(self):
        self.stop_drawing()
        if not self.undo_stack:
            return False
        self.redo_stack.append(self.canvas.copy())
        self.canvas = self._fit_canvas(self.undo_stack.pop())
        self.bounds_need_refresh = True
        return True

    def redo(self):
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
        pts = cv2.findNonZero(self.canvas[:, :, 3])
        if pts is None:
            self.bounds = None
            return
        x, y, w, h = cv2.boundingRect(pts)
        self.bounds = (x, y, x + w, y + h)

    def render(self, frame):
        if frame.shape[:2] != (self.height, self.width):
            self.height, self.width = frame.shape[:2]
            self.canvas = cv2.resize(
                self.canvas, (self.width, self.height),
                interpolation=cv2.INTER_NEAREST
            )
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
        overlay = self.canvas[y1:y2, x1:x2, :3].astype(np.float32)
        alpha = self.canvas[y1:y2, x1:x2, 3:4].astype(np.float32) / 255
        region = frame[y1:y2, x1:x2].astype(np.float32)
        frame[y1:y2, x1:x2] = np.clip(
            region * (1 - alpha) + overlay * alpha, 0, 255
        ).astype(np.uint8)
        return frame


class BlurLayer:
    """Persistent, expanding reality-warp mist emitted by the Peace-sign brush.

    The effect is accumulated in compact low-resolution buffers. It slowly
    disperses but never completely vanishes; clear() resets the whole field.
    """

    def __init__(self, width=640, height=480):
        self.width = int(width)
        self.height = int(height)
        self.scale = 4
        self._make_buffers()
        self.previous_point = None
        self.bounds = None
        self.bounds_need_refresh = False
        self.undo_stack = []
        self.redo_stack = []
        self._stroke_open = False
        self.particles = []
        self.rng = random.Random(48271)
        self.last_spawn = 0.0
        self._last_frame_time = time.perf_counter()
        self._grid = None

    def _make_buffers(self):
        sw = max(1, self.width // self.scale)
        sh = max(1, self.height // self.scale)
        self.density = np.zeros((sh, sw), np.float32)
        self.warp_x = np.zeros((sh, sw), np.float32)
        self.warp_y = np.zeros((sh, sw), np.float32)
        self.mask = np.zeros((sh, sw), np.uint8)
        self._grid = None

    def _push_undo(self):
        self.undo_stack.append(self.mask.copy())
        if len(self.undo_stack) > HISTORY_LIMIT:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def begin_stroke(self):
        if not self._stroke_open:
            self._push_undo()
            self._stroke_open = True

    def _add_particle(self, x, y, boost=1.0):
        self.particles.append([
            float(x), float(y),
            self.rng.uniform(-20, 20), self.rng.uniform(-16, 16),
            0.0, self.rng.uniform(1.8, 3.0),
            self.rng.uniform(20, 34), self.rng.uniform(0, math.tau),
            float(boost)
        ])
        if len(self.particles) > 150:
            self.particles = self.particles[-150:]

    def blur_at(self, point, radius):
        point = (int(point[0]), int(point[1]))
        radius = max(12, int(radius))
        self.begin_stroke()
        sx, sy = point[0] // self.scale, point[1] // self.scale
        sr = max(2, radius // self.scale)
        if self.previous_point is None:
            cv2.circle(self.mask, (sx, sy), sr, 255, -1, cv2.LINE_AA)
        else:
            prev = (
                self.previous_point[0] // self.scale,
                self.previous_point[1] // self.scale
            )
            cv2.line(self.mask, prev, (sx, sy), 255, sr * 2, cv2.LINE_AA)
        self.previous_point = point
        now = time.perf_counter()
        if now - self.last_spawn >= 0.022:
            self.last_spawn = now
            self._add_particle(*point, 1.0)
            for _ in range(2):
                self._add_particle(
                    point[0] + self.rng.uniform(-radius * .4, radius * .4),
                    point[1] + self.rng.uniform(-radius * .4, radius * .4),
                    .65
                )

    def stop_drawing(self):
        self.previous_point = None
        self._stroke_open = False

    def _fit(self, mask):
        sw = max(1, self.width // self.scale)
        sh = max(1, self.height // self.scale)
        if mask.shape[:2] != (sh, sw):
            mask = cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
        return mask

    def undo(self):
        self.stop_drawing()
        if not self.undo_stack:
            return False
        self.redo_stack.append(self.mask.copy())
        self.mask = self._fit(self.undo_stack.pop())
        return True

    def redo(self):
        self.stop_drawing()
        if not self.redo_stack:
            return False
        self.undo_stack.append(self.mask.copy())
        if len(self.undo_stack) > HISTORY_LIMIT:
            self.undo_stack.pop(0)
        self.mask = self._fit(self.redo_stack.pop())
        return True

    def clear(self):
        self.mask[:] = 0
        self.density[:] = 0
        self.warp_x[:] = 0
        self.warp_y[:] = 0
        self.particles.clear()
        self.previous_point = None
        self._stroke_open = False
        self.undo_stack.clear()
        self.redo_stack.clear()

    def render(self, frame, sigma=11.0):
        h, w = frame.shape[:2]
        if (h, w) != (self.height, self.width):
            self.width, self.height = w, h
            self._make_buffers()
            self.particles.clear()
        now = time.perf_counter()
        dt = max(1 / 120, min(.05, now - self._last_frame_time))
        self._last_frame_time = now

        # Gentle long-term decay leaves a visible residual until the user clears.
        self.density *= 0.9992
        self.warp_x *= 0.9988
        self.warp_y *= 0.9988

        sw = self.density.shape[1]
        sh = self.density.shape[0]
        alive = []
        for p in self.particles:
            x, y, vx, vy, age, life, size, phase, strength = p
            age += dt
            vx = vx * .985 + math.sin(now * 2.7 + phase) * 3.0 * dt
            vy = vy * .985 + math.cos(now * 2.1 + phase) * 2.5 * dt
            x += vx * dt
            y += vy * dt
            size += 7.0 * dt
            fade = max(.12, (1.0 - min(1.0, age / life)) ** 1.2)
            cx, cy = int(x / self.scale), int(y / self.scale)
            rr = max(2, int(size / self.scale))
            if -rr < cx < sw + rr and -rr < cy < sh + rr:
                cv2.circle(
                    self.density, (cx, cy), rr,
                    float(.20 * fade * strength), -1, cv2.LINE_AA
                )
                dx = cx - sw * .5
                dy = cy - sh * .5
                norm = max(1.0, math.hypot(dx, dy))
                ox = math.cos(phase + now * 1.7) * 1.5 * fade * strength - dy / norm
                oy = math.sin(phase + now * 1.5) * 1.5 * fade * strength + dx / norm
                cv2.circle(self.warp_x, (cx, cy), rr, float(ox), -1, cv2.LINE_AA)
                cv2.circle(self.warp_y, (cx, cy), rr, float(oy), -1, cv2.LINE_AA)
            if age < life * 1.8:
                alive.append([x, y, vx, vy, age, life, size, phase, strength])
        self.particles = alive[-150:]

        if not np.any(self.density > .001):
            return frame

        density = cv2.GaussianBlur(self.density, (0, 0), 1.8)
        dx_field = cv2.GaussianBlur(self.warp_x, (0, 0), 1.6)
        dy_field = cv2.GaussianBlur(self.warp_y, (0, 0), 1.6)
        density = cv2.resize(density, (w, h), interpolation=cv2.INTER_LINEAR)
        dx = cv2.resize(dx_field, (w, h), interpolation=cv2.INTER_LINEAR) * 4.5
        dy = cv2.resize(dy_field, (w, h), interpolation=cv2.INTER_LINEAR) * 4.5

        if self._grid is None or self._grid[0].shape != (h, w):
            self._grid = np.meshgrid(
                np.arange(w, dtype=np.float32),
                np.arange(h, dtype=np.float32)
            )
        grid_x, grid_y = self._grid
        warped = cv2.remap(
            frame, grid_x + dx, grid_y + dy, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT
        )
        amount = np.clip(density * 3.2, 0, .78)[..., None]
        base = frame.astype(np.float32)
        frame[:] = np.clip(
            base * (1 - amount) + warped.astype(np.float32) * amount,
            0, 255
        ).astype(np.uint8)

        # Pearly translucent mist with restrained chromatic edges.
        smoke = np.zeros_like(frame)
        alpha = np.zeros((h, w), np.uint8)
        for p in self.particles:
            x, y, vx, vy, age, life, size, phase, strength = p
            fade = max(0.0, 1.0 - age / max(life * 1.8, .001))
            if fade <= 0:
                continue
            r = max(2, int(size * .62))
            center = (int(x), int(y))
            color = (int(155 + 35 * fade), int(165 + 40 * fade),
                     int(180 + 55 * fade))
            cv2.circle(smoke, center, r, color, -1, cv2.LINE_AA)
            cv2.circle(alpha, center, r, int(68 * fade * strength),
                       -1, cv2.LINE_AA)
            if int(phase * 10) % 3 == 0:
                cv2.ellipse(
                    smoke, center, (r, max(2, r // 2)), phase * 57,
                    20, 210, (205, 125, 185), 1, cv2.LINE_AA
                )
        if self.particles:
            smoke = cv2.GaussianBlur(smoke, (0, 0), 4.0)
            alpha = cv2.GaussianBlur(alpha, (0, 0), 4.0)
            a = (alpha.astype(np.float32) / 255 * .62)[..., None]
            frame[:] = np.clip(
                frame.astype(np.float32) * (1 - a) +
                smoke.astype(np.float32) * a, 0, 255
            ).astype(np.uint8)
        return frame
