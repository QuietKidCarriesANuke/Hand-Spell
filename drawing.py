import cv2
import numpy as np


class DrawingEngine:
    """Persistent transparent drawing layer for the HANDSPELL camera view."""

    def __init__(self, width=960, height=720):
        self.width = int(width)
        self.height = int(height)
        self.canvas = np.zeros((self.height, self.width, 4), dtype=np.uint8)
        self.previous_point = None
        self.color = (255, 220, 40)
        self.base_width = 5
        self.eraser = False

    def set_color(self, color):
        if len(color) != 3:
            raise ValueError("Color must be a 3-value BGR tuple")
        self.color = tuple(max(0, min(255, int(v))) for v in color)

    def set_width(self, width):
        self.base_width = max(1, int(width))

    def _erase_line(self, start, end, thickness):
        # Use a contiguous mask instead of the non-contiguous canvas alpha slice.
        mask = np.zeros((self.height, self.width), dtype=np.uint8)
        cv2.line(mask, start, end, 255, thickness, cv2.LINE_AA)
        self.canvas[mask > 0] = 0

    def draw(self, point, thickness=None):
        point = (int(point[0]), int(point[1]))
        thickness = max(1, int(thickness or self.base_width))
        if self.previous_point is not None:
            if self.eraser:
                self._erase_line(self.previous_point, point, thickness)
            else:
                cv2.line(self.canvas, self.previous_point, point,
                         (*self.color, 255), thickness, cv2.LINE_AA)
        self.previous_point = point

    def draw_line(self, start, end, thickness=None):
        start = (int(start[0]), int(start[1]))
        end = (int(end[0]), int(end[1]))
        thickness = max(1, int(thickness or self.base_width))
        if self.eraser:
            self._erase_line(start, end, thickness)
        else:
            cv2.line(self.canvas, start, end, (*self.color, 255),
                     thickness, cv2.LINE_AA)
        self.previous_point = None

    def stop_drawing(self):
        self.previous_point = None

    def clear(self):
        self.canvas[:] = 0
        self.previous_point = None

    def render(self, frame):
        if frame.shape[:2] != (self.height, self.width):
            self.height, self.width = frame.shape[:2]
            self.canvas = cv2.resize(self.canvas, (self.width, self.height),
                                     interpolation=cv2.INTER_NEAREST)
        overlay = self.canvas[:, :, :3].astype(np.float32)
        alpha = self.canvas[:, :, 3:4].astype(np.float32) / 255.0
        result = frame.astype(np.float32) * (1.0 - alpha) + overlay * alpha
        return np.clip(result, 0, 255).astype(np.uint8)
