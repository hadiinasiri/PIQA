# utils/face_cropper.py
import cv2
import mediapipe as mp
import numpy as np
from PIL import Image

class FaceCropper:
    """
    Face cropper با Mediapipe:
    - یک چهره‌ی اصلی را پیدا می‌کند (اولین/بزرگ‌ترین)
    - مربع با margin می‌سازد و به img_size تغییر اندازه می‌دهد
    - خروجی: PIL.Image (RGB, img_size x img_size)
    """
    def __init__(self, img_size: int = 224, min_conf: float = 0.5, margin: float = 0.20):
        self.img_size = img_size
        self.min_conf = min_conf
        self.margin = margin
        self._mp_fd = mp.solutions.face_detection
        # model_selection: 0 (short-range), 1 (full-range)
        self.detector = self._mp_fd.FaceDetection(model_selection=1, min_detection_confidence=min_conf)

    def _expand_square(self, x1, y1, x2, y2, w, h, margin):
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        side = max(x2 - x1, y2 - y1)
        side = side * (1.0 + margin)
        nx1 = int(max(0, cx - side / 2.0))
        ny1 = int(max(0, cy - side / 2.0))
        nx2 = int(min(w, cx + side / 2.0))
        ny2 = int(min(h, cy + side / 2.0))
        return nx1, ny1, nx2, ny2

    def __call__(self, img_path: str):
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"تصویر پیدا نشد: {img_path}")
        h, w = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = self.detector.process(rgb)

        if not res.detections:
            return None  # صورت پیدا نشد

        # بزرگ‌ترین باکس
        dets = []
        for d in res.detections:
            bbox = d.location_data.relative_bounding_box
            x1 = int(bbox.xmin * w)
            y1 = int(bbox.ymin * h)
            x2 = int((bbox.xmin + bbox.width) * w)
            y2 = int((bbox.ymin + bbox.height) * h)
            area = max(0, x2 - x1) * max(0, y2 - y1)
            dets.append((area, x1, y1, x2, y2))

        if not dets:
            return None

        _, x1, y1, x2, y2 = max(dets, key=lambda t: t[0])
        x1, y1, x2, y2 = self._expand_square(x1, y1, x2, y2, w, h, self.margin)

        face = rgb[max(0,y1):max(0,y2), max(0,x1):max(0,x2)]
        if face.size == 0:
            return None

        face = cv2.resize(face, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        # به PIL تبدیل می‌کنیم تا transformها در برنچ اعمال شوند
        pil_face = Image.fromarray(face)  # RGB
        return pil_face
