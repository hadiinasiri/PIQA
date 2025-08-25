import cv2
import torch
import numpy as np
from PIL import Image
from insightface.app import FaceAnalysis

class FaceCropper:
    """
    استفاده از RetinaFace (insightface) برای پیدا کردن و کراپ صورت
    - خروجی: Tensor آماده برای FaceBranch
    """
    def __init__(self, ctx_id=0, det_size=(640,640), image_size=224):
        self.app = FaceAnalysis(name="buffalo_l")  # مدل دقیق
        self.app.prepare(ctx_id=ctx_id, det_size=det_size)
        self.image_size = image_size

    def __call__(self, img_path):
        # خواندن تصویر
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"تصویر پیدا نشد: {img_path}")

        # گرفتن چهره‌ها
        faces = self.app.get(img)
        if len(faces) == 0:
            return None  # هیچ صورتی پیدا نشد

        # انتخاب بزرگترین صورت (برای پرتره مناسب‌تره)
        face = max(faces, key=lambda f: f.bbox[2]-f.bbox[0])
        x1, y1, x2, y2 = [int(v) for v in face.bbox]
        crop = img[y1:y2, x1:x2]

        # تبدیل به PIL و resize
        pil_face = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).resize(
            (self.image_size, self.image_size)
        )

        # تبدیل به Tensor
        arr = np.array(pil_face).astype(np.float32) / 255.0
        tensor = torch.tensor(arr).permute(2,0,1)  # [3,H,W]
        return tensor.unsqueeze(0)  # [1,3,H,W]
