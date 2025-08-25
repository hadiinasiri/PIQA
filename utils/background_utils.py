import cv2
import numpy as np
import mediapipe as mp

mp_selfie_segmentation = mp.solutions.selfie_segmentation

def extract_background_mask(img_bgr):
    """
    ورودی: تصویر BGR (np.array)
    خروجی: ماسک پس‌زمینه (0=face/foreground, 1=background)
    """
    with mp_selfie_segmentation.SelfieSegmentation(model_selection=1) as seg:
        results = seg.process(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        mask = results.segmentation_mask
        mask_bg = (mask < 0.5).astype(np.uint8)  # background=1, face=0
        return mask_bg

def extract_background_features(img_bgr):
    """
    ویژگی‌های هندکرافت از پس‌زمینه:
    - edge_density: تراکم لبه‌ها
    - texture_var: واریانس گرادیان
    """
    mask_bg = extract_background_mask(img_bgr)

    # فقط پس‌زمینه
    bg = cv2.bitwise_and(img_bgr, img_bgr, mask=mask_bg)

    gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)

    # لبه‌ها (Canny)
    edges = cv2.Canny(gray, 100, 200)
    edge_density = edges.mean() / 255.0

    # گرادیان‌ها
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx**2 + gy**2)
    texture_var = grad_mag.var() / (255.0**2)

    return np.array([edge_density, texture_var], dtype=np.float32), mask_bg
