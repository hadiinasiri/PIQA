import cv2
import numpy as np

def extract_brightness_features(img):
    """
    img: تصویر BGR (np.array)
    خروجی: [mean, std, under_ratio, over_ratio]
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = hsv[:,:,2].astype(np.float32) / 255.0  # نرمال‌سازی به 0-1

    mean = v.mean()
    std = v.std()
    under_ratio = (v < 0.1).mean()
    over_ratio  = (v > 0.9).mean()

    return np.array([mean, std, under_ratio, over_ratio], dtype=np.float32)
