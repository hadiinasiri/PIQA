import torch
import torch.nn as nn
import cv2
import numpy as np
from utils.illumination_utils import extract_brightness_features

class IlluminationBranch(nn.Module):
    def __init__(self, dropout: float = 0.3, image_size: int = 224):
        super().__init__()
        self.image_size = image_size

        # CNN برای نقشه روشنایی
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )

        # MLP برای ویژگی‌های کلاسیک (۴ فیچر)
        self.mlp_handcrafted = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )

        # Fusion head
        self.fc = nn.Sequential(
            nn.Linear(128 + 32, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def preprocess(self, img_path: str):
        # خواندن تصویر
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"تصویر پیدا نشد: {img_path}")

        # نقشه روشنایی (V channel)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        v = hsv[:,:,2]
        v_resized = cv2.resize(v, (self.image_size, self.image_size)).astype(np.float32) / 255.0
        v_tensor = torch.tensor(v_resized).unsqueeze(0).unsqueeze(0)  # [1,1,H,W]

        # ویژگی‌های کلاسیک
        h_feat = extract_brightness_features(img)

        return v_tensor, h_feat

    def forward(self, img_path: str):
        v_tensor, h_feat = self.preprocess(img_path)
        device = next(self.parameters()).device
        v_tensor = v_tensor.to(device)
        h_feat = torch.tensor(h_feat).unsqueeze(0).to(device)

        # CNN features
        f_cnn = self.cnn(v_tensor).flatten(1)   # [1,128]
        # Handcrafted features
        f_hand = self.mlp_handcrafted(h_feat)   # [1,32]

        # Fusion
        feat = torch.cat([f_cnn, f_hand], dim=1)  # [1,160]
        score = self.fc(feat)                     # [1,1]

        return {"features": feat, "score": score}
