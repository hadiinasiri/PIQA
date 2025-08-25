import torch
import torch.nn as nn
import cv2
from utils.background_utils import extract_background_features, extract_background_mask
import timm
import numpy as np

class BackgroundBranch(nn.Module):
    """
    Background/Scene Branch:
    - جداسازی پس‌زمینه (mask)
    - استخراج فیچر هندکرافت (edge_density, texture_var)
    - بک‌بون CNN (ConvNeXt-Tiny)
    - خروجی: background features + background quality score
             + scene category
    """
    def __init__(self, backbone: str = "convnext_tiny", dropout: float = 0.3,
                 image_size: int = 224, scene_classes: int = 2):
        super().__init__()
        self.image_size = image_size

        # Backbone برای فیچر پس‌زمینه
        self.backbone = timm.create_model(
            backbone,
            pretrained=True,
            num_classes=0,
            global_pool="avg"
        )
        feat_dim = self.backbone.num_features

        # MLP برای ویژگی‌های هندکرافت (۲ فیچر)
        self.mlp_handcrafted = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )

        # Fusion برای کیفیت پس‌زمینه
        self.fc_quality = nn.Sequential(
            nn.Linear(feat_dim + 32, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

        # Scene classification (اختیاری: indoor/outdoor یا ...)
        self.fc_scene = nn.Sequential(
            nn.Linear(feat_dim + 32, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, scene_classes)
        )

    def preprocess(self, img_path: str):
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"تصویر پیدا نشد: {img_path}")

        # ماسک پس‌زمینه
        _, mask_bg = extract_background_features(img)

        # resize به اندازه ثابت
        bg_only = cv2.bitwise_and(img, img, mask=mask_bg)
        bg_resized = cv2.resize(bg_only, (self.image_size, self.image_size))
        bg_tensor = torch.tensor(bg_resized).permute(2,0,1).unsqueeze(0).float()/255.0

        # handcrafted features
        h_feat, _ = extract_background_features(img)

        return bg_tensor, h_feat

    def forward(self, img_path: str):
        bg_tensor, h_feat = self.preprocess(img_path)
        device = next(self.parameters()).device
        bg_tensor = bg_tensor.to(device)
        h_feat = torch.tensor(h_feat).unsqueeze(0).to(device)

        # backbone features
        f_bg = self.backbone(bg_tensor)  # [1, feat_dim]
        f_hand = self.mlp_handcrafted(h_feat)  # [1,32]

        f_all = torch.cat([f_bg, f_hand], dim=1)

        # امتیاز کیفیت پس‌زمینه
        score = self.fc_quality(f_all)

        # دسته‌بندی صحنه
        scene_logits = self.fc_scene(f_all)

        return {
            "features": f_all,
            "bg_score": score,
            "scene_logits": scene_logits
        }
