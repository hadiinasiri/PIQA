# branches/branch_face.py
import torch
import torch.nn as nn
import timm
from torchvision import transforms as T
from utils.face_cropper import FaceCropper

class FaceBranch(nn.Module):
    """
    Face branch (Mediapipe-based crop):
    - ورودی: مسیر تصویر کامل (str)
    - FaceCropper → PIL.Image (RGB, img_size x img_size)
    - Backbone: ResNet50 (pretrained)
    - خروجی: features + face-quality score
    """
    def __init__(self, backbone: str = "resnet50", dropout: float = 0.2, image_size: int = 224):
        super().__init__()
        self.image_size = image_size
        self.cropper = FaceCropper(img_size=image_size)

        self.tf = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])

        self.backbone = timm.create_model(
            backbone,
            pretrained=True,
            num_classes=0,
            global_pool="avg"
        )
        feat_dim = self.backbone.num_features

        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

    def forward(self, img_path: str):
        pil_face = self.cropper(img_path)
        if pil_face is None:
            return {"features": None, "score": None}

        x = self.tf(pil_face).unsqueeze(0).to(next(self.parameters()).device)  # [1,3,H,W]
        f = self.backbone(x)   # [1, feat_dim]
        score = self.fc(f)     # [1, 1]
        return {"features": f, "score": score}
