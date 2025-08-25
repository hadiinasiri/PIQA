import torch
import torch.nn as nn
import timm
from utils.face_cropper import FaceCropper

class FaceBranch(nn.Module):
    """
    Face branch:
    - ورودی: تصویر کامل (path یا tensor)
    - FaceCropper → صورت را جدا می‌کند
    - Backbone: ResNet50 (pretrained)
    - خروجی: face features + face-quality score
    """
    def __init__(self, backbone: str = "resnet50", dropout: float = 0.2, image_size: int = 224):
        super().__init__()
        # Face detector
        self.cropper = FaceCropper(image_size=image_size)

        # Backbone
        self.backbone = timm.create_model(
            backbone,
            pretrained=True,
            num_classes=0,
            global_pool="avg"
        )
        feat_dim = self.backbone.num_features

        # Prediction head
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 1)   # face-quality score
        )

    def forward(self, img_path: str):
        """
        img_path: مسیر تصویر ورودی
        return: dict{"features", "score"}
        """
        face_tensor = self.cropper(img_path)   # [1,3,H,W] یا None
        if face_tensor is None:
            return {"features": None, "score": None}

        face_tensor = face_tensor.to(next(self.parameters()).device)
        f = self.backbone(face_tensor)   # [1, feat_dim]
        score = self.fc(f)               # [1, 1]

        return {"features": f, "score": score}
