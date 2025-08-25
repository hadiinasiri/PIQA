import torch
import torch.nn as nn
import timm
from utils.image_utils import load_and_preprocess

class GlobalBranch(nn.Module):
    """
    Global branch:
    - ورودی: تصویر کامل پرتره
    - Backbone: Swin Transformer + LIQE (efficientnet-b3)
    - خروجی: ترکیب فیچرها + pre-quality score
    """
    def __init__(self, dropout: float = 0.2, image_size: int = 224):
        super().__init__()
        self.image_size = image_size

        # Swin Transformer
        self.swin = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=True,
            num_classes=0,
            global_pool="avg"
        )
        swin_dim = self.swin.num_features

        # LIQE backbone (efficientnet-b3)
        self.liqe = timm.create_model(
            "efficientnet_b3",
            pretrained=True,
            num_classes=0,
            global_pool="avg"
        )
        liqe_dim = self.liqe.num_features

        # Fusion head
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(swin_dim + liqe_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 1)
        )

    def forward(self, img_path: str):
        x = load_and_preprocess(img_path, self.image_size)
        x = x.to(next(self.parameters()).device)

        f_swin = self.swin(x)
        f_liqe = self.liqe(x)
        f_all = torch.cat([f_swin, f_liqe], dim=1)
        score = self.fc(f_all)

        return {"features": f_all, "score": score}
