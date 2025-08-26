import torch
import torch.nn as nn
from typing import Dict, Optional, List

# Branches
from branches.branch_global import GlobalBranch
from branches.branch_face import FaceBranch
from branches.branch_light import IlluminationBranch
from branches.branch_background import BackgroundBranch


class WeightedFusion(nn.Module):
    """
    Learnable, masked, weight fusion over per-branch scores.
    - Keeps a learnable weight per branch and uses softmax to normalize.
    - Supports an optional mask to disable branches on a per-sample basis
      (e.g., when face is not detected) by setting their logit to -inf.
    """
    def __init__(self, n_branch: int, init_bias: Optional[List[float]] = None):
        super().__init__()
        if init_bias is None:
            # default: equal preference
            init_bias = [0.0] * n_branch
        assert len(init_bias) == n_branch
        self.logits = nn.Parameter(torch.tensor(init_bias, dtype=torch.float32))

    def forward(self, scores: torch.Tensor, mask: Optional[torch.Tensor] = None):
        """
        Args:
            scores: [B, N] tensor with per-branch scores (each column a branch)
            mask:   [B, N] bool/float where 1 enables a branch for that sample.
        Returns:
            fused:   [B, 1] weighted sum of scores
            weights: [B, N] effective weights per sample (after masking)
        """
        B, N = scores.shape
        logits = self.logits.unsqueeze(0).expand(B, -1)  # [B, N]

        if mask is not None:
            # convert mask to float in {0,1}; disable branches by -inf before softmax
            m = mask.to(dtype=scores.dtype)
            minus_inf = torch.finfo(scores.dtype).min
            logits = torch.where(m > 0.5, logits, torch.full_like(logits, minus_inf))
        weights = torch.softmax(logits, dim=1)  # [B, N]
        fused = (scores * weights).sum(dim=1, keepdim=True)
        return fused, weights


class FourBranchIQA(nn.Module):
    """
    Four-branch Portrait IQA with weighted late fusion of per-branch scores.

    Branches:
      1) GlobalBranch        → score_global
      2) FaceBranch          → score_face (uses RetinaFace crop internally)
      3) IlluminationBranch  → score_light (CNN + handcrafted)
      4) BackgroundBranch    → score_bg (plus optional scene logits)

    The final score is a learnable weighted sum of the four scores
    (with masking support if a branch is unavailable, e.g., missing face).
    """
    def __init__(
        self,
        use_global: bool = True,
        use_face: bool = True,
        use_light: bool = True,
        use_background: bool = True,
        image_size: int = 224,
        dropout: float = 0.2,
        scene_classes: int = 2,
        prefer_face: bool = True,
    ):
        super().__init__()
        self.use_global = use_global
        self.use_face = use_face
        self.use_light = use_light
        self.use_background = use_background

        # Build branches lazily based on flags
        if self.use_global:
            self.global_branch = GlobalBranch(dropout=dropout, image_size=image_size)
        if self.use_face:
            self.face_branch = FaceBranch(dropout=dropout, image_size=image_size)
        if self.use_light:
            self.light_branch = IlluminationBranch(dropout=dropout, image_size=image_size)
        if self.use_background:
            self.bg_branch = BackgroundBranch(dropout=dropout, image_size=image_size, scene_classes=scene_classes)

        # Fusion: order is [global, face, light, bg] (keep consistent)
        n = int(self.use_global) + int(self.use_face) + int(self.use_light) + int(self.use_background)

        # Init biases: emphasize face if requested
        init_bias = []
        if self.use_global:
            init_bias.append(0.0)
        if self.use_face:
            init_bias.append(1.0 if prefer_face else 0.0)
        if self.use_light:
            init_bias.append(0.0)
        if self.use_background:
            init_bias.append(0.0)
        self.fusion = WeightedFusion(n_branch=n, init_bias=init_bias)

    @staticmethod
    def _to_tensor(x: Optional[torch.Tensor], device: torch.device, fallback: float = 0.0):
        if x is None:
            return torch.tensor([fallback], dtype=torch.float32, device=device)
        if not torch.is_tensor(x):
            x = torch.tensor([float(x)], dtype=torch.float32, device=device)
        return x.to(device)

    def forward(self, img_path: str) -> Dict[str, torch.Tensor]:
        device = next(self.parameters()).device
        per_branch_scores: List[torch.Tensor] = []
        masks: List[torch.Tensor] = []  # 1 if available, 0 if missing (per sample)
        outputs: Dict[str, torch.Tensor] = {}

        # For simplicity we process a single image per forward (B=1) at inference/training
        # You can vectorize this later with a collate_fn that provides paths per sample.

        # 1) Global
        if self.use_global:
            out_g = self.global_branch(img_path)
            s_g = out_g["score"]  # [1,1]
            per_branch_scores.append(s_g.view(1, 1))
            masks.append(torch.ones(1, 1, device=device))
            outputs["score_global"] = s_g
            outputs["feat_global"] = out_g.get("features")

        # 2) Face
        if self.use_face:
            out_f = self.face_branch(img_path)
            s_f = out_f["score"]  # may be None if no face detected
            if s_f is None:
                per_branch_scores.append(torch.zeros(1, 1, device=device))
                masks.append(torch.zeros(1, 1, device=device))
            else:
                s_f = s_f.to(device)
                per_branch_scores.append(s_f.view(1, 1))
                masks.append(torch.ones(1, 1, device=device))
            outputs["score_face"] = torch.zeros(1,1, device=device) if s_f is None else s_f
            outputs["feat_face"] = None if out_f.get("features") is None else out_f["features"].to(device)

        # 3) Illumination
        if self.use_light:
            out_l = self.light_branch(img_path)
            s_l = out_l["score"]  # [1,1]
            per_branch_scores.append(s_l.view(1, 1))
            masks.append(torch.ones(1, 1, device=device))
            outputs["score_light"] = s_l
            outputs["feat_light"] = out_l.get("features")

        # 4) Background
        if self.use_background:
            out_b = self.bg_branch(img_path)
            s_b = out_b["bg_score"]  # [1,1]
            per_branch_scores.append(s_b.view(1, 1))
            masks.append(torch.ones(1, 1, device=device))
            outputs["score_bg"] = s_b
            outputs["feat_bg"] = out_b.get("features")
            outputs["scene_logits"] = out_b.get("scene_logits")

        # Stack scores/masks to [B=1, N]
        S = torch.cat(per_branch_scores, dim=1).to(device)
        M = torch.cat(masks, dim=1).to(device)

        # Weighted fusion with masking support
        fused, weights = self.fusion(S, mask=M)
        outputs["score_final"] = fused  # [1,1]
        outputs["fusion_weights"] = weights  # [1,N]
        outputs["fusion_mask"] = M
        return outputs


if __name__ == "__main__":
    # Quick smoke test (requires branches & utils implemented)
    model = FourBranchIQA(prefer_face=True)
    model.eval()
    with torch.no_grad():
        out = model("sample_portrait.jpg")
        print({
            "global": out.get("score_global", None),
            "face": out.get("score_face", None),
            "light": out.get("score_light", None),
            "bg": out.get("score_bg", None),
            "final": out["score_final"],
            "weights": out["fusion_weights"],
        })
