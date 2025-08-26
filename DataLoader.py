# DataLoader.py
import os
import pandas as pd
from typing import Optional, Tuple, Dict, Any
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T
from sklearn.model_selection import train_test_split


class OverallScoresDataset(Dataset):
    """
    Dataset/Overall        ← تصاویر
    Dataset/Scores_Overall.csv  ← CSV

    ستون‌های CSV (نمونه):
    - IMAGE PATH : مثلا "Overall\\66_Indoor_Scene_0.jpg"
    - JOD, JOD STD, CI LOW, CI HIGH, CI RANGE, QUALITY LEVEL, CLUSTER,
      TOTAL COMPARISONS, IMAGE, SCENE, ATTRIBUTE, SCENE IDX, CONDITION

    تنظیمات مهم:
    - target_col: پیش‌فرض JOD
    - اگر transform=None باشه فقط مسیر و MOS برمی‌گرده (بدون Tensor)
    """

    def __init__(
        self,
        dataset_root: str,
        images_subdir: str = "Overall",
        csv_name: str = "Scores_Overall.csv",
        split_csv_out: Optional[str] = None,
        target_col: str = "JOD",
        use_split: Optional[str] = None,
        transform: Optional[Any] = None,
        img_size: int = 224,
    ):
        super().__init__()
        self.dataset_root = os.path.abspath(dataset_root)
        self.images_dir = os.path.join(self.dataset_root, images_subdir)
        self.csv_path = os.path.join(self.dataset_root, csv_name)
        self.target_col = target_col
        self.transform = transform
        self.img_size = img_size

        if self.transform is None:
            self.transform = T.Compose([
                T.Resize(int(img_size * 1.15)),
                T.CenterCrop(img_size),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
            ])

        # CSV load
        df = pd.read_csv(self.csv_path, sep=None, engine="python")
        df.columns = [c.strip() for c in df.columns]

        # find path column
        path_col = None
        for cand in ["IMAGE PATH", "IMAGE_PATH", "path", "Path"]:
            if cand in df.columns:
                path_col = cand
                break
        if path_col is None:
            raise ValueError("ستون مسیر تصویر (IMAGE PATH) در CSV پیدا نشد.")

        if self.target_col not in df.columns:
            raise ValueError(f"ستون هدف '{self.target_col}' در CSV نیست. ستون‌ها: {list(df.columns)}")

        # تبدیل \ به / (safe, بدون regex)
        rel_paths = (
            df[path_col].astype(str)
            .str.replace("\\", "/", regex=False)
            .str.replace("//", "/", regex=False)
        )

        # ساخت مسیر کامل
        df["abs_path"] = rel_paths.apply(
            lambda p: os.path.join(self.dataset_root, p)
            if not os.path.isabs(p) else p
        )

        # meta columns
        self.meta_cols = [c for c in ["SCENE", "ATTRIBUTE", "SCENE IDX", "CONDITION"] if c in df.columns]

        # split filter
        if use_split is not None:
            if "split" not in df.columns:
                raise ValueError("use_split تعیین شده ولی ستون 'split' در CSV وجود ندارد.")
            df = df[df["split"].astype(str).str.lower() == use_split.lower()].reset_index(drop=True)

        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str, Dict[str, Any]]:
        row = self.df.iloc[idx]
        img_path = row["abs_path"]

        # بارگذاری تصویر
        with Image.open(img_path) as im:
            im = im.convert("RGB")
        x = self.transform(im) if self.transform is not None else None

        y = float(row[self.target_col])

        meta = {k: row[k] for k in self.meta_cols if k in self.df.columns}
        meta["img_path"] = img_path

        return x, torch.tensor(y, dtype=torch.float32), os.path.relpath(img_path, self.dataset_root), meta


def make_splits_csv(
    dataset_root: str,
    csv_name: str = "Scores_Overall.csv",
    target_col: str = "JOD",
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    stratify_by: Optional[str] = None,
    out_path: Optional[str] = None
) -> str:
    """
    CSV اصلی را می‌خواند و ستون split می‌سازد (train/val/test) و ذخیره می‌کند.
    """
    csv_path = os.path.join(dataset_root, csv_name)
    df = pd.read_csv(csv_path, sep=None, engine="python")
    df.columns = [c.strip() for c in df.columns]

    if stratify_by is not None and stratify_by in df.columns:
        strat = df[stratify_by]
    else:
        strat = None

    # train/val_test
    df_train, df_temp = train_test_split(
        df, test_size=val_ratio + test_ratio, random_state=seed, stratify=strat
    )

    if test_ratio > 0:
        val_size = val_ratio / (val_ratio + test_ratio)
        strat_temp = df_temp[stratify_by] if (stratify_by and stratify_by in df_temp.columns) else None
        df_val, df_test = train_test_split(
            df_temp, test_size=1 - val_size, random_state=seed, stratify=strat_temp
        )
    else:
        df_val, df_test = df_temp, pd.DataFrame(columns=df.columns)

    df_train["split"] = "train"
    df_val["split"] = "val"
    if len(df_test):
        df_test["split"] = "test"

    out_df = pd.concat([df_train, df_val, df_test], axis=0).reset_index(drop=True)

    save_path = out_path or os.path.join(dataset_root, "Scores_Overall_with_split.csv")
    out_df.to_csv(save_path, index=False)
    return save_path
