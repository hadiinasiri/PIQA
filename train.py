import os
import json
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader

from scipy.stats import spearmanr, pearsonr, kendalltau

# local modules
from DataLoader import OverallScoresDataset, make_splits_csv
from Arch import FourBranchIQA


def corr_safe(func, y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    if np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return 0.0
    r, _ = func(y_true, y_pred)
    return float(0.0 if np.isnan(r) else r)


def compute_target_norm(csv_path: str, target_col: str, split_col: str = "split"):
    df = pd.read_csv(csv_path, sep=None, engine="python")
    if split_col in df.columns:
        df = df[df[split_col].astype(str).str.lower() == "train"].reset_index(drop=True)
    mean = float(df[target_col].mean())
    std = float(df[target_col].std(ddof=0) + 1e-8)
    return {"mean": mean, "std": std}


def single_collate(batch):
    """Collate_fn برای batch_size=1 که همان تک نمونه را عبور می‌دهد."""
    assert len(batch) == 1, "Use batch_size=1 with this collate_fn."
    return batch[0]


def parse_args():
    p = argparse.ArgumentParser()
    # data
    p.add_argument("--dataset-root", type=str, default="Dataset", help="دایرکتوری که CSV و پوشه Overall داخلش است")
    p.add_argument("--csv-name", type=str, default="Scores_Overall.csv")
    p.add_argument("--target-col", type=str, default="JOD")
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--test-ratio", type=float, default=0.1)
    p.add_argument("--stratify-by", type=str, default="", help="مثلا 'SCENE IDX' اگر در CSV هست")

    # training
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--amp", action="store_true")

    # enforce batch_size=1 because model.forward(img_path: str) processes one-by-one
    p.add_argument("--batch-size", type=int, default=1)

    # model
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--scene-classes", type=int, default=2)
    p.add_argument("--no-global", action="store_true")
    p.add_argument("--no-face", action="store_true")
    p.add_argument("--no-light", action="store_true")
    p.add_argument("--no-background", action="store_true")
    p.add_argument("--prefer-face", action="store_true", help="bias اولیه به نفع شاخه چهره")

    # misc
    p.add_argument("--outdir", type=str, default="artifacts")
    p.add_argument("--force-gpu", action="store_true", help="اگر GPU در دسترس نبود خطا بده")
    return p.parse_args()


def main():
    args = parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # ---------- device ----------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.force_gpu and device.type != "cuda":
        raise RuntimeError("GPU در دسترس نیست اما --force-gpu فعال است.")

    # ---------- CSV with split ----------
    csv_path = os.path.join(args.dataset_root, args.csv_name)
    df_cols = pd.read_csv(csv_path, sep=None, engine="python", nrows=1).columns
    if "split" not in df_cols:
        # create a split CSV next to original
        split_csv_path = make_splits_csv(
            dataset_root=args.dataset_root,
            csv_name=args.csv_name,
            target_col=args.target_col,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            stratify_by=(args.stratify_by if args.stratify_by else None),
        )
    else:
        split_csv_path = csv_path

    # ---------- datasets & loaders ----------
    train_ds = OverallScoresDataset(dataset_root=args.dataset_root,
                                    csv_name=os.path.basename(split_csv_path),
                                    use_split="train",
                                    transform=None,  # تصویر را اینجا استفاده نمی‌کنیم
                                    img_size=args.image_size)
    val_ds   = OverallScoresDataset(dataset_root=args.dataset_root,
                                    csv_name=os.path.basename(split_csv_path),
                                    use_split="val",
                                    transform=None,
                                    img_size=args.image_size)

    if args.batch_size != 1:
        print("[WARN] FourBranchIQA فعلاً کالِکت دسته‌ای ندارد؛ batch-size را 1 در نظر می‌گیریم.")
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=args.num_workers,
                              pin_memory=True, collate_fn=single_collate)
    val_loader   = DataLoader(val_ds,   batch_size=1, shuffle=False, num_workers=args.num_workers,
                              pin_memory=True, collate_fn=single_collate)

    # ---------- target normalization ----------
    tnorm = compute_target_norm(split_csv_path, args.target_col)
    with open(os.path.join(args.outdir, "target_norm.json"), "w") as f:
        json.dump(tnorm, f, indent=2)

    # ---------- model ----------
    model = FourBranchIQA(
        use_global=not args.no_global,
        use_face=not args.no_face,
        use_light=not args.no_light,
        use_background=not args.no_background,
        image_size=args.image_size,
        dropout=args.dropout,
        scene_classes=args.scene_classes,
        prefer_face=args.prefer_face,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler(enabled=args.amp)

    best_srcc = -1.0
    patience = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        y_true_epoch, y_pred_epoch = [], []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [train]")
        for x, y, rel, meta in pbar:
            # y: scalar tensor; normalize target
            y = y.to(device)
            y_norm = (y - tnorm["mean"]) / tnorm["std"]

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=args.amp):
                out = model(meta["img_path"])  # model expects a path (string)
                pred = out["score_final"].view_as(y_norm)
                loss = criterion(pred, y_norm)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(loss.item())

            # collect for monitoring (use normalized scale)
            y_true_epoch.append(float(y_norm.detach().cpu().numpy()))
            y_pred_epoch.append(float(pred.detach().cpu().numpy()))

            pbar.set_postfix({"loss": np.mean(train_losses)})

        # -------- validation --------
        model.eval()
        val_true, val_pred = [], []
        with torch.no_grad():
            for x, y, rel, meta in tqdm(val_loader, desc=f"Epoch {epoch}/{args.epochs} [valid]"):
                y = y.to(device)
                y_norm = (y - tnorm["mean"]) / tnorm["std"]
                out = model(meta["img_path"])  # returns dict
                pred = out["score_final"].view_as(y_norm)
                val_true.append(float(y_norm.detach().cpu().numpy()))
                val_pred.append(float(pred.detach().cpu().numpy()))

        srcc = corr_safe(spearmanr, val_true, val_pred)
        plcc = corr_safe(pearsonr,  val_true, val_pred)
        krcc = corr_safe(kendalltau, val_true, val_pred)

        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)) if len(train_losses) else None,
            "val_srcc": srcc,
            "val_plcc": plcc,
            "val_krcc": krcc,
        }
        history.append(row)
        print(f"[Epoch {epoch}] loss={row['train_loss']:.4f} SRCC={srcc:.4f} PLCC={plcc:.4f} KRCC={krcc:.4f}")

        # early stopping on SRCC
        if srcc > best_srcc + 1e-4:
            best_srcc = srcc
            patience = 0
            # save checkpoint
            torch.save(model.state_dict(), os.path.join(args.outdir, "fourbranch_best.pt"))
            # save fusion weights snapshot
            try:
                w = model.fusion.logits.detach().cpu().softmax(dim=0).numpy().tolist()
                with open(os.path.join(args.outdir, "fusion_weights.json"), "w") as f:
                    json.dump({"softmax": w}, f, indent=2)
            except Exception:
                pass
        else:
            patience += 1
            if patience >= args.patience:
                print("Early stopping triggered.")
                break

        # write log
        pd.DataFrame(history).to_csv(os.path.join(args.outdir, "train_log.csv"), index=False)

    # final log dump
    pd.DataFrame(history).to_csv(os.path.join(args.outdir, "train_log.csv"), index=False)
    print("Training finished. Best SRCC:", best_srcc)


if __name__ == "__main__":
    main()
