
#!/usr/bin/env python3
"""
Oxford-IIIT Pet — Imbalanced fine-tuning experiments

Creates an imbalanced train set: keep only a fraction (e.g., 0.2) of CAT-breed images,
but keep all DOG-breed images. Compare:
  - plain cross-entropy (CE)
  - weighted cross-entropy (class weights ~ 1/freq)
  - oversampling minority classes (WeightedRandomSampler)

Also reports per-class accuracy + macro/micro metrics on the test set.

Examples:
  # Baseline: imbalanced, normal CE
  python train_pets_imbalanced.py --imbalance_cats_frac 0.2 --loss ce --sampler shuffle

  # Weighted CE
  python train_pets_imbalanced.py --imbalance_cats_frac 0.2 --loss weighted --sampler shuffle

  # Oversampling (sampler replaces shuffle)
  python train_pets_imbalanced.py --imbalance_cats_frac 0.2 --loss ce --sampler oversample

  # Combine (ok to mix, but usually try them separately first)
  python train_pets_imbalanced.py --imbalance_cats_frac 0.2 --loss weighted --sampler oversample
"""

import argparse
import math
import os
import random
from collections import defaultdict, Counter
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet
from torchvision.models import resnet18, resnet34, ResNet18_Weights, ResNet34_Weights


# ------------------------------
# Utils
# ------------------------------

def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = False
    cudnn.benchmark = True

def accuracy_top1(logits, targets):
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()

def per_class_accuracy(model, loader, device, num_classes):
    model.eval()
    correct = torch.zeros(num_classes, dtype=torch.long)
    total   = torch.zeros(num_classes, dtype=torch.long)
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            preds = logits.argmax(1)
            for c in range(num_classes):
                mask = (y == c)
                total[c]   += mask.sum().item()
                correct[c] += (preds[mask] == c).sum().item()
    acc_per_class = torch.where(total > 0, correct.float()/total.float(), torch.zeros_like(total, dtype=torch.float))
    return acc_per_class.cpu().tolist(), correct.tolist(), total.tolist()

def confusion_matrix(model, loader, device, num_classes):
    cm = torch.zeros((num_classes, num_classes), dtype=torch.long)
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device); y = y.to(device)
            preds = model(x).argmax(1)
            for t, p in zip(y.view(-1), preds.view(-1)):
                cm[t.long(), p.long()] += 1
    return cm.cpu()

def label_lists(ds):
    # returns target list for a dataset or subset
    if isinstance(ds, Subset):
        base = ds.dataset
        yall = base._labels
        return [int(yall[i]) for i in ds.indices]
    else:
        return [int(y) for y in ds._labels]

def is_cat_class(c):
    # torchvision Oxford-IIIT Pet ordering: 0..11 cats, 12..36 dogs
    return int(c) < 12


# ------------------------------
# Data (with imbalance)
# ------------------------------

def build_transforms(img_size: int):
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    train_tfms = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    val_tfms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_tfms, val_tfms

def stratified_split_indices(targets, val_ratio=0.1, seed=42):
    rng = random.Random(seed)
    class_to_indices = defaultdict(list)
    for idx, y in enumerate(targets):
        class_to_indices[int(y)].append(idx)
    train_idx, val_idx = [], []
    for _, idxs in class_to_indices.items():
        rng.shuffle(idxs)
        n_val = max(1, int(len(idxs) * val_ratio))
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:])
    return train_idx, val_idx

def make_imbalanced_indices(train_indices: List[int], labels_all: List[int], cats_frac: float, seed=42):
    """
    Keep only a fraction of CAT samples in the training set; keep all DOG samples.
    """
    rng = random.Random(seed)
    per_class = defaultdict(list)
    for idx in train_indices:
        per_class[int(labels_all[idx])].append(idx)

    imbalanced_train = []
    for c, idxs in per_class.items():
        if is_cat_class(c):
            rng.shuffle(idxs)
            keep = max(1, int(len(idxs) * cats_frac))
            imbalanced_train.extend(idxs[:keep])
        else:
            imbalanced_train.extend(idxs)  # dogs unchanged
    return imbalanced_train

def build_loaders_imbalanced(
    data_root: str, img_size: int, batch_size: int, workers: int,
    cats_frac: float, sampler_kind: str
):
    """
    Build train/val/test loaders.
    Imbalance is applied ONLY to the TRAIN subset, by downsampling cats to cats_frac.
    sampler_kind: "shuffle" (standard) or "oversample".
    """
    train_tfms, val_tfms = build_transforms(img_size)

    base_trainval = OxfordIIITPet(data_root, split="trainval", target_types="category", transform=train_tfms, download=False)
    base_trainval_val = OxfordIIITPet(data_root, split="trainval", target_types="category", transform=val_tfms, download=False)
    test_set = OxfordIIITPet(data_root, split="test", target_types="category", transform=val_tfms, download=False)

    labels_all = [int(y) for y in base_trainval._labels]
    train_idx, val_idx = stratified_split_indices(labels_all, val_ratio=0.1, seed=42)

    # Make imbalanced train indices (downsample cats)
    imb_train_idx = make_imbalanced_indices(train_idx, labels_all, cats_frac=cats_frac, seed=42)

    train_set = Subset(base_trainval, imb_train_idx)
    val_set   = Subset(base_trainval_val, val_idx)

    # Optional oversampling sampler for TRAIN
    train_sampler = None
    shuffle = True
    if sampler_kind == "oversample":
        # weight per sample = 1 / class_count
        train_targets = label_lists(train_set)
        class_counts = Counter(train_targets)
        weights_per_class = {c: 1.0 / cnt for c, cnt in class_counts.items()}
        sample_weights = torch.tensor([weights_per_class[int(c)] for c in train_targets], dtype=torch.double)
        train_sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
        shuffle = False  # sampler controls sampling

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=shuffle,
                              sampler=train_sampler, num_workers=workers, pin_memory=True, drop_last=False)
    val_loader   = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                              num_workers=workers, pin_memory=True)
    test_loader  = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                              num_workers=workers, pin_memory=True)

    num_classes = 37
    return train_loader, val_loader, test_loader, num_classes, train_set

# ------------------------------
# Model / Optim / Loss
# ------------------------------

def build_model(arch: str, num_classes: int, imagenet_weights: bool=True):
    if arch == "resnet18":
        weights = ResNet18_Weights.IMAGENET1K_V1 if imagenet_weights else None
        model = resnet18(weights=weights)
    elif arch == "resnet34":
        weights = ResNet34_Weights.IMAGENET1K_V1 if imagenet_weights else None
        model = resnet34(weights=weights)
    else:
        raise ValueError("arch must be resnet18 or resnet34")
    in_feat = model.fc.in_features
    model.fc = nn.Linear(in_feat, num_classes)
    return model

def class_weights_from_trainset(train_set, num_classes=37, power: float = 1.0):
    """
    Compute class weights ~ 1 / (freq^power). power=1 is standard inverse frequency.
    """
    y = label_lists(train_set)
    counts = Counter(y)
    weights = torch.zeros(num_classes, dtype=torch.float)
    for c in range(num_classes):
        freq = counts.get(c, 0)
        if freq > 0:
            weights[c] = (1.0 / (freq ** power))
        else:
            weights[c] = 0.0
    # normalize for scale stability (optional)
    if weights.sum() > 0:
        weights = weights * (num_classes / weights.sum())
    return weights

def build_optimizer(model, lr: float, weight_decay: float):
    # Simple: single LR for all (you can split head/body if you want)
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

# ------------------------------
# Train / Eval
# ------------------------------

def run_one_epoch(model, loader, criterion, optimizer, device, scaler=None, train=True):
    model.train(train)
    total_loss, total_correct, total_seen = 0.0, 0, 0
    for imgs, targets in loader:
        imgs = imgs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.set_grad_enabled(train), torch.cuda.amp.autocast(enabled=(scaler is not None)):
            logits = model(imgs)
            loss = criterion(logits, targets)

        if train:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

        bs = targets.size(0)
        total_loss += loss.item() * bs
        total_correct += (logits.argmax(1) == targets).sum().item()
        total_seen += bs

    return total_loss / max(1, total_seen), total_correct / max(1, total_seen)

# ------------------------------
# Main
# ------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="./Dataset")
    ap.add_argument("--arch", type=str, default="resnet34", choices=["resnet18","resnet34"])
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)

    # Imbalance controls
    ap.add_argument("--imbalance_cats_frac", type=float, default=0.2,
                    help="fraction of CAT images kept in TRAIN (dogs kept 100%)")

    # Loss / sampling strategy
    ap.add_argument("--loss", type=str, default="ce", choices=["ce","weighted"],
                    help="plain CE vs weighted CE")
    ap.add_argument("--sampler", type=str, default="shuffle", choices=["shuffle","oversample"],
                    help="standard shuffle vs oversampling minority")
    ap.add_argument("--weight_power", type=float, default=1.0,
                    help="class weight ~ 1/(freq^power); 1.0=inverse freq, 0.5=softer")

    # Opt
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)

    # Misc
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    ap.add_argument("--outdir", type=str, default="./runs_pets_imbalanced")
    ap.add_argument("--name", type=str, default="")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.outdir, exist_ok=True)

    train_loader, val_loader, test_loader, num_classes, train_set = build_loaders_imbalanced(
        args.data, args.img, args.batch, args.workers,
        cats_frac=args.imbalance_cats_frac, sampler_kind=args.sampler
    )

    # Model
    model = build_model(args.arch, num_classes, imagenet_weights=True).to(device)

    # Loss
    if args.loss == "weighted":
        w = class_weights_from_trainset(train_set, num_classes, power=args.weight_power).to(device)
        criterion = nn.CrossEntropyLoss(weight=w, label_smoothing=args.label_smoothing)
        print(f"[Info] Using WEIGHTED CE. Example weights (first 5): {w[:5].tolist()}")
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    # Optimizer
    optimizer = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)

    scaler = torch.cuda.amp.GradScaler()

    best_val = 0.0
    for epoch in range(1, args.epochs+1):
        tr_loss, tr_acc = run_one_epoch(model, train_loader, criterion, optimizer, device, scaler, train=True)
        va_loss, va_acc = run_one_epoch(model, val_loader,   criterion, optimizer, device, scaler=None, train=False)

        print(f"[Epoch {epoch:02d}/{args.epochs}] "
              f"train_loss={tr_loss:.4f} | train_acc={tr_acc*100:5.2f}% | "
              f"val_loss={va_loss:.4f} | val_acc={va_acc*100:5.2f}%")

        if va_acc > best_val:
            best_val = va_acc
            run_name = f"imb_cats{args.imbalance_cats_frac}_{args.loss}_{args.sampler}_{args.arch}"
            if args.name:
                run_name += f"_{args.name}"
            save_dir = Path(args.outdir) / run_name
            save_dir.mkdir(parents=True, exist_ok=True)
            ckpt = save_dir / "best.pt"
            torch.save({
                "model": model.state_dict(),
                "arch": args.arch,
                "num_classes": num_classes,
                "val_acc": best_val,
                "epoch": epoch,
                "args": vars(args),
            }, ckpt)
            print(f"  ⭐ New best val_acc={best_val*100:.2f}% → saved to {ckpt}")

    # Final test metrics + per-class report
    test_loss, test_acc = run_one_epoch(model, test_loader, criterion, optimizer, device, scaler=None, train=False)
    acc_per_cls, correct, total = per_class_accuracy(model, test_loader, device, num_classes)

    # Macro/micro
    import numpy as np
    acc_macro = float(np.mean([a for a, t in zip(acc_per_cls, total) if t > 0]))
    acc_micro = test_acc

    print("\n=== TEST RESULTS ===")
    print(f"Overall (micro) acc: {acc_micro*100:.2f}%")
    print(f"Macro acc (mean per-class): {acc_macro*100:.2f}%")

    # Summarize cats vs dogs averages
    cats_idx = list(range(12))
    dogs_idx = list(range(12, 37))
    def avg_of(indices):
        vals = [acc_per_cls[i] for i in indices if total[i] > 0]
        return 0.0 if not vals else float(sum(vals)/len(vals))
    cats_acc = avg_of(cats_idx)
    dogs_acc = avg_of(dogs_idx)
    print(f"Avg accuracy on CAT classes (minority): {cats_acc*100:.2f}%")
    print(f"Avg accuracy on DOG classes (majority): {dogs_acc*100:.2f}%")

    # Optional confusion matrix (comment out if large)
    cm = confusion_matrix(model, test_loader, device, num_classes)
    print("\nConfusion matrix shape:", tuple(cm.shape))
    # You can save it if you want:
    torch.save(cm, Path(args.outdir)/"confmat.pt")


if __name__ == "__main__":
    main()
