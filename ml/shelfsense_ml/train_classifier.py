"""Fine-tune a ViT for fine-grained SKU recognition on product crops.

python -m shelfsense_ml.train_classifier --config configs/classifier.yaml [train.epochs=20 ...]

Input: ``crops.csv`` with columns ``path,sku,store_id`` (see ``extract_crops``). Validation uses
stores that are absent from training, so the reported accuracy reflects new-store performance.
Output (consumed by the API): ``model.pt``, ``config.json``, ``labels.json``, ``metrics.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np

from shelfsense_ml.common import git_version, load_config, log, register_eval, seed_everything, setup_logging
from shelfsense_ml.metrics import macro_f1, topk_accuracy


def read_crops(csv_path: Path) -> list[dict]:
    root = csv_path.parent
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        p = Path(r["path"])
        r["path"] = str(p if p.is_absolute() else root / p)
    return rows


def split_by_store(rows: list[dict], val_stores: list[str] | None, val_frac: float, seed: int):
    stores = sorted({r["store_id"] for r in rows})
    if not val_stores:
        rng = random.Random(seed)
        shuffled = stores[:]
        rng.shuffle(shuffled)
        val_stores = shuffled[: max(1, round(len(stores) * val_frac))]
    vs = set(val_stores)
    train = [r for r in rows if r["store_id"] not in vs]
    val = [r for r in rows if r["store_id"] in vs]
    labels = sorted({r["sku"] for r in train})
    unseen = {r["sku"] for r in val} - set(labels)
    if unseen:
        log.warning("%d SKUs appear only in validation stores and are dropped from val", len(unseen))
        val = [r for r in val if r["sku"] in set(labels)]
    return train, val, labels, sorted(vs)


def main() -> None:
    import timm
    import torch
    from PIL import Image
    from timm.data import resolve_data_config
    from torch import nn
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
    from torchvision import transforms as T

    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    seed_everything(cfg.get("seed", 0))
    t = cfg["train"]

    rows = read_crops(Path(cfg["data"]["crops_csv"]))
    train_rows, val_rows, labels, val_stores = split_by_store(
        rows, cfg["data"].get("val_stores"), cfg["data"].get("val_frac", 0.2), cfg.get("seed", 0)
    )
    idx = {s: i for i, s in enumerate(labels)}
    log.info("classes=%d train=%d val=%d val_stores=%s", len(labels), len(train_rows), len(val_rows), val_stores)

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model = timm.create_model(
        cfg["arch"], pretrained=True, num_classes=len(labels), drop_path_rate=t.get("drop_path", 0.1)
    )
    dcfg = resolve_data_config({}, model=model)
    size, mean, std = dcfg["input_size"][-1], list(dcfg["mean"]), list(dcfg["std"])

    # No horizontal flips: mirrored packaging text is a different-looking product.
    train_tf = T.Compose(
        [
            T.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.6, 1.4), interpolation=T.InterpolationMode.BICUBIC),
            T.RandomApply([T.ColorJitter(0.3, 0.3, 0.2, 0.02)], p=0.8),
            T.RandomApply([T.GaussianBlur(5, (0.1, 1.5))], p=0.2),
            T.RandomPerspective(0.15, p=0.3),
            T.ToTensor(),
            T.Normalize(mean, std),
            T.RandomErasing(p=0.25, scale=(0.02, 0.15)),
        ]
    )
    val_tf = T.Compose(
        [T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(mean, std)]
    )

    class Crops(Dataset):
        def __init__(self, items, tf):
            self.items, self.tf = items, tf

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            r = self.items[i]
            return self.tf(Image.open(r["path"]).convert("RGB")), idx[r["sku"]]

    # Long-tailed catalogues: sample classes ~uniformly so rare SKUs are seen.
    counts = Counter(r["sku"] for r in train_rows)
    weights = [1.0 / math.sqrt(counts[r["sku"]]) for r in train_rows]
    sampler = WeightedRandomSampler(weights, num_samples=len(train_rows), replacement=True)
    nw = t.get("workers", 8)
    train_dl = DataLoader(
        Crops(train_rows, train_tf),
        batch_size=t["batch"],
        sampler=sampler,
        num_workers=nw,
        pin_memory=True,
        drop_last=True,
    )
    val_dl = DataLoader(Crops(val_rows, val_tf), batch_size=t["batch"] * 2, num_workers=nw)

    model.to(device)
    # Layer-wise LR: smaller for the backbone, larger for the new head.
    head = list(model.get_classifier().parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW(
        [{"params": backbone, "lr": t["lr"]}, {"params": head, "lr": t["lr"] * 10}],
        weight_decay=t.get("weight_decay", 0.05),
    )
    steps = t["epochs"] * len(train_dl)
    warm = int(t.get("warmup_frac", 0.05) * steps)

    def lr_lambda(s: int) -> float:  # linear warmup then cosine decay
        if s < warm:
            return (s + 1) / max(warm, 1)
        return 0.5 * (1 + math.cos(math.pi * (s - warm) / max(steps - warm, 1)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=t.get("label_smoothing", 0.1))
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_dir = Path(cfg.get("export_dir", "../models/classifier"))
    out_dir.mkdir(parents=True, exist_ok=True)
    best, patience, bad = -1.0, t.get("patience", 5), 0
    best_metrics: dict = {}

    for epoch in range(t["epochs"]):
        model.train()
        running = 0.0
        for step, (x, y) in enumerate(train_dl):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), t.get("grad_clip", 1.0))
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
            if step % 50 == 0:
                log.info("epoch %d step %d/%d loss %.4f", epoch, step, len(train_dl), loss.item())

        model.eval()
        logits, targets = [], []
        with torch.inference_mode():
            for x, y in val_dl:
                logits.append(model(x.to(device)).float().cpu().numpy())
                targets.append(y.numpy())
        lg, tg = np.concatenate(logits), np.concatenate(targets)
        f1, per_class_f1 = macro_f1(lg.argmax(1), tg, len(labels))
        m = {
            "top1": topk_accuracy(lg, tg, 1),
            "top5": topk_accuracy(lg, tg, 5),
            "macro_f1": f1,
            "train_loss": running / len(train_dl),
            "epoch": epoch,
        }
        log.info("val %s", {k: round(v, 4) for k, v in m.items()})

        if m["top1"] > best:
            best, bad, best_metrics = m["top1"], 0, m
            torch.save(model.state_dict(), out_dir / "model.pt")
            per_class = {labels[c]: {"f1": round(float(per_class_f1[c]), 4)} for c in range(len(labels))}
            (out_dir / "per_class.json").write_text(json.dumps(per_class, indent=1))
        else:
            bad += 1
            if bad >= patience:
                log.info("early stopping at epoch %d", epoch)
                break

    version = f"{cfg.get('name', 'vit-sku')}@{git_version()}"
    (out_dir / "labels.json").write_text(json.dumps(labels))
    (out_dir / "config.json").write_text(
        json.dumps({"arch": cfg["arch"], "img_size": size, "mean": mean, "std": std, "version": version}, indent=2)
    )
    (out_dir / "metrics.json").write_text(json.dumps(best_metrics, indent=2))
    log.info("best val top1=%.4f saved to %s", best, out_dir)

    register_eval(
        {
            "task": "classification",
            "model_name": cfg["arch"],
            "model_version": version,
            "dataset": Path(cfg["data"]["crops_csv"]).parent.name,
            "split": f"val stores: {','.join(val_stores)}",
            "metrics": {k: float(v) for k, v in best_metrics.items()},
            "per_class": json.loads((out_dir / "per_class.json").read_text()),
        },
        cfg.get("api_url"),
    )


if __name__ == "__main__":
    main()
