"""Task 4.2: fine-tune a CNN to classify proposals into N+1 = 2 classes (pothole / background).

    uv run python src/02516_project_4/train.py            (on a GPU node, see jobs/train.sh)

Class imbalance (~25 background : 1 pothole) is handled by the sampler, as in the
lecture: every mini-batch has 75% background and 25% pothole proposals, drawn with
replacement, so the network sees all positives many times while the large
background pool is subsampled differently in every batch.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix

sys.path.insert(0, os.path.dirname(__file__))
from dataset import get_train_val_test, load_dataframe  # noqa: E402
from rcnn import ProposalClassifier, crop_box, load_images, predict_crops, to_input  # noqa: E402

OUT_DIR = "outputs"
LABELS_PATH = os.path.join(OUT_DIR, "labeled_proposals_ss_quality_k2000.pkl")


class CropDataset(torch.utils.data.Dataset):
    def __init__(self, table, images, train=False):
        self.boxes = table[["x1", "y1", "x2", "y2"]].to_numpy(np.float32)
        self.files = table["filename"].astype(str).to_numpy()
        self.labels = table["label"].to_numpy(np.int64)
        self.images = images
        self.train = train

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        crop = crop_box(self.images[self.files[i]], self.boxes[i])
        if self.train and np.random.rand() < 0.5:  # horizontal flip as data augmentation
            crop = crop[:, ::-1]
        return torch.from_numpy(np.ascontiguousarray(crop)), self.labels[i]


class BalancedBatchSampler(torch.utils.data.Sampler):
    def __init__(self, labels, batch_size, pos_fraction, n_iter, seed=0):
        self.pos = np.flatnonzero(labels == 1)
        self.neg = np.flatnonzero(labels == 0)
        self.n_pos = int(round(batch_size * pos_fraction))
        self.n_neg = batch_size - self.n_pos
        self.n_iter = n_iter
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.n_iter

    def __iter__(self):
        for _ in range(self.n_iter):
            yield np.concatenate([self.rng.choice(self.pos, self.n_pos), self.rng.choice(self.neg, self.n_neg)]).tolist()


def classification_metrics(probs, labels, threshold=0.5):
    pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": (tp + tn) / len(labels),
        "pothole_recall": tp / (tp + fn),
        "pothole_precision": tp / max(tp + fp, 1),
        "background_recall": tn / (tn + fp),
        "confusion": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "n": int(len(labels)), "n_pos": int(labels.sum()),
    }


def cross_entropy(probs, labels):
    p = np.clip(np.where(labels == 1, probs, 1 - probs), 1e-7, 1)
    return float(-np.log(p).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--iters", type=int, default=300, help="iterations per epoch")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--pos-fraction", type=float, default=0.25)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=int(os.environ.get("LSB_DJOB_NUMPROC", 8)))
    p.add_argument("--out", default=os.path.join(OUT_DIR, "rcnn_resnet50.pt"))
    args = p.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device} {torch.cuda.get_device_name() if device.type == 'cuda' else ''}", flush=True)

    df = load_dataframe()
    train_imgs, val_imgs, _ = get_train_val_test(df)
    table = pd.read_pickle(LABELS_PATH)
    table = table[table.split == "train"]
    train_tab = table[table.filename.isin(set(train_imgs.filename))].reset_index(drop=True)
    val_tab = table[table.filename.isin(set(val_imgs.filename))].reset_index(drop=True)
    counts = {}
    for name, t in (("train", train_tab), ("val", val_tab)):
        counts[name] = {"images": int(t.filename.nunique()), "pothole": int((t.label == 1).sum()),
                        "background": int((t.label == 0).sum())}
        print(name, counts[name], flush=True)

    images = load_images(pd.concat([train_imgs, val_imgs]))
    train_ds = CropDataset(train_tab, images, train=True)
    val_ds = CropDataset(val_tab, images)

    # validation during training: all positives + a fixed random 15k background subset (full set at the end)
    rng = np.random.default_rng(0)
    val_sub_idx = np.concatenate([np.flatnonzero(val_ds.labels == 1),
                                  rng.choice(np.flatnonzero(val_ds.labels == 0), 15000, replace=False)])
    loader_kw = dict(num_workers=args.workers, pin_memory=True, persistent_workers=True)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_sampler=BalancedBatchSampler(train_ds.labels, args.batch, args.pos_fraction, args.iters), **loader_kw)
    val_sub_loader = torch.utils.data.DataLoader(torch.utils.data.Subset(val_ds, val_sub_idx), batch_size=256, **loader_kw)

    model = ProposalClassifier().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    history, best_loss = [], np.inf
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, loss_sum, acc_sum, n = time.time(), 0.0, 0.0, 0
        for x, y in train_loader:
            x, y = to_input(x, device), y.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(x)
            loss = F.cross_entropy(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.item()
            acc_sum += (logits.argmax(1) == y).float().mean().item()
            n += 1
        probs = predict_crops(model, val_sub_loader, device)
        y_val = val_ds.labels[val_sub_idx]
        m = classification_metrics(probs, y_val)
        val_loss = cross_entropy(probs, y_val)
        rec = {"epoch": epoch, "train_loss": loss_sum / n, "train_acc": acc_sum / n, "val_loss": val_loss,
               **{f"val_{k}": v for k, v in m.items() if k != "confusion"}, "time_s": time.time() - t0}
        history.append(rec)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}), flush=True)
        if val_loss < best_loss:  # keep the epoch with the lowest validation loss
            best_loss = val_loss
            torch.save(model.state_dict(), args.out)

    # final evaluation of the best checkpoint on the FULL validation set (natural class balance)
    model.load_state_dict(torch.load(args.out, map_location=device))
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=256, **loader_kw)
    probs = predict_crops(model, val_loader, device)
    final = classification_metrics(probs, val_ds.labels, 0.5)
    final["best_epoch"] = int(np.argmin([r["val_loss"] for r in history]) + 1)
    final["always_background_accuracy"] = float((val_ds.labels == 0).mean())
    print(json.dumps(final, indent=1, default=float), flush=True)
    with open(os.path.join(OUT_DIR, "train_results.json"), "w") as f:
        json.dump({"args": vars(args), "counts": counts, "history": history, "final_val": final}, f, indent=1, default=float)
    print(f"Saved {args.out} and {OUT_DIR}/train_results.json")


if __name__ == "__main__":
    main()
