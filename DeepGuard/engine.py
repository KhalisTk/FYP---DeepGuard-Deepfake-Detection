"""
engine.py — training loop, video-level scoring, metrics, checkpoints
=====================================================================
Video-level scoring (used for validation, testing and the bot alike):
  the video's 20 face crops give two 16-frame windows (start and end) -> each is also
  scored mirrored (if EVAL_TTA_FLIP) -> P(fake) = mean of those 2-4 scores.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, confusion_matrix, roc_curve
from torch.utils.data import Dataset, DataLoader

from config import CFG, plain_cfg
from data import build_transforms, frame_files, resolve_version
from model import build_model
from utils import tqdm


# ------------------------------------------------------------------ checkpoints
def save_ckpt(path, model, **meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"state_dict": model.state_dict(), "model_args": model.args, "cfg": plain_cfg(), **meta}, tmp)
    tmp.replace(path)                                  # never leaves a half-written checkpoint on Drive


def load_ckpt(path, model=None):
    ck = torch.load(path, map_location=CFG.DEVICE, weights_only=False)   # our own file
    if model is None:
        model = build_model(pretrained=False, device=CFG.DEVICE, **ck.get("model_args", {}))
    model.load_state_dict(ck["state_dict"])
    return model, ck


def new_model(pretrained=True):
    return build_model(pretrained=pretrained, device=CFG.DEVICE, hidden=CFG.LSTM_HIDDEN, layers=CFG.LSTM_LAYERS,
                       bidirectional=CFG.BIDIRECTIONAL, dropout=CFG.DROPOUT)


# ------------------------------------------------------------------ metrics
def eer(labels, probs):
    fpr, tpr, _ = roc_curve(labels, probs)
    i = int(np.nanargmin(np.abs((1 - tpr) - fpr)))
    return float((fpr[i] + 1 - tpr[i]) / 2)


def metrics(labels, probs, thr=0.5):
    y, p = np.asarray(labels), np.asarray(probs)
    both = len(set(y.tolist())) > 1
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"n": int(len(y)), "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()),
            "auc": float(roc_auc_score(y, p)) if both else None,
            "accuracy": float(accuracy_score(y, pred)),
            "f1_fake": float(f1_score(y, pred, zero_division=0)),
            "eer": eer(y, p) if both else None,
            "real_called_fake": float(fp / max(1, tn + fp)),     # false-alarm rate
            "fake_called_real": float(fn / max(1, fn + tp)),     # miss rate
            "confusion_tn_fp_fn_tp": [int(tn), int(fp), int(fn), int(tp)]}


def fmt(m):
    if not m:
        return "-"
    a = f"{m['auc']:.4f}" if m.get("auc") is not None else "n/a"
    return f"AUC {a} | acc {m['accuracy']:.3f} | false alarms {m['real_called_fake']:.2f} | misses {m['fake_called_real']:.2f} | n={m['n']}"


# ------------------------------------------------------------------ video-level scoring
class _VideoClips(Dataset):
    def __init__(self, recs, version):
        self.recs, self.version, self.tf = recs, version, build_transforms(False)

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        files = frame_files(r["variants"][resolve_version(r, self.version)]["path"])
        L = CFG.SEQ_LEN
        if len(files) < L:
            files = files + [files[-1]] * (L - len(files))
        frames = torch.stack([self.tf(Image.open(f).convert("RGB")) for f in files])
        starts = sorted({0, len(files) - L})
        clips = [frames[s:s + L] for s in starts]
        if CFG.EVAL_TTA_FLIP:
            clips += [c.flip(-1) for c in clips]
        return torch.stack(clips), r["label"], r["video_id"]


@torch.no_grad()
def score_videos(model, recs, version="orig", desc="score"):
    """Returns list of {video_id, label, p_fake} for one version of each video."""
    model.eval()
    dl = DataLoader(_VideoClips(recs, version), batch_size=1, num_workers=CFG.NUM_WORKERS,
                    pin_memory=(CFG.DEVICE == "cuda"))
    out = []
    for clips, y, vid in tqdm(dl, desc=desc, leave=False):
        with torch.autocast("cuda", enabled=(CFG.DEVICE == "cuda")):
            logits = model(clips[0].to(CFG.DEVICE, non_blocking=True))
        out.append({"video_id": vid[0], "label": int(y[0]), "p_fake": float(torch.sigmoid(logits.float()).mean())})
    return out


def evaluate(model, recs, version="orig", tag="", per_video_file=None):
    rows = score_videos(model, recs, version, desc=f"eval {tag} [{version}]")
    m = metrics([r["label"] for r in rows], [r["p_fake"] for r in rows]) if rows else None
    if per_video_file:
        Path(per_video_file).parent.mkdir(parents=True, exist_ok=True)
        Path(per_video_file).write_text(json.dumps({"version": version, "metrics": m, "per_video": rows}, indent=1))
    return m, rows


# ------------------------------------------------------------------ training
def run_epoch(model, loader, optimizer, scaler, scheduler=None, desc="train", max_batches=None,
              freeze_backbone=False):
    model.train()
    if freeze_backbone:
        model.backbone.eval()          # frozen CNN: BatchNorm statistics must not drift either
    crit = nn.BCEWithLogitsLoss()
    losses = []
    for b, (x, y, _) in enumerate(tqdm(loader, desc=desc, leave=False)):
        if max_batches and b >= max_batches:
            break
        x, y = x.to(CFG.DEVICE, non_blocking=True), y.to(CFG.DEVICE)
        with torch.autocast("cuda", enabled=(CFG.DEVICE == "cuda")):
            # label smoothing: targets 0.05 / 0.95, so the model is not pushed to absolute certainty
            ls = CFG.LABEL_SMOOTHING
            loss = crit(model(x), y * (1 - ls) + 0.5 * ls)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.0)
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()
        losses.append(loss.item())
    return float(np.mean(losses)) if losses else float("nan")


def make_scaler():
    return torch.amp.GradScaler("cuda", enabled=(CFG.DEVICE == "cuda"))


class Timer:
    def __init__(self):
        self.t = time.time()

    def lap(self):
        d, self.t = time.time() - self.t, time.time()
        return f"{d / 60:.1f} min"


# ------------------------------------------------------------------ resumable training loop
def fit(model, train_loader, val_recs, val_version, epochs, optimizer, run_dir, tag,
        freeze_epochs=0, max_batches=None, val_limit=None, stop_after=None):
    """Train for `epochs`, keep the epoch with the best validation AUC (on `val_version`).
    Progress is saved to `run_dir` (on Drive) after every epoch, so a disconnect resumes where it stopped.
    val_recs=None -> no selection, the last epoch is kept (used for the final model on all data).
    stop_after=N -> the learning-rate schedule is laid out for `epochs`, but training stops after epoch N
    (the final model then sees exactly the learning rates the cross-validation folds saw up to N).
    Returns dict(best_path, best_epoch, best_val_auc, history)."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    last_p, best_p, hist_p = run_dir / "last.pt", run_dir / "best.pt", run_dir / "history.json"
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = make_scaler()
    start, best_auc, best_epoch, history = 1, -1.0, 0, []
    if last_p.exists():                                  # resume after a disconnect
        ck = torch.load(last_p, map_location=CFG.DEVICE, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        optimizer.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start, best_auc, best_epoch, history = ck["epoch"] + 1, ck["best_auc"], ck["best_epoch"], ck["history"]
        print(f"  resuming {tag} from epoch {start} (best so far: epoch {best_epoch}, val AUC {best_auc:.4f})")
    val_sub = val_recs[:val_limit] if (val_recs and val_limit) else val_recs
    last_ep = min(epochs, stop_after) if stop_after else epochs
    for ep in range(start, last_ep + 1):
        t = Timer()
        frozen = ep <= freeze_epochs
        model.set_backbone_trainable(not frozen)
        loss = run_epoch(model, train_loader, optimizer, scaler, desc=f"{tag} ep{ep}", max_batches=max_batches,
                         freeze_backbone=frozen)
        sched.step()
        line = f"  [{tag}] epoch {ep:02d}/{epochs} {'(CNN frozen) ' if frozen else ''}train loss {loss:.4f}"
        if val_sub:
            m, _ = evaluate(model, val_sub, val_version, tag=f"{tag} val")
            auc = m["auc"] if m and m["auc"] is not None else -1.0
            line += f" | val AUC [{val_version}] {auc:.4f}" if auc >= 0 else " | val AUC n/a (one class only)"
            improved = auc > best_auc or not best_p.exists()
        else:
            auc, improved = None, True
        if improved:
            best_auc, best_epoch = (auc if auc is not None else best_auc), ep
            save_ckpt(best_p, model, epoch=ep, val_auc=auc, tag=tag)
            line += "  <- best"
        history.append({"epoch": ep, "train_loss": loss, "val_auc": auc})
        torch.save({"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": sched.state_dict(), "scaler": scaler.state_dict(), "epoch": ep,
                    "best_auc": best_auc, "best_epoch": best_epoch, "history": history}, last_p.with_suffix(".tmp"))
        last_p.with_suffix(".tmp").replace(last_p)
        hist_p.write_text(json.dumps(history, indent=1))
        print(line + f" | {t.lap()}", flush=True)
        if ep == last_ep and last_ep < epochs:
            print(f"  [{tag}] stopping after epoch {last_ep} as planned")
    return {"best_path": str(best_p), "best_epoch": best_epoch,
            "best_val_auc": best_auc if val_sub else None, "history": history}


def clear_run(run_dir):
    """Remove resume files once a run's results are safely written."""
    for name in ("last.pt", "best.pt", "history.json"):
        (Path(run_dir) / name).unlink(missing_ok=True)
    try:
        Path(run_dir).rmdir()
    except OSError:
        pass
