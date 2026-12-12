"""
STEP 5 — train the MOTION and APPEARANCE branches, then score every validation + test video with all 3 branches
==================================================================================================================
  --branch face         FACE branch = v2's trained model (models/face_model_v2.pt), NOT retrained. Scores the
                        val + test videos that have face crops. DF26: v2's OUT-OF-FOLD scores are used instead
                        (v2's final model trained on every DF26 person). Also scores the v1 model on test videos
                        (only for the v1 / v2 / v3 comparison in the report).
  --branch appearance   AppearanceNet on cached CLIP embeddings (minutes)
  --branch motion       ResNet-18 + Bi-LSTM on optical-flow images (1-3 h on an L4)
  --branch all          the three, in that order
Training uses the TRAIN split of every non-test-only dataset (mix: data_v3.mix_weights); the epoch with the
best validation AUC at WhatsApp quality is kept. Progress is saved to Drive after every epoch
(models/_running/<branch>/), so after a disconnect: cells 1-2, then this cell again - it resumes.

Outputs:
  models/appearance_model.pt, models/motion_model.pt
  results/scores/{face,face_v1,appearance,motion}.json   {dataset: {video_id: {version: P(fake)}}}
  results/training_<branch>.json                          epoch history, mix, validation AUC

Usage:
    python train_branches.py --fresh       # after adding a dataset: back up, then retrain from epoch 1
    python train_branches.py --branch all
    python train_branches.py --branch motion --epochs 8
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, WeightedRandomSampler

from config import CFG, ensure_dirs, set_seed, plain_cfg
from data_v3 import AppearanceSet, MotionSet, all_records, mix_weights, describe_mix, resolve
from model import AppearanceNet, ResNetLSTM
from utils import tqdm

SCORES = CFG.RESULTS / "scores"
RUNNING = CFG.CKPT / "_running"
SCORE_VERSIONS = ("orig", "wa_sd", "wa_hd", "wa_fwd")


# ------------------------------------------------------------------ generic training loop (resumable)
def _loader(ds, batch, train, weights=None, n=None):
    sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), n, replacement=True) \
        if train else None
    return DataLoader(ds, batch_size=batch, sampler=sampler, shuffle=False, drop_last=train,
                      num_workers=CFG.NUM_WORKERS, pin_memory=(CFG.DEVICE == "cuda"),
                      persistent_workers=CFG.NUM_WORKERS > 0)


@torch.no_grad()
def predict(model, dataset, batch):
    """{id: P(fake)} for a (non-training) dataset."""
    model.eval()
    out = {}
    for x, _, ids in tqdm(_loader(dataset, batch, False), desc="scoring", leave=False):
        with torch.autocast("cuda", enabled=(CFG.DEVICE == "cuda")):
            p = torch.sigmoid(model(x.to(CFG.DEVICE, non_blocking=True)).float())
        out.update(zip(ids, p.cpu().numpy().tolist()))
    return out


def auc_of(recs, preds):
    y = [r["label"] for r in recs]
    p = [preds[r["video_id"] + "|" + r["dataset"]] for r in recs]
    return float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan")


def train_branch(name, model, set_cls, param_groups, epochs, batch, freeze_epochs=0):
    train = all_records(("train",))
    train = [r for r in train if r["dataset"] not in CFG.TEST_ONLY_SETS]
    val = [r for r in all_records(("val",)) if r["dataset"] not in CFG.TEST_ONLY_SETS]
    if not train or len({r["label"] for r in train}) < 2:
        sys.exit(f"{name}: no training videos with both labels - run steps 1-4 first")
    w = mix_weights(train)
    print(f"\n=== {name} branch: {len(train)} training videos, {len(val)} validation videos ===")
    for d, m in describe_mix(train, w).items():
        print(f"  {d:<16} {sum(r['dataset'] == d for r in train):>5} videos | share of each epoch: real {m['real']:.3f}, "
              f"fake {m['fake']:.3f}")
    run = RUNNING / name
    run.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.AdamW(param_groups, weight_decay=CFG.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=(CFG.DEVICE == "cuda"))
    start, best, best_ep, hist = 1, -1.0, 0, []
    last = run / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=CFG.DEVICE, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start, best, best_ep, hist = ck["epoch"] + 1, ck["best"], ck["best_ep"], ck["hist"]
        print(f"  resuming from epoch {start} (best so far epoch {best_ep}, val AUC {best:.4f})")
    crit, ls = nn.BCEWithLogitsLoss(), CFG.LABEL_SMOOTHING
    loader = _loader(set_cls(train, True), batch, True, w, CFG.EPOCH_SAMPLES)
    val_set = set_cls(val, False, CFG.SELECT_ON_VARIANT)
    for ep in range(start, epochs + 1):
        t0 = time.time()
        frozen = ep <= freeze_epochs
        if hasattr(model, "set_backbone_trainable"):
            model.set_backbone_trainable(not frozen)
        model.train()
        if frozen and hasattr(model, "backbone"):
            model.backbone.eval()
        losses = []
        for x, y, _ in tqdm(loader, desc=f"{name} ep{ep}", leave=False):
            x, y = x.to(CFG.DEVICE, non_blocking=True), y.to(CFG.DEVICE)
            with torch.autocast("cuda", enabled=(CFG.DEVICE == "cuda")):
                loss = crit(model(x), y * (1 - ls) + 0.5 * ls)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.0)
            scaler.step(opt); scaler.update()
            losses.append(loss.item())
        sched.step()
        auc = auc_of(val, predict(model, val_set, batch)) if val else float("nan")
        improved = (not math.isnan(auc) and auc > best) or not (run / "best.pt").exists()
        if improved:
            best, best_ep = (auc if not math.isnan(auc) else best), ep
            torch.save({"state_dict": model.state_dict()}, run / "best.pt")
        hist.append({"epoch": ep, "loss": float(np.mean(losses)), "val_auc": auc})
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep, "best": best, "best_ep": best_ep, "hist": hist},
                   run / "last.tmp")
        (run / "last.tmp").replace(last)
        print(f"  [{name}] epoch {ep:02d}/{epochs} {'(CNN frozen) ' if frozen else ''}loss {np.mean(losses):.4f} | "
              f"val AUC [{CFG.SELECT_ON_VARIANT}] {auc:.4f}{'  <- best' if improved else ''} | "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
    model.load_state_dict(torch.load(run / "best.pt", map_location=CFG.DEVICE, weights_only=False)["state_dict"])
    (CFG.RESULTS / f"training_{name}.json").write_text(json.dumps(
        {"best_epoch": best_ep, "best_val_auc": best, "history": hist, "n_train": len(train), "n_val": len(val),
         "mix": describe_mix(train, w)}, indent=1))
    return model, best_ep, best


def score_all(name, model, set_cls, batch):
    """P(fake) of every val + test video, every version it has -> results/scores/<name>.json."""
    recs = all_records(("val", "test"))
    out = {}
    for v in SCORE_VERSIONS:
        sub = [r for r in recs if v in r["variants"]]
        if not sub:
            continue
        preds = predict(model, set_cls(sub, False, v), batch)
        for r in sub:
            out.setdefault(r["dataset"], {}).setdefault(r["video_id"], {})[v] = round(preds[r["video_id"] + "|" + r["dataset"]], 5)
    SCORES.mkdir(parents=True, exist_ok=True)
    (SCORES / f"{name}.json").write_text(json.dumps(out))
    print(f"  {name}: scored {sum(len(x) for x in out.values())} val/test videos -> {SCORES / (name + '.json')}")


def save_model(path, model, kind, extra):
    torch.save({"state_dict": model.state_dict(), "model_args": model.args, "kind": kind,
                "settings": plain_cfg(), **extra}, path)
    print(f"  saved {path}")


# ------------------------------------------------------------------ branches
def run_appearance(epochs):
    dim = None
    for r in all_records(("train",)):
        dim = int(np.load(CFG.FEATS / next(iter(r["variants"].values()))["clip"]).shape[1])
        break
    if dim is None:
        sys.exit("no appearance features - run step 4 first")
    model = AppearanceNet(in_dim=dim, hidden=CFG.APP_HIDDEN, traj=CFG.APP_TRAJECTORY,
                          frames=CFG.CLIP_FRAMES).to(CFG.DEVICE)
    model, ep, auc = train_branch("appearance", model, AppearanceSet,
                                  [{"params": model.parameters(), "lr": CFG.APP_LR}], epochs, CFG.APP_BATCH)
    save_model(CFG.CKPT / "appearance_model.pt", model, "appearance", {"best_epoch": ep, "val_auc": auc})
    score_all("appearance", model, AppearanceSet, CFG.APP_BATCH)


def run_motion(epochs):
    model = ResNetLSTM(hidden=CFG.LSTM_HIDDEN, layers=CFG.LSTM_LAYERS, bidirectional=CFG.BIDIRECTIONAL,
                       dropout=CFG.DROPOUT, pretrained=True).to(CFG.DEVICE)
    bb = list(model.backbone.parameters())
    rest = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    groups = [{"params": bb, "lr": CFG.MOTION_LR_BACKBONE}, {"params": rest, "lr": CFG.MOTION_LR_HEAD}]
    model, ep, auc = train_branch("motion", model, MotionSet, groups, epochs, CFG.MOTION_BATCH,
                                  CFG.MOTION_FREEZE_EPOCHS)
    save_model(CFG.CKPT / "motion_model.pt", model, "motion", {"best_epoch": ep, "val_auc": auc})
    score_all("motion", model, MotionSet, CFG.MOTION_BATCH)


def run_face():
    """v2's face model on the face crops of every val + test video (+ v1 on test videos, for comparison)."""
    from data import load_index, has_index
    from engine import load_ckpt, score_videos
    SCORES.mkdir(parents=True, exist_ok=True)
    for tag, ckpt, splits in (("face", "face_model_v2.pt", ("val", "test")), ("face_v1", "face_model_v1.pt", ("test",))):
        p = CFG.CKPT / ckpt
        if not p.exists():
            print(f"{tag}: {p.name} missing (run import_previous.py) - skipped")
            continue
        model, _ = load_ckpt(p)
        out = {}
        for ds in CFG.DATASETS:
            if not has_index(ds):
                continue
            recs = [r for r in load_index(ds) if r.get("split") in splits]
            for v in SCORE_VERSIONS:
                sub = [r for r in recs if v in r["variants"]]
                if not sub:
                    continue
                for row in score_videos(model, sub, v, desc=f"{tag} {ds} [{v}]"):
                    out.setdefault(ds, {}).setdefault(row["video_id"], {})[v] = round(row["p_fake"], 5)
        if tag == "face":                                   # DF26: v2's out-of-fold scores
            oof_dir = CFG.RESULTS / "v2_face_df26_out_of_fold"
            n = 0
            for v in SCORE_VERSIONS:
                f = oof_dir / f"oof_after_{v}.json"
                if f.exists():
                    for row in json.loads(f.read_text())["per_video"]:
                        out.setdefault("df26", {}).setdefault(row["video_id"], {})[v] = round(row["p_fake"], 5)
                        n += 1
            print(f"  DF26: {n} v2 out-of-fold scores used for the face branch" if n else
                  "  WARNING: v2's DF26 out-of-fold scores missing - DF26 face scores are in-sample (optimistic)")
        (SCORES / f"{tag}.json").write_text(json.dumps(out))
        print(f"  {tag}: scored {sum(len(x) for x in out.values())} videos -> {SCORES / (tag + '.json')}")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def backup_current(names):
    """Before retraining from scratch: copy today's models, fusion, scores, results and bot bundle to
    models/backup_<time>/ and results/backup_<time>/ so this version can be restored (just copy the files back)."""
    import shutil
    from datetime import datetime
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    mb, rb = CFG.CKPT / f"backup_{stamp}", CFG.RESULTS / f"backup_{stamp}"
    mb.mkdir(parents=True, exist_ok=True)
    rb.mkdir(parents=True, exist_ok=True)
    for f in list(CFG.CKPT.glob("*.pt")) + list(CFG.CKPT.glob("*.json")):
        shutil.copy2(f, mb / f.name)
    for f in ("REPORT_v3.md", "test_summary.csv", "test_per_video.csv", "fusion_validation.json", "roc_v1_v2_v3.png"):
        if (CFG.RESULTS / f).exists():
            shutil.copy2(CFG.RESULTS / f, rb / f)
    if SCORES.exists():
        shutil.copytree(SCORES, rb / "scores", dirs_exist_ok=True)
    bz = CFG.BOT_DIR / "deepguard_v3_bot.zip"
    if bz.exists():
        shutil.copy2(bz, mb / bz.name)
    for n in names:                                    # move the finished training runs aside -> start at epoch 1
        if (RUNNING / n).exists():
            (RUNNING / n).rename(RUNNING / f"{n}_before_{stamp}")
    print(f"backup of the current version: {mb} and {rb}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--branch", default="all", choices=["face", "appearance", "motion", "all"])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--fresh", action="store_true",
                    help="retrain from epoch 1 (after adding data); backs up the current models and results first")
    args = ap.parse_args()
    ensure_dirs()
    set_seed()
    if args.fresh:
        backup_current([b for b in ("appearance", "motion") if args.branch in (b, "all")])
    print(f"device: {CFG.DEVICE}")
    if args.branch in ("face", "all"):
        run_face()
    if args.branch in ("appearance", "all"):
        run_appearance(args.epochs or CFG.APP_EPOCHS)
    if args.branch in ("motion", "all"):
        run_motion(args.epochs or CFG.MOTION_EPOCHS)
    print("\nnext: step 6 (fusion + thresholds)")


if __name__ == "__main__":
    main()
