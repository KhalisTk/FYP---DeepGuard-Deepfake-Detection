"""
data_v3.py — feature records, the training mix, and datasets for the v3 MOTION and APPEARANCE branches
=========================================================================================================
Training mix (mix_weights): every training set gets a share of each epoch that grows with its size up to
SET_CAP videos (a huge set cannot swamp a small one); inside a set, real and fake get half each when both
have at least 20 videos (otherwise every video counts the same); finally the whole epoch is rebalanced to
50 % real / 50 % fake.
"""
import json
import random
from collections import defaultdict

import numpy as np

from config import CFG

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:                     # lets the record / weight helpers run without torch
    torch, Dataset = None, object


# ------------------------------------------------------------------ records
def load_features(ds: str):
    p = CFG.FEATS / ds / "index.json"
    if not p.exists():
        return []
    recs = json.loads(p.read_text())["videos"]
    for r in recs:
        r["dataset"] = ds
    return recs


def all_records(splits=("train", "val", "test"), datasets=None):
    out = []
    for ds in (datasets or CFG.DATASETS):
        out += [r for r in load_features(ds) if r.get("split") in splits]
    return out


def resolve(rec, version: str):
    """Version key present in rec['variants']: 'wa_any' = wa_sd, else wa_hd; missing -> 'orig'."""
    v = rec["variants"]
    if version == "wa_any":
        return next((x for x in ("wa_sd", "wa_hd") if x in v), "orig" if "orig" in v else next(iter(v)))
    return version if version in v else ("orig" if "orig" in v else next(iter(v)))


def mix_weights(recs, cap=None, min_class=20):
    """Sampling weight per record (sums to 1)."""
    cap = cap or CFG.SET_CAP
    by_ds, cells = defaultdict(list), defaultdict(list)
    for i, r in enumerate(recs):
        by_ds[r["dataset"]].append(i)
        cells[(r["dataset"], r["label"])].append(i)
    share = {d: min(len(ix), cap) for d, ix in by_ds.items()}
    tot = sum(share.values())
    w = np.zeros(len(recs))
    for d, ix in by_ds.items():
        sizes = [len(cells.get((d, l), [])) for l in (0, 1)]
        for i in ix:
            if min(sizes) >= min_class:
                w[i] = share[d] / tot * 0.5 / len(cells[(d, recs[i]["label"])])
            else:
                w[i] = share[d] / tot / len(ix)
    labels = np.array([r["label"] for r in recs])
    for l in (0, 1):                                    # whole epoch 50 % real / 50 % fake
        m = w[labels == l].sum()
        if m > 0 and (labels == 1 - l).any():
            w[labels == l] *= 0.5 / m
    return w / w.sum()


def describe_mix(recs, w):
    out = defaultdict(lambda: [0.0, 0.0])
    for r, x in zip(recs, w):
        out[r["dataset"]][r["label"]] += x
    return {d: {"real": round(v[0], 3), "fake": round(v[1], 3)} for d, v in sorted(out.items())}


def pick_version(rec, train: bool, version: str):
    if not train:
        return resolve(rec, version)
    vs = [v for v in rec["variants"] if CFG.TRAIN_VARIANT_WEIGHTS.get(v, 0) > 0]
    return random.choices(vs, weights=[CFG.TRAIN_VARIANT_WEIGHTS[v] for v in vs])[0]


# ------------------------------------------------------------------ datasets
class AppearanceSet(Dataset):
    """(16, D) CLIP embeddings of one version of a video."""

    def __init__(self, recs, train: bool, version="wa_any"):
        self.recs, self.train, self.version = recs, train, version

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        v = pick_version(r, self.train, self.version)
        x = torch.from_numpy(np.load(CFG.FEATS / r["variants"][v]["clip"]).astype(np.float32))
        if self.train:
            # noise shared by all frames + a little per frame: per-frame noise as large as 0.01 per number
            # (about 0.23 in length) would swamp the frame-to-frame steps (~0.1-0.3) the model reads
            x = x + CFG.APP_NOISE_SHARED * torch.randn(1, x.shape[1]) + CFG.APP_NOISE_FRAME * torch.randn_like(x)
            if random.random() < 0.3:                      # drop a frame now and then (repeat its neighbour)
                k = random.randrange(1, len(x))
                x[k] = x[k - 1]
        return x, torch.tensor(float(r["label"])), r["video_id"] + "|" + r["dataset"]


class MotionSet(Dataset):
    """(15, 3, S, S) optical-flow images of one version of a video, ImageNet-normalised."""

    def __init__(self, recs, train: bool, version="wa_any"):
        from features import strip_decode
        self.decode = strip_decode
        self.recs, self.train, self.version = recs, train, version
        self.mean = torch.tensor(CFG.MEAN).view(1, 3, 1, 1)
        self.std = torch.tensor(CFG.STD).view(1, 3, 1, 1)

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        v = pick_version(r, self.train, self.version)
        imgs = np.stack(self.decode((CFG.FEATS / r["variants"][v]["flow"]).read_bytes(), CFG.CROP_SIZE))
        if self.train and random.random() < 0.5:        # mirror: flip left-right AND reverse horizontal motion
            imgs = imgs[:, :, ::-1].copy()
            imgs[..., 0] = 255 - imgs[..., 0]
        x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float().div(255)
        return (x - self.mean) / self.std, torch.tensor(float(r["label"])), r["video_id"] + "|" + r["dataset"]
