"""
data.py — face-crop index, person-grouped splits, clip dataset, augmentation
=============================================================================
Every split here is BY PERSON: all clips of one person (and all WhatsApp versions of
each clip) always land on the same side, so a test score never comes from recognising
a face the model trained on.
"""
import io
import json
import random
from typing import Dict, List

import numpy as np
from PIL import Image

from config import CFG

try:
    import torch
    from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
    from torchvision import transforms as T
except ImportError:                       # lets the split functions be used/tested without torch
    torch = None
    Dataset = object

VERSIONS = ("orig", "wa_sd", "wa_hd", "wa_fwd")


# ------------------------------------------------------------------ index
def load_index(ds: str) -> List[Dict]:
    p = CFG.CACHE / ds / "index.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run step 3 for '{ds}' (or --restore it)")
    recs = json.loads(p.read_text())["videos"]
    for r in recs:
        for v in r["variants"].values():
            v["path"] = str(CFG.CACHE / v["dir"].replace("\\", "/"))
    return recs


def has_index(ds: str) -> bool:
    return (CFG.CACHE / ds / "index.json").exists()


def hard_reals_file():
    return CFG.OUT / "hard_reals.json"


def training_reals():
    """Extra REAL videos for training: all of extra_real, plus the real_pool videos that hard-negative
    mining found the model wrongly calls fake. Returns (records, per-record weight).
    Mined videos (from either set) are drawn HARD_REAL_WEIGHT times more often."""
    hard = {}
    if hard_reals_file().exists():
        for h in json.loads(hard_reals_file().read_text()).get("videos", []):
            hard[(h["dataset"], h["video_id"])] = h["p_fake"]
    recs = []
    if has_index("extra_real"):
        recs += [dict(r, dataset="extra_real") for r in load_index("extra_real")]
    if has_index("real_pool") and hard:
        recs += [dict(r, dataset="real_pool") for r in load_index("real_pool")
                 if ("real_pool", r["video_id"]) in hard]
    w = [CFG.HARD_REAL_WEIGHT if (r["dataset"], r["video_id"]) in hard else 1.0 for r in recs]
    for r in recs:
        r["label"] = 0
    return recs, w


def training_swaps():
    """DFD + DeeperForensics videos of TRAINING actors (split by actor in step 1). Returns (records, weights).
    Each dataset's share grows with its size (capped at 300 videos, so a big one does not swamp a small one);
    inside a dataset, real and fake get half each only if both have at least 20 videos - otherwise every
    video counts the same (a handful of videos is never drawn hundreds of times)."""
    recs = []
    for ds in CFG.SWAP_SETS:
        if has_index(ds):
            recs += [dict(r, dataset=ds) for r in load_index(ds) if r.get("split") == "train"]
    if not recs:
        return [], []
    by_ds, cells = {}, {}
    for r in recs:
        by_ds.setdefault(r["dataset"], []).append(r)
        cells.setdefault((r["dataset"], r["label"]), []).append(r)
    ds_share = {d: min(len(v), 300) for d, v in by_ds.items()}
    tot = sum(ds_share.values())
    w = []
    for r in recs:
        d = r["dataset"]
        sizes = [len(cells.get((d, l), [])) for l in (0, 1)]
        if min(sizes) >= 20:
            w.append(ds_share[d] / tot * 0.5 / len(cells[(d, r["label"])]))
        else:
            w.append(ds_share[d] / tot / len(by_ds[d]))
    return recs, w


def swap_test(ds: str):
    """Test-actor videos of DFD / DeeperForensics (never trained on)."""
    return [r for r in load_index(ds) if r.get("split") == "test"]


def resolve_version(rec, version: str) -> str:
    """'wa_any' = whichever WhatsApp copy this video has (Celeb-DF gets one per video)."""
    if version == "wa_any":
        return next((v for v in ("wa_sd", "wa_hd") if v in rec["variants"]), "orig")
    return version if version in rec["variants"] else "orig"


def available_versions(recs) -> List[str]:
    """Versions to report, each covering EVERY record: orig, then wa_sd + wa_hd if all videos have both
    (wa_sd alone if only that), else wa_any if every video has at least one WhatsApp copy; plus wa_fwd
    (forwarded) when every video has it."""
    if not recs:
        return []
    out = ["orig"]
    has = lambda v: all(v in r["variants"] for r in recs)
    if has("wa_sd") and has("wa_hd"):
        out += ["wa_sd", "wa_hd"]
    elif has("wa_sd"):
        out += ["wa_sd"]
    elif all(("wa_sd" in r["variants"]) or ("wa_hd" in r["variants"]) for r in recs):
        out += ["wa_any"]
    if has("wa_fwd"):
        out += ["wa_fwd"]                                 # forwarded (encoded twice)
    return out


def select_version(recs) -> str:
    """Version used to pick the best epoch: the WhatsApp quality the bot will see, if available."""
    av = available_versions(recs)
    if CFG.SELECT_ON_VARIANT in av:
        return CFG.SELECT_ON_VARIANT
    return "wa_any" if "wa_any" in av else "orig"


# ------------------------------------------------------------------ grouped splitting
def _deal(groups: Dict[str, list], weights, rng) -> List[list]:
    """Deal whole groups into len(weights) parts so each part's VIDEO count tracks its weight.
    Groups are dealt by kind (real+fake / real only / fake only) so every part gets the same mix."""
    parts = [[] for _ in weights]
    target = [w / sum(weights) for w in weights]
    kinds = {}
    for g, rs in groups.items():
        kinds.setdefault(tuple(sorted({r["label"] for r in rs})), []).append(g)
    for kind in sorted(kinds):
        names = kinds[kind]
        rng.shuffle(names)
        names.sort(key=lambda g: -len(groups[g]))        # big groups first, then fill the gaps
        total = sum(len(groups[g]) for g in names) or 1
        filled = [0] * len(weights)
        for g in names:
            i = max(range(len(weights)), key=lambda k: target[k] - filled[k] / total)
            parts[i] += groups[g]
            filled[i] += len(groups[g])
    return parts


def _groups(recs) -> Dict[str, list]:
    out = {}
    for r in recs:
        out.setdefault(r["group"], []).append(r)
    return out


def celeb_ratio_split(recs, ratio, seed=CFG.SEED):
    """Celeb-DF minus its official test list, split train/val/internal-test by `ratio` (%), by person.
    Returns train, val, internal_test, official_test."""
    official = [r for r in recs if r["split"] == "test"]
    pool = [r for r in recs if r["split"] != "test"]
    train, val, internal = _deal(_groups(pool), list(ratio), random.Random(seed))
    return train, val, internal, official


def kfold_split(recs, k=CFG.N_FOLDS, inner_val=CFG.FT_INNER_VAL, seed=CFG.SEED):
    """Grouped k-fold BY PERSON (all clips of one person in one fold). For fold i:
    test = fold i; the other folds are split again by person into train and an inner validation
    slice (inner_val) that picks the best epoch. Returns a list of k (train, val, test)."""
    groups = _groups(recs)
    folds = _deal(groups, [1] * k, random.Random(seed))
    out = []
    for i in range(k):
        rest = [r for j, f in enumerate(folds) if j != i for r in f]
        train, val = _deal(_groups(rest), [1 - inner_val, inner_val], random.Random(seed + 1 + i))
        out.append((train, val, folds[i]))
    return out


# ------------------------------------------------------------------ augmentation
class RandomDownUp:
    """Shrink then enlarge back: lost detail of a low-resolution send."""
    def __init__(self, min_scale, p):
        self.min_scale, self.p = min_scale, p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        s = random.uniform(self.min_scale, 1.0)
        w, h = img.size
        return img.resize((max(16, int(w * s)), max(16, int(h * s))), Image.BILINEAR).resize((w, h), Image.BILINEAR)


class RandomJPEG:
    """Re-save at low JPEG quality: block artefacts like a re-encoded frame."""
    def __init__(self, qmin, qmax, p):
        self.qmin, self.qmax, self.p = qmin, qmax, p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=random.randint(self.qmin, self.qmax))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class RandomSensorNoise:
    """Grainy small-sensor / dim-room noise (per-pixel; slightly different on every frame, like a real sensor)."""
    def __init__(self, p):
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        sigma = random.uniform(3, 12)
        a = np.asarray(img).astype(np.float32)
        a += np.random.default_rng().normal(0, sigma, a.shape)
        return Image.fromarray(a.clip(0, 255).astype(np.uint8))


class RandomSharpen:
    """Phone cameras over-sharpen: haloes along edges."""
    def __init__(self, p):
        self.p = p

    def __call__(self, img):
        from PIL import ImageFilter
        if random.random() > self.p:
            return img
        return img.filter(ImageFilter.UnsharpMask(radius=random.uniform(1, 2.5),
                                                  percent=random.randint(80, 200), threshold=2))


class RandomSmooth:
    """'Beauty' skin smoothing of selfie cameras: an edge-preserving blur."""
    def __init__(self, p):
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        import cv2
        a = np.asarray(img)
        d, sc = random.choice([5, 7, 9]), random.uniform(30, 70)
        return Image.fromarray(cv2.bilateralFilter(np.ascontiguousarray(a), d, sc, sc))


class RandomLowLight:
    """Dim indoor footage: darker, flatter, a little noisier."""
    def __init__(self, p):
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        a = np.asarray(img).astype(np.float32) / 255.0
        a = a ** random.uniform(1.3, 2.0) * random.uniform(0.6, 0.9)
        a += np.random.default_rng().normal(0, random.uniform(0.01, 0.03), a.shape)
        return Image.fromarray((a.clip(0, 1) * 255).astype(np.uint8))


def build_transforms(train: bool):
    if not train:
        return T.Compose([T.Resize((CFG.FACE_SIZE, CFG.FACE_SIZE)), T.ToTensor(), T.Normalize(CFG.MEAN, CFG.STD)])
    aug = [T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2, 0.2, 0.02)]
    if CFG.COMPRESSION_AUG:
        aug += [RandomDownUp(CFG.AUG_MIN_SCALE, CFG.AUG_DOWNUP_P),
                RandomJPEG(CFG.AUG_JPEG_QMIN, CFG.AUG_JPEG_QMAX, CFG.AUG_JPEG_P)]
    if CFG.PHONE_AUG:
        aug += [RandomLowLight(CFG.AUG_DARK_P), RandomSmooth(CFG.AUG_SMOOTH_P),
                RandomSharpen(CFG.AUG_SHARPEN_P), RandomSensorNoise(CFG.AUG_NOISE_P)]
    aug += [T.RandomApply([T.GaussianBlur(3)], p=0.15),
            T.RandomResizedCrop(CFG.FACE_SIZE, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
            T.ToTensor(), T.Normalize(CFG.MEAN, CFG.STD)]
    return T.Compose(aug)


def frame_files(path: str):
    from pathlib import Path
    return sorted(Path(path).glob("*.jpg"))


# ------------------------------------------------------------------ dataset
class ClipDataset(Dataset):
    """One sample = SEQ_LEN consecutive face crops of one video, as (T,3,H,W), plus its label.
    Training: each draw picks one version of the video (orig / wa_sd / wa_hd / wa_fwd) at random,
    a random 16-frame window, and ONE random augmentation applied identically to all frames.
    Evaluation: a fixed version, centre window."""

    def __init__(self, recs, train: bool, version: str = "orig", clips_per_video: int = 1):
        self.recs, self.train, self.version, self.cpv = recs, train, version, clips_per_video
        self.tf = build_transforms(train)

    def __len__(self):
        return len(self.recs) * self.cpv

    def _pick_version(self, rec):
        if not self.train:
            return resolve_version(rec, self.version)
        vs = [v for v in rec["variants"] if CFG.TRAIN_VARIANT_WEIGHTS.get(v, 0) > 0]
        w = [CFG.TRAIN_VARIANT_WEIGHTS[v] for v in vs]
        return random.choices(vs, weights=w)[0]

    def __getitem__(self, i):
        rec = self.recs[i % len(self.recs)]
        files = frame_files(rec["variants"][self._pick_version(rec)]["path"])
        n, L = len(files), CFG.SEQ_LEN
        if n >= L:
            s = random.randint(0, n - L) if self.train else (n - L) // 2
            files = files[s:s + L]
        else:
            files = files + [files[-1]] * (L - n)
        seed = random.randint(0, 2 ** 31 - 1)
        clip = []
        for f in files:
            random.seed(seed)
            torch.manual_seed(seed)
            clip.append(self.tf(Image.open(f).convert("RGB")))
        random.seed()
        return torch.stack(clip), torch.tensor(float(rec["label"])), rec["video_id"]


def balanced_sampler(recs, n_samples):
    labels = np.array([r["label"] for r in recs])
    w = 1.0 / np.bincount(labels, minlength=2).clip(min=1)
    return WeightedRandomSampler(torch.as_tensor(w[labels], dtype=torch.double), n_samples, replacement=True)


def make_loader(recs, train: bool, batch: int, version="orig", clips_per_video=1, sample_weights=None,
                n_samples=None):
    ds = ClipDataset(recs, train, version, clips_per_video)
    sampler = None
    if train:
        n = n_samples or len(ds)
        if sample_weights is not None:     # custom mix (fine-tuning: DF26 vs replay share)
            sampler = WeightedRandomSampler(torch.as_tensor(np.tile(sample_weights, clips_per_video),
                                                            dtype=torch.double), n, replacement=True)
        else:
            sampler = balanced_sampler(recs * clips_per_video, n)
    return DataLoader(ds, batch_size=batch, sampler=sampler, shuffle=False, drop_last=train,
                      num_workers=CFG.NUM_WORKERS, pin_memory=(CFG.DEVICE == "cuda"),
                      persistent_workers=CFG.NUM_WORKERS > 0)
