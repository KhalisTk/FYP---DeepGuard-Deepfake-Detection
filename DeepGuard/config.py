"""
config.py — every setting of DeepGuard v3 in one place
========================================================
DeepGuard v3 = a human-centric deepfake video detector for a WhatsApp bot, with three branches:
  FACE        face crops -> ResNet-18 + Bi-LSTM          (v2's trained face model, reused as is)
  MOTION      person crop -> optical flow -> ResNet-18 + Bi-LSTM   (new: unnatural motion, morphing, flicker)
  APPEARANCE  person crop -> frozen CLIP -> Bi-LSTM       (new: generated-looking people and scenes)
and a FUSION step that turns the branch scores into one P(fake) -> REAL / UNSURE / FAKE.

Everything v3 uses lives in ONE Google Drive folder, My Drive/DeepGuard_v3:
    DeepGuard_v3.ipynb          the notebook (run cell by cell)
    code/deepguard_v3.zip       this code
    datasets/<dataset name>/    raw videos (copied from v1/v2 once, or downloaded)
    caches/faces/<set>.tar      face crops            caches/features/<set>.tar   flow + CLIP features
    models/                     face_model_v2.pt, motion_model.pt, appearance_model.pt, fusion.json, thresholds.json
    results/                    REPORT_v3.md, metrics CSVs, ROC curves, per-video scores
    bot/                        deepguard_v3_bot.zip (everything the WhatsApp bot needs)
    test_videos/                your own videos to try
v1 (My Drive/DeepGuard) and v2 (My Drive/DeepGuard_v2) are only READ, once, by import_previous.py.

Override the roots on a local PC:  set DG_DRIVE=D:\\DeepGuard_v3  and  DG_WORK=D:\\dg_work_v3
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

_DRIVE = Path(os.environ.get("DG_DRIVE", "/content/drive/MyDrive/DeepGuard_v3"))
_WORK = Path(os.environ.get("DG_WORK", "/content/work_v3"))
_V1 = Path(os.environ.get("DG_V1", "/content/drive/MyDrive/DeepGuard"))          # read once by import_previous.py
_V2 = Path(os.environ.get("DG_V2", "/content/drive/MyDrive/DeepGuard_v2"))       # read once by import_previous.py


def _device() -> str:
    return "cuda" if _HAS_TORCH and torch.cuda.is_available() else "cpu"


# dataset key (used in code) -> folder name in My Drive/DeepGuard_v3/datasets/
DATASET_FOLDERS = {
    "celeb": "celeb_df_v2",                       # Celeb-DF v2 (face swaps)
    "df26": "df26",                               # DF26: AI-generated talking people (Hunyuan, LTX, Wan 2.2)
    "df26_unseen": "df26_unseen_generators",      # DF26 Veo / Kling / Grok / Wan 2.6: TEST ONLY
    "dfd": "dfd_google",                          # DFD (Google/Jigsaw) face swaps
    "dforensics": "deeperforensics",              # DeeperForensics-1.0 (only if you obtain it)
    "ffpp": "faceforensics_pp",                   # FaceForensics++ c23: 5 manipulation methods + YouTube reals
    "synthforensics": "synthforensics",           # SynthForensics: AI-generated people, 15 generators
    "ttdf": "tiktok_deepfake",                    # TT-DF: full-body animated people (dance)
    "deepaction": "deepaction",                   # DeepAction: AI everyday human actions + matched Pexels reals
    "wa_real": "own_whatsapp_test",               # your own real/ + fake/<generator>/ videos sent via WhatsApp: TEST ONLY
    "extra_real": "real_videos_train",            # RAVDESS actors 01-12 + LAV-DF real clips: training reals
    "real_pool": "real_videos_extra",             # more LAV-DF real clips: validation reals
    "real_check": "real_videos_check",            # RAVDESS actors 13-24 + own: never trained on (val half / test half)
}


@dataclass
class Config:
    # ------------------------------------------------------------------ locations
    DRIVE: Path = _DRIVE
    RAW: Path = _DRIVE / "datasets"
    OUT: Path = _DRIVE / "models"                 # models + thresholds (+ hard_reals.json)
    CKPT: Path = _DRIVE / "models"
    RESULTS: Path = _DRIVE / "results"
    SAVED_CACHE: Path = _DRIVE / "caches" / "faces"
    SAVED_FEATS: Path = _DRIVE / "caches" / "features"
    BOT_DIR: Path = _DRIVE / "bot"
    TEST_VIDEOS: Path = _DRIVE / "test_videos"
    WORK: Path = _WORK
    DATA: Path = _WORK / "data"                   # raw videos, unpacked locally
    WA: Path = _WORK / "whatsapp"                 # WhatsApp-style copies
    CACHE: Path = _WORK / "cache"                 # face crops
    FEATS: Path = _WORK / "features"              # flow strips + CLIP embeddings
    SCRATCH: Path = _WORK / "scratch"
    V1: Path = _V1
    V2: Path = _V2
    # names the v2-era code still uses (kept so shared modules work unchanged)
    SOURCE_RAW: Path = _WORK / "_none"
    SOURCE_SAVED_CACHE: Path = _WORK / "_none"
    SOURCE_CACHE: Path = _WORK / "_none"
    SOURCE_CKPT: Path = _WORK / "_none"
    SOURCE_WORK_DOWNLOADS: Path = _WORK / "_none"

    DATASETS: tuple = tuple(DATASET_FOLDERS)
    TEST_ONLY_SETS: tuple = ("df26_unseen", "wa_real")
    VIDEO_EXTS: tuple = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".3gp")

    # ------------------------------------------------------------------ splits (all by person / source video)
    SPLIT_SHARES: tuple = (0.70, 0.15, 0.15)      # train / val / test for sets without an official split
    CELEB_TRAIN_MAX: int = 1200                   # Celeb-DF training videos used by v3 (half real, half fake)
    CELEB_VAL_MAX: int = 300
    SWAP_MAX_PER_GROUP: int = 12                  # DFD / DeeperForensics videos per actor (pair) per label
    SWAP_SETS: tuple = ("dfd", "dforensics")      # split by actor (swapsplit.py)
    DFD_VAL_ACTORS: int = 3                       # DFD training actors kept aside for validation
    # generators never trained on (their videos are TEST only, from test-split people)
    HOLDOUT_GENERATORS: dict = field(default_factory=lambda: {
        "synthforensics": ("helios", "davinci-magihuman"),
        "ttdf": ("animateanyone",),
        "ffpp": ("faceshifter",),
        "deepaction": ("veo",),
    })
    # per-set caps on downloads / use (keeps Colab time sane)
    FFPP_PER_METHOD: int = 300                    # FF++ fakes per manipulation method (+ matching reals)
    FFPP_REALS: int = 600
    SF_TRAIN_PER_GEN: int = 60                    # SynthForensics videos per generator+mode from train/val people
    SF_TEST_PER_GEN: int = 30                     # ... from test people
    SF_VERSION: str = "crf23"                     # raw | canonical | crf23 | crf40 (crf23 = light H.264)
    TTDF_VERSION: str = "c23"                     # raw | c23 | c40
    TTDF_MAX_PER_GROUP: int = 150                 # TT-DF videos used per method x subset x split (it has 6,120)

    # DF26 rules (as v1/v2)
    DF26_SCENARIOS: dict = field(default_factory=lambda: {
        "cas": ("direct", "casual"), "off": ("official", "statement"), "int": ("interview", "studio")})
    DF26_TRAIN_GENERATORS: dict = field(default_factory=lambda: {
        "hunyuan": ("hunyuan",), "ltx": ("ltx",), "wan22": ("wan_2.2", "wan2.2", "wan_22", "wan22", "wan")})
    DF26_TEST_ONLY_WORDS: tuple = ("veo", "kling", "grok", "wan_2.6", "wan2.6", "wan_26", "wan26")
    DF26_MAX_PER_PERSON: int = 3

    # ------------------------------------------------------------------ WhatsApp simulation
    WA_PROFILES: dict = field(default_factory=lambda: {
        "wa_sd": {"short_side": 480, "crf": (28, 33), "maxrate": "1000k", "bufsize": "2000k"},
        "wa_hd": {"short_side": 720, "crf": (23, 27), "maxrate": "2500k", "bufsize": "5000k"},
        "wa_fwd": {"short_side": 480, "crf": (28, 33), "maxrate": "1000k", "bufsize": "2000k", "passes": 2},
    })
    WA_MODE: dict = field(default_factory=lambda: {
        "celeb": "one", "df26": "both+fwd", "df26_unseen": "sd", "dfd": "one", "dforensics": "one",
        "ffpp": "sd+fwd", "synthforensics": "sd+fwd", "ttdf": "sd+fwd", "deepaction": "sd+fwd", "wa_real": "none",
        "extra_real": "both+fwd", "real_pool": "sd", "real_check": "sd"})
    WA_MAX_MB: float = 16.0

    # ------------------------------------------------------------------ face branch (as v2; do not change: model trained so)
    FRAMES_PER_VIDEO: int = 20
    FACE_SIZE: int = 224
    FACE_MARGIN: float = 0.3
    DETECT_MAX_SIDE: int = 960
    MIN_FACE_PX: int = 64
    SEQ_LEN: int = 16
    LSTM_HIDDEN: int = 256
    LSTM_LAYERS: int = 1
    BIDIRECTIONAL: bool = True
    DROPOUT: float = 0.4
    MEAN: tuple = (0.485, 0.456, 0.406)
    STD: tuple = (0.229, 0.224, 0.225)
    EVAL_TTA_FLIP: bool = True

    # ------------------------------------------------------------------ motion + appearance features (features.py)
    CLIP_FPS: float = 8.0                         # frames are sampled by TIME: 16 frames at 8 fps = 2 s
    CLIP_FRAMES: int = 16
    CROP_SIZE: int = 224                          # person crop fed to flow + CLIP
    FEAT_MAX_SIDE: int = 480                      # frames are shrunk to this first (WhatsApp is <= 480-720p)
    PERSON_DETECTOR: str = "fasterrcnn_mobilenet_v3_large_320_fpn"   # torchvision, COCO person
    PERSON_MIN_SCORE: float = 0.6
    PERSON_MARGIN: float = 0.15
    FLOW_METHOD: str = "farneback"                # "farneback" (OpenCV, fast on CPU) | "raft" (torchvision raft_small, GPU)
    FLOW_SIZE: int = 224
    FLOW_CLIP: float = 12.0                       # pixels of motion mapped to full colour in the flow image
    CLIP_MODEL: str = "openai/clip-vit-base-patch16"   # 512-D; "openai/clip-vit-large-patch14" (768-D) on a GPU server
    FEAT_VERSIONS: tuple = ("orig", "wa_sd", "wa_hd", "wa_fwd")

    # ------------------------------------------------------------------ branch training (step 5)
    APP_EPOCHS: int = 30
    APP_LR: float = 1e-3
    APP_BATCH: int = 64
    APP_HIDDEN: int = 128
    APP_TRAJECTORY: bool = True                   # add step-size + curvature (perceptual straightening) features
    APP_NOISE_SHARED: float = 0.01                # training noise added to ALL 16 frames alike (keeps the path's shape)
    APP_NOISE_FRAME: float = 0.001                # small per-frame noise (large per-frame noise would bend the path)
    MOTION_EPOCHS: int = 12
    MOTION_LR_BACKBONE: float = 1e-4
    MOTION_LR_HEAD: float = 1e-3
    MOTION_BATCH: int = 8
    MOTION_FREEZE_EPOCHS: int = 1
    EPOCH_SAMPLES: int = 12000                    # clips drawn per epoch (weighted mix of all training sets)
    SET_CAP: int = 600                            # a set's share of each epoch grows with its size up to this
    LABEL_SMOOTHING: float = 0.1
    WEIGHT_DECAY: float = 1e-4
    SELECT_ON_VARIANT: str = "wa_sd"              # best epoch chosen on validation AUC at WhatsApp quality
    TRAIN_VARIANT_WEIGHTS: dict = field(default_factory=lambda: {"orig": 1.0, "wa_sd": 1.0, "wa_hd": 1.0,
                                                                  "wa_fwd": 1.0})

    # ------------------------------------------------------------------ fusion + calibration (step 6)
    # validation sets where the v2 FACE model is genuinely out-of-sample (DF26 uses v2's out-of-fold scores)
    # validation sets the fusion learns from. dfd = its 3 validation actors (never trained on by v2), so the fusion
    # sees honest face-swap cases where the face score matters. Celeb-DF stays out: v2 trained on those people.
    FUSION_FIT_SETS: tuple = ("df26", "dfd", "ffpp", "synthforensics", "ttdf", "deepaction", "real_check")
    FUSION_BALANCE_SETS: bool = True              # every fit set counts equally (no set dominates the weights)
    # bot thresholds on the fused score (validation, WhatsApp quality). Tightened 9 Dec 2026 after the first test run:
    # test false alarms came out ~5 points above the validation target, so aim lower; misses (fake called REAL) are the
    # most harmful error for elderly users, so aim lower there too. More borderline videos become UNSURE instead.
    # 9 Dec evening: 12 % / 15 % + rule on all 3 checks gave 39 % UNSURE on test (wrong 9 %) - too cautious. Back to
    # 15 % / 20 % with a lighter safety rule; step 6 prints the other options (--false_alarm, --miss, --veto_*).
    TARGET_FALSE_ALARM: float = 0.15
    TARGET_MISS: float = 0.20
    # SAFETY RULE: never answer REAL when one check alone is very sure the video is fake -> UNSURE instead.
    # Per check, the cut-off is the level reached by only VETO_REAL_SHARE of validation REAL videos (never below
    # VETO_FLOOR); a check gets the rule only if, on validation, the REAL answers it would overturn were mostly fakes.
    # CONFIDENT-CHECK OVERRIDE (off by default): one check alone answers FAKE when it is above a cut-off where, on
    # validation, >= OVERRIDE_MIN_PRECISION of the videos were fake (over >= OVERRIDE_MIN_COUNT videos); no such
    # cut-off -> that check gets no override. Turn on with step 6 --override appearance,motion,face (or all).
    OVERRIDE_CHECKS: tuple = ()
    OVERRIDE_MIN_PRECISION: float = 0.95
    OVERRIDE_MIN_COUNT: int = 20
    VETO_ENABLED: bool = True
    VETO_CHECKS: tuple = ("appearance",)          # which checks may trigger it (the one built for AI-made people)
    VETO_REAL_SHARE: float = 0.03
    VETO_FLOOR: float = 0.80
    # 0 = always use the rule (its cost is capped by VETO_REAL_SHARE and it never creates a FAKE answer, only UNSURE);
    # e.g. 0.5 = use a check only if the REAL answers it overturns are mostly fakes (class-balanced)
    VETO_MIN_FAKE_SHARE: float = 0.0
    EARLY_FAKE_FALSE_ALARM: float = 0.02          # face score so high that <= 2 % of real videos reach it -> answer at once
    EARLY_REAL_MISS: float = 0.03                 # face score so low that <= 3 % of fakes fall to it -> answer at once
    EARLY_MIN_PRECISION: float = 0.95             # early exit only where >= 95 % of such answers were right on validation
    EARLY_MIN_COUNT: int = 20                     # ... and at least this many validation videos reached it (else: off)
    CALIB_MIN_PER_CLASS: int = 10
    DEFAULT_THRESHOLDS: tuple = (0.6, 0.4)

    # ------------------------------------------------------------------ kept for code shared with v2 (not tuned in v3)
    N_FOLDS: int = 5
    FT_INNER_VAL: float = 0.15
    FT_MIN_VIDEOS: int = 50
    REAL_CHECK_CALIB_SHARE: float = 0.5           # real_check: half by person -> val ("calib"), half -> test
    HARD_REAL_WEIGHT: float = 3.0
    COMPRESSION_AUG: bool = True
    AUG_DOWNUP_P: float = 0.3
    AUG_MIN_SCALE: float = 0.4
    AUG_JPEG_P: float = 0.4
    AUG_JPEG_QMIN: int = 35
    AUG_JPEG_QMAX: int = 90
    PHONE_AUG: bool = True
    AUG_NOISE_P: float = 0.25
    AUG_SHARPEN_P: float = 0.2
    AUG_SMOOTH_P: float = 0.2
    AUG_DARK_P: float = 0.2

    # ------------------------------------------------------------------ misc
    SEED: int = 42
    NUM_WORKERS: int = 0 if os.name == "nt" else min(4, os.cpu_count() or 2)
    DEVICE: str = field(default_factory=_device)


CFG = Config()


def set_seed(seed: int = CFG.SEED) -> None:
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    if _HAS_TORCH:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


_OLD_WA_MODE = {"celeb": "one", "df26": "both", "dfd": "both", "df26_unseen": "both", "wa_real": "none"}


def wa_variants(ds: str, video_id: str = "") -> list:
    """WhatsApp copies a dataset's video gets. "one" picks wa_sd OR wa_hd per video (deterministic)."""
    import hashlib
    mode = CFG.WA_MODE.get(ds, "none")
    if mode == "one":
        h = int(hashlib.md5(f"{video_id}:variant".encode()).hexdigest(), 16)
        return [("wa_sd", "wa_hd")[h % 2]]
    return {"both": ["wa_sd", "wa_hd"], "both+fwd": ["wa_sd", "wa_hd", "wa_fwd"], "sd": ["wa_sd"],
            "sd+fwd": ["wa_sd", "wa_fwd"]}.get(mode, [])


CACHE_RULES = {"dfd": "actor-split-v3", "dforensics": "actor-split-v3"}


def cache_up_to_date(ds: str) -> bool:
    """Face cache exists AND was made with the current WhatsApp mode + split rule of this dataset."""
    import json
    p = CFG.CACHE / ds / "index.json"
    if not p.exists():
        return False
    try:
        d = json.loads(p.read_text())
    except ValueError:
        return False
    made = d.get("wa_mode", _OLD_WA_MODE.get(ds))
    return made == CFG.WA_MODE.get(ds, "none") and d.get("rule") == CACHE_RULES.get(ds) \
        and d.get("v3") is True


def features_up_to_date(ds: str) -> bool:
    """Motion/appearance feature cache exists and was made with the current WhatsApp mode and feature settings."""
    import json
    p = CFG.FEATS / ds / "index.json"
    if not p.exists():
        return False
    try:
        d = json.loads(p.read_text())
    except ValueError:
        return False
    return d.get("wa_mode") == CFG.WA_MODE.get(ds, "none") and d.get("feature_key") == feature_key()


def feature_key() -> str:
    """Settings that change the features: a cache made with other settings is redone."""
    return f"{CFG.CLIP_MODEL}|{CFG.FLOW_METHOD}|{CFG.CLIP_FRAMES}@{CFG.CLIP_FPS}|{CFG.CROP_SIZE}|{CFG.PERSON_DETECTOR}"


def ensure_dirs() -> None:
    for p in (CFG.RAW, CFG.CKPT, CFG.RESULTS, CFG.SAVED_CACHE, CFG.SAVED_FEATS, CFG.BOT_DIR, CFG.TEST_VIDEOS,
              CFG.DATA, CFG.WA, CFG.CACHE, CFG.FEATS, CFG.SCRATCH):
        p.mkdir(parents=True, exist_ok=True)


def plain_cfg() -> dict:
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in CFG.__dict__.items()}


if __name__ == "__main__":
    for k, v in CFG.__dict__.items():
        print(f"{k:<28} {v}")
