"""
STEP 1 — bring raw videos to Colab and build a manifest per dataset (DeepGuard v3)
==================================================================================
For each dataset: copy/unpack My Drive/DeepGuard_v3/datasets/<folder> onto Colab's fast disk, then write
<WORK>/data/<dataset>_manifest.csv: one row per video with its label, the PERSON it shows, its SPLIT
(train / val / test, always by person: nobody is on two sides), generator, category (talking / full_body)
and whether it comes from a HELD-OUT generator (test only). A copy goes to results/manifests/.

    celeb           official test list = test; the rest by person 80/20 train/val, capped (config.py)
    df26            by person 70/15/15
    df26_unseen     test only (Veo / Kling / Grok / Wan 2.6)
    dfd, dforensics by actor: 10 fixed DFD test actors, 3 validation actors (swapsplit.py)
    ffpp            by FF++ video id 70/15/15; FaceShifter held out (test people only)
    synthforensics  same side as its FF++ / DFD source person; 2 generators held out
    ttdf            by TikTok source video; AnimateAnyone held out; no reals included -> test only
    extra_real      train | real_pool: val | real_check: val half + test half (by person)
    wa_real         your own WhatsApp videos: test only

Usage:
    python prepare_data.py --dataset all
    python prepare_data.py --dataset ffpp
"""
import argparse
import csv
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from config import CFG, ensure_dirs, cache_up_to_date, features_up_to_date, DATASET_FOLDERS
import splits_v3
import swapsplit

RAW_NAMES = dict(DATASET_FOLDERS)   # dataset key -> folder in My Drive/DeepGuard_v3/datasets/
_OLD_RAW_NAMES = {"celeb": "celebdf", "df26": "df26", "dfd": "dfd", "dforensics": "deeperforensics",
             "df26_unseen": "df26_unseen", "wa_real": "whatsapp_test",
             "extra_real": "extra_real", "real_pool": "real_pool", "real_check": "real_check"}
FIELDS = ["video_id", "path", "label", "dataset", "group", "split", "scenario", "generator", "category", "holdout"]
REAL_WORDS = ("real", "original", "pristine")
FAKE_WORDS = ("fake", "manipulated", "deepfake", "synthetic", "generated")


# ------------------------------------------------------------------ helpers
def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", s).strip("-")[:120]


def videos_under(root: Path):
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in CFG.VIDEO_EXTS
                  and not p.name.startswith("._"))


def manifest_path(ds: str) -> Path:
    return CFG.DATA / f"{ds}_manifest.csv"


def write_manifest(ds: str, rows):
    out = manifest_path(ds)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    keep = CFG.RESULTS / "manifests"
    keep.mkdir(parents=True, exist_ok=True)
    shutil.copy(out, keep / out.name)
    print(f"  manifest: {out}  ({len(rows)} videos; copy in {keep})")


def read_manifest(ds: str):
    p = manifest_path(ds)
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["label"] = int(r["label"])
    return rows


# ------------------------------------------------------------------ 1) bring raw data local
def find_source(ds: str):
    """Where a dataset's raw videos are: v2's own raw/ first, then v1's raw/ (read only), including the
    Celeb-DF pointer file v1's get_celebdf.py wrote. Returns (folder or None, archive or None)."""
    name = RAW_NAMES[ds]
    for root in (CFG.RAW, CFG.SOURCE_RAW):
        folder = root / name
        if folder.is_dir() and next((f for f in folder.rglob("*") if f.suffix.lower() in CFG.VIDEO_EXTS), None):
            return folder, None                     # (an empty folder, e.g. an unused own/, does not count)
        archive = next((root / f"{name}{e}" for e in (".zip", ".tar", ".tar.gz", ".tgz")
                        if (root / f"{name}{e}").exists()), None)
        if archive:
            return None, archive
    for ptr in (CFG.RAW / f"{name}.path", CFG.SOURCE_RAW / f"{name}.path",
                CFG.WORK / "downloads" / f"{name}.path", CFG.SOURCE_WORK_DOWNLOADS / f"{name}.path"):
        if ptr.exists():
            target = Path(ptr.read_text().strip())
            if target.is_dir():
                return target, None
            if target.is_file():
                return None, target
    return None, None


def find_all_sources(ds: str):
    """dfd / dforensics: every copy, v2's raw/ AND v1's raw/ (merged; the same file twice is used once)."""
    name = RAW_NAMES[ds]
    out = []
    for tag, root in (("v3", CFG.RAW), ("v1", CFG.SOURCE_RAW)):
        folder = root / name
        if folder.is_dir() and next((f for f in folder.rglob("*") if f.suffix.lower() in CFG.VIDEO_EXTS), None):
            out.append((tag, folder, None))
        for e in (".zip", ".tar", ".tar.gz", ".tgz"):
            if (root / f"{name}{e}").exists():
                out.append((f"{tag}_archive", None, root / f"{name}{e}"))
    return out


def bring_local_merged(ds: str) -> Path:
    dest = CFG.DATA / ds
    srcs = find_all_sources(ds)
    if not srcs:
        raise FileNotFoundError(f"nothing found for '{ds}': put it in {CFG.RAW / RAW_NAMES[ds]}/")
    dest.mkdir(parents=True, exist_ok=True)
    keep = {tag for tag, _, _ in srcs}
    for old in dest.iterdir():                      # a source that is gone from Drive is gone here too
        if old.is_dir() and old.name not in keep:
            shutil.rmtree(old)
    for tag, folder, archive in srcs:
        sub = dest / tag
        if folder:
            print(f"  {ds}: syncing {folder} -> {sub}")
            sub.mkdir(parents=True, exist_ok=True)
            if shutil.which("rsync"):
                subprocess.run(["rsync", "-a", "--delete", f"{folder}/", f"{sub}/"], check=True)
            else:
                shutil.rmtree(sub)
                shutil.copytree(folder, sub)
        else:
            marker = dest / f".{tag}.unpacked"
            stamp = f"{archive.name}:{archive.stat().st_size}:{int(archive.stat().st_mtime)}"
            if sub.exists() and marker.exists() and marker.read_text() == stamp:
                continue
            if sub.exists():
                shutil.rmtree(sub)
            sub.mkdir(parents=True)
            print(f"  {ds}: unpacking {archive} -> {sub}")
            shutil.unpack_archive(str(archive), str(sub))
            marker.write_text(stamp)
    return dest


def bring_local(ds: str) -> Path:
    """Copy the dataset's folder, or unpack its .zip|.tar, into WORK/data/<ds>/. Returns that folder."""
    if ds in CFG.SWAP_SETS:
        return bring_local_merged(ds)
    name = RAW_NAMES[ds]
    dest = CFG.DATA / ds
    folder, archive = find_source(ds)
    if folder or archive:
        print(f"  {ds}: source {folder or archive}")
    folder = folder or Path("/nonexistent")
    if folder.is_dir():
        # always re-sync, so files you fixed or removed on Drive are fixed/removed here too
        print(f"  {ds}: syncing folder {folder} -> {dest}")
        dest.mkdir(parents=True, exist_ok=True)
        if shutil.which("rsync"):
            subprocess.run(["rsync", "-a", "--delete", f"{folder}/", f"{dest}/"], check=True)
        else:
            shutil.rmtree(dest)
            shutil.copytree(folder, dest)
        return dest
    marker = CFG.DATA / f".{ds}.unpacked"
    stamp = f"{archive.name}:{archive.stat().st_size}:{int(archive.stat().st_mtime)}" if archive else ""
    if archive and dest.exists() and marker.exists() and marker.read_text() == stamp:
        print(f"  {ds}: {archive.name} already unpacked on local disk")
        return dest
    if dest.exists():
        shutil.rmtree(dest)                    # archive changed: unpack fresh
    dest.mkdir(parents=True, exist_ok=True)
    if archive:
        print(f"  {ds}: unpacking {archive.name} -> {dest}")
        if archive.suffix == ".zip" and shutil.which("unzip"):
            subprocess.run(["unzip", "-q", "-o", str(archive), "-d", str(dest)], check=True)
        elif archive.suffix in (".tar", ".gz", ".tgz") and shutil.which("tar"):
            subprocess.run(["tar", "-xf", str(archive), "-C", str(dest)], check=True)
        else:
            shutil.unpack_archive(str(archive), str(dest))
        marker.write_text(stamp)
        return dest
    dest.rmdir()
    raise FileNotFoundError(f"nothing found for '{ds}': put it in {CFG.RAW / name}/ (or {name}.zip)")


# ------------------------------------------------------------------ 2) manifests
def celeb_person(folder: str, stem: str) -> str:
    """Celeb-real/id7_0003 and Celeb-synthesis/id7_id2_0003 -> 'id7' (fake made on id7's video)."""
    if folder.lower().startswith("youtube"):
        return f"yt_{stem}"
    return stem.split("_")[0]


def build_celeb(root: Path):
    synth = next((d for d in root.rglob("Celeb-synthesis") if d.is_dir()), None)
    if synth is None:
        raise FileNotFoundError(f"no Celeb-synthesis folder under {root}")
    base = synth.parent
    test_list = base / "List_of_testing_videos.txt"
    official = set()
    if test_list.exists():
        for line in test_list.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) == 2:
                official.add(parts[1].replace("\\", "/"))
    else:
        print("  WARNING: List_of_testing_videos.txt not found - no official test split")
    rows = []
    for folder, label in (("Celeb-real", 0), ("YouTube-real", 0), ("Celeb-synthesis", 1)):
        for v in videos_under(base / folder):
            rel = f"{folder}/{v.name}"
            rows.append({"video_id": safe(f"{folder}__{v.stem}"), "path": str(v.relative_to(CFG.DATA)),
                         "label": label, "dataset": "celeb", "group": celeb_person(folder, v.stem),
                         "split": "test" if rel in official else "train", "scenario": folder, "generator": ""})
    n_real = sum(r["label"] == 0 for r in rows)
    print(f"  Celeb-DF: {len(rows)} videos ({n_real} real / {len(rows) - n_real} fake), "
          f"official test {sum(r['split'] == 'test' for r in rows)}, people {len({r['group'] for r in rows})}")
    return rows


def df26_person(stem: str) -> str:
    """DF26 names start with the source YouTube video id (11 chars), e.g. IGih4wNi_eA_18_131to358.
    Clips cut from the same source video show the same speaker, so that id is the person key."""
    m = re.match(r"^([A-Za-z0-9_-]{11})_\d+_", stem)
    return m.group(1) if m else stem


def df26_generator(folder_name: str):
    n = folder_name.lower().replace(" ", "_")
    if any(w in n for w in CFG.DF26_TEST_ONLY_WORDS):
        return "TEST_ONLY", ""
    mode = "i2v" if "i2v" in n else "t2v" if "t2v" in n else ""
    for key, words in CFG.DF26_TRAIN_GENERATORS.items():
        if any(w in n for w in words):
            return key, mode
    return None, mode


def build_df26(root: Path):
    rows, errors, skipped = [], [], []
    for v in videos_under(root):
        parts = [p for p in v.relative_to(root).parts[:-1]]
        low = [p.lower() for p in parts]
        sc = next((k for p in low for k, words in CFG.DF26_SCENARIOS.items() if any(w in p for w in words)), None)
        if not sc:
            skipped.append(f"{v.relative_to(root)} (no Direct/Official/Interview folder)")
            continue
        if any("fake" in p for p in low):
            label = 1
            i = next(i for i, p in enumerate(low) if "fake" in p)
            gen_dir = parts[i + 1] if i + 1 < len(parts) else ""
            gen, mode = df26_generator(gen_dir)
            if gen == "TEST_ONLY":
                errors.append(f"evaluation-only generator in training data: {v.relative_to(root)}")
                continue
            if gen is None:
                errors.append(f"fake video not inside a Hunyuan/LTX/Wan folder: {v.relative_to(root)}")
                continue
            gen_name = f"{gen}_{mode}" if mode else gen
        elif any("real" in p for p in low):
            label, gen_name = 0, ""
        else:
            skipped.append(f"{v.relative_to(root)} (not under REAL or FAKE)")
            continue
        tag = "fake" if label else "real"
        rows.append({"video_id": safe(f"{sc}_{tag}_{gen_name or 'real'}_{v.stem}"),
                     "path": str(v.relative_to(CFG.DATA)), "label": label, "dataset": "df26",
                     "group": df26_person(v.stem), "split": "", "scenario": sc, "generator": gen_name})

    # cap clips per person per label (keeps a few people from dominating)
    kept, dropped, per = [], [], defaultdict(int)
    for r in sorted(rows, key=lambda r: r["video_id"]):
        key = (r["group"], r["label"])
        if per[key] < CFG.DF26_MAX_PER_PERSON:
            per[key] += 1
            kept.append(r)
        else:
            dropped.append(r["video_id"])
    ids = Counter(r["video_id"] for r in kept)
    dup = [k for k, n in ids.items() if n > 1]
    if dup:
        errors.append(f"{len(dup)} duplicate file name(s) in the same folder type, e.g. {dup[:3]}")
    report_df26(kept, dropped, skipped, errors)
    return kept, errors


def report_df26(rows, dropped=(), skipped=(), errors=()):
    names = {"cas": "Direct (Casual)", "off": "Official Statement", "int": "Interview"}
    print(f"\n  DF26: {len(rows)} videos = {sum(r['label'] == 0 for r in rows)} real + "
          f"{sum(r['label'] == 1 for r in rows)} fake")
    print(f"  {'scenario':<22}{'real':>6}{'fake':>6}   fakes per generator")
    for sc, nm in names.items():
        rs = [r for r in rows if r["scenario"] == sc]
        g = Counter(r["generator"].split("_")[0] for r in rs if r["label"] == 1)
        print(f"  {nm:<22}{sum(r['label'] == 0 for r in rs):>6}{sum(r['label'] == 1 for r in rs):>6}   "
              + ", ".join(f"{k}={v}" for k, v in sorted(g.items())))
    people = {r["group"] for r in rows}
    both = {g for g in people if {r["label"] for r in rows if r["group"] == g} == {0, 1}}
    print(f"  people (source videos): {len(people)}, of which {len(both)} appear as both real and fake")
    if dropped:
        print(f"  capped at {CFG.DF26_MAX_PER_PERSON} clips per person per label: dropped {len(dropped)} "
              f"(e.g. {list(dropped)[:3]})")
    for s in list(skipped)[:10]:
        print(f"  SKIPPED  {s}")
    for e in errors:
        print(f"  ERROR    {e}")
    if rows:
        r0, f0 = sum(r["label"] == 0 for r in rows), sum(r["label"] == 1 for r in rows)
        if min(r0, f0) / max(r0, f0, 1) < 0.6:
            print(f"  WARNING  unbalanced ({r0} real vs {f0} fake): aim for roughly equal")
        if len(rows) < CFG.FT_MIN_VIDEOS:
            print(f"  WARNING  only {len(rows)} videos (minimum {CFG.FT_MIN_VIDEOS})")


def build_testset(ds: str, root: Path):
    rows, skipped = [], []
    for v in videos_under(root):
        parts = list(v.relative_to(root).parts[:-1])
        low = [p.lower() for p in parts]
        label = None
        if any(any(w in p for w in FAKE_WORDS) for p in low):
            label = 1
        elif any(any(w in p for w in REAL_WORDS) for p in low):
            label = 0
        elif re.match(r"^\d+_\d+__", v.name):         # DFD: 01_04__scene__ID.mp4 = fake
            label = 1
        elif re.match(r"^\d+__", v.name):             # DFD: 01__scene.mp4 = real
            label = 0
        if label is None:
            skipped.append(str(v.relative_to(root)))
            continue
        gen = ""
        if label == 1:
            i = next((i for i, p in enumerate(low) if any(w in p for w in FAKE_WORDS)), None)
            if i is not None and i + 1 < len(parts):
                gen = parts[i + 1]
        rows.append({"video_id": safe(f"{'fake' if label else 'real'}_{gen + '_' if gen else ''}{v.stem}"),
                     "path": str(v.relative_to(CFG.DATA)), "label": label, "dataset": ds,
                     "group": v.stem, "split": "test", "scenario": "", "generator": gen})
    print(f"  {ds}: {len(rows)} videos ({sum(r['label'] == 0 for r in rows)} real / "
          f"{sum(r['label'] == 1 for r in rows)} fake)" + (f", skipped {len(skipped)} with no real/fake label"
                                                             if skipped else ""))
    return rows


def build_swapset(ds: str, root: Path):
    """DFD / DeeperForensics: every video gets split 'train' or 'test' by ACTOR (swapsplit.py); videos that
    mix a training actor with a test actor are left out. Video ids are the same as the old test-only ones."""
    rows, skipped, unused, seen = [], [], 0, set()
    for v in videos_under(root):
        rel = v.relative_to(root)
        inner = "/".join(rel.parts[1:]) if len(rel.parts) > 1 else rel.name     # without the v1/ v2/ prefix
        label = swapsplit.label_from_name(inner)
        if label is None:
            skipped.append(str(rel))
            continue
        parts, low = list(rel.parts[1:-1]), [p.lower() for p in rel.parts[1:-1]]
        gen = ""
        if label == 1:
            i = next((i for i, p in enumerate(low) if any(w in p for w in FAKE_WORDS)), None)
            if i is not None and i + 1 < len(parts):
                gen = parts[i + 1]
        vid = safe(f"{'fake' if label else 'real'}_{gen + '_' if gen else ''}{v.stem}")
        if vid in seen:                                   # same video in v1's and v2's raw folder
            continue
        seen.add(vid)
        split, group = swapsplit.split_of(ds, inner, label)
        if split == "unused":
            unused += 1
            continue
        rows.append({"video_id": vid, "path": str(v.relative_to(CFG.DATA)), "label": label, "dataset": ds,
                     "group": group, "split": split, "scenario": rel.parts[0], "generator": gen or ds})
    kept, per, dropped = [], defaultdict(int), 0
    for r in sorted(rows, key=lambda r: (hash_key(r["video_id"]))):
        k = (r["group"], r["label"])
        if per[k] < CFG.SWAP_MAX_PER_GROUP:
            per[k] += 1
            kept.append(r)
        else:
            dropped += 1
    name = {"dfd": "DFD", "dforensics": "DeeperForensics"}[ds]
    print(f"  {name}: {len(kept)} videos used, split BY ACTOR:")
    for sp in ("train", "val", "test"):
        rs = [r for r in kept if r["split"] == sp]
        people = {p for r in rs for p in r["group"].split("+")}
        print(f"    {sp:<5} {sum(r['label'] == 0 for r in rs):>5} real / {sum(r['label'] == 1 for r in rs):>5} fake"
              f"   ({len(people)} people)" + {"train": "   -> training", "val": "   -> validation",
                                               "test": "   -> only ever tested on"}[sp])
    print(f"    left out: {unused} that mix people from different splits"
          + (f", {dropped} over {CFG.SWAP_MAX_PER_GROUP} per actor (pair)" if dropped else "")
          + (f", {len(skipped)} with no real/fake label (e.g. {skipped[0]})" if skipped else ""))
    tr = [r for r in kept if r["split"] == "train"]
    if tr and not any(r["label"] == 0 for r in tr):
        print(f"    NOTE: no {name} REAL videos of training actors - the model sees {name} only as fake. "
              f"Add real ones (see README) so it learns the face swap, not the {name} camera look.")
    return kept


def hash_key(s: str) -> str:
    import hashlib
    return hashlib.md5(s.encode()).hexdigest()


def build_realset(ds: str, root: Path):
    """Real-only sets (extra_real, real_pool, real_check). Every video is REAL.
    Person ("group") = the folder right under the source folder when there is one
    (e.g. raw/real_check/deepspeak/<person>/clip.mp4 or raw/extra_real/own/<person>/clip.mp4),
    otherwise the file name. real_check is split by person into 'calib' and 'test' halves."""
    import hashlib
    rows = []
    for v in videos_under(root):
        rel = v.relative_to(root).parts
        source = rel[0] if len(rel) > 1 else "own"
        person = f"{source}/{rel[1]}" if len(rel) > 2 else f"{source}/{v.stem}"
        split = "train"
        if ds == "real_check":
            h = int(hashlib.md5(person.encode()).hexdigest(), 16) % 1000 / 1000
            split = "calib" if h < CFG.REAL_CHECK_CALIB_SHARE else "test"
        rows.append({"video_id": safe(f"{source}__{'_'.join(rel[1:-1]) + '__' if len(rel) > 2 else ''}{v.stem}"),
                     "path": str(v.relative_to(CFG.DATA)), "label": 0, "dataset": ds, "group": person,
                     "split": split, "scenario": source, "generator": ""})
    ids = [r["video_id"] for r in rows]
    if len(ids) != len(set(ids)):
        seen = {}
        for r in rows:                                  # same file name twice: make the id unique
            k = r["video_id"]
            seen[k] = seen.get(k, 0) + 1
            if seen[k] > 1:
                r["video_id"] = f"{k}-{seen[k]}"
    by_src = {}
    for r in rows:
        by_src[r["scenario"]] = by_src.get(r["scenario"], 0) + 1
    extra = ""
    if ds == "real_check":
        extra = (f" | calibration half {sum(r['split'] == 'calib' for r in rows)}, "
                 f"test half {sum(r['split'] == 'test' for r in rows)} (split by person)")
    print(f"  {ds}: {len(rows)} real videos from {len({r['group'] for r in rows})} people "
          f"({', '.join(f'{k} {n}' for k, n in sorted(by_src.items()))}){extra}")
    return rows


# ------------------------------------------------------------------ v3: new datasets
def build_ffpp(root: Path):
    """FaceForensics++: <Method>/<a>_<b>.mp4 fakes and real/<id>.mp4 reals, split by person (splits_v3)."""
    rows, skipped = [], []
    holdout = {g.lower() for g in CFG.HOLDOUT_GENERATORS.get("ffpp", ())}
    for v in videos_under(root):
        sp = splits_v3.ffpp_split(v.name)
        if sp is None:
            skipped.append(v.name)
            continue
        split, group, label = sp
        method = "" if label == 0 else v.parent.name
        if split == "unused":
            continue
        ho = method.lower() in holdout
        if ho and split != "test":
            continue
        rows.append({"video_id": safe(f"{method or 'real'}__{v.stem}"), "path": str(v.relative_to(CFG.DATA)),
                     "label": label, "dataset": "ffpp", "group": group, "split": split, "scenario": "youtube",
                     "generator": method, "holdout": int(ho)})
    _report_split("FaceForensics++", rows, skipped)
    return rows


def build_synthforensics(root: Path):
    """SynthForensics: <T2V|I2V>/<generator>/<id>_<tag>_<mode>.mp4, all fake; person = its real FF++/DFD source."""
    rows = []
    holdout = {g.lower() for g in CFG.HOLDOUT_GENERATORS.get("synthforensics", ())}
    for v in videos_under(root):
        rel = v.relative_to(root).parts
        mode = next((p.upper() for p in rel if p.upper() in ("T2V", "I2V")), "")
        gen = v.parent.name
        split, group = splits_v3.sf_split(v.name)
        ho = gen.lower() in holdout
        if split == "unused" or (ho and split != "test"):
            continue
        rows.append({"video_id": safe(f"{mode}__{gen}__{v.stem}"), "path": str(v.relative_to(CFG.DATA)),
                     "label": 1, "dataset": "synthforensics", "group": group, "split": split,
                     "scenario": mode.lower(), "generator": f"{gen}_{mode.lower()}", "holdout": int(ho)})
    _report_split("SynthForensics (all fake; real side = FF++ / DFD originals)", rows)
    return rows


def build_ttdf(root: Path):
    """TT-DF: method folders (MagicDance / MagicAnimate / AnimateAnyone) = fake; real folders = real.
    Person = TikTok source video number(s). Without real videos TT-DF is TEST ONLY (see get_ttdf.py)."""
    rows, skipped = [], []
    holdout = {g.lower() for g in CFG.HOLDOUT_GENERATORS.get("ttdf", ())}
    for v in videos_under(root):
        rel = str(v.relative_to(root))
        method = splits_v3.ttdf_method(rel)
        label = 1 if method else (0 if swapsplit.label_from_name(rel) == 0 else None)
        if label is None:
            skipped.append(rel)
            continue
        split, group = splits_v3.ttdf_split(rel)
        ho = method in holdout
        if split == "unused" or (ho and split != "test"):
            continue
        sub = next((p for p in Path(rel).parts if p.lower() in ("match", "mismatch")), "")
        rows.append({"video_id": safe(f"{method or 'real'}__{sub}__{'_'.join(Path(rel).parts[-3:-1])}__{v.stem}"),
                     "path": str(v.relative_to(CFG.DATA)), "label": label, "dataset": "ttdf", "group": group,
                     "split": split, "scenario": sub.lower(), "generator": method, "holdout": int(ho)})
    if rows and not any(r["label"] == 0 for r in rows):
        for r in rows:
            r["split"] = "test"                       # fakes only: never train on them (would learn "dancing = fake")
        print("  TT-DF has no REAL videos -> all used as TEST only (full-body fakes)")
    kept, per = [], defaultdict(int)                  # cap: TTDF_MAX_PER_GROUP per method x subset x split
    for r in sorted(rows, key=lambda r: hash_key(r["video_id"])):
        k = (r["generator"], r["scenario"], r["split"], r["label"])
        if per[k] < CFG.TTDF_MAX_PER_GROUP:
            per[k] += 1
            kept.append(r)
    if len(kept) < len(rows):
        print(f"  TT-DF: using {len(kept)} of {len(rows)} videos (at most {CFG.TTDF_MAX_PER_GROUP} per method / subset / split)")
    rows = kept
    _report_split("TT-DF (full body)", rows, skipped)
    return rows


DEEPACTION_REAL = ("pexels",)


def build_deepaction(root: Path):
    """DeepAction: <model folder>/<action class>/<file>. Pexels = real, every other model folder = fake.
    Group = ACTION CLASS (all models and the real video of one action land on the same side of the split)."""
    rows, skipped = [], []
    holdout = {g.lower() for g in CFG.HOLDOUT_GENERATORS.get("deepaction", ())}
    for v in videos_under(root):
        parts = v.relative_to(root).parts
        if len(parts) < 2:
            skipped.append(str(v.relative_to(root)))
            continue
        model = parts[0]
        action = parts[1] if len(parts) > 2 else v.stem
        label = 0 if model.lower() in DEEPACTION_REAL else 1
        split = splits_v3.hash_split("deepaction", action.lower(), CFG.SPLIT_SHARES)
        ho = label == 1 and model.lower() in holdout
        if ho and split != "test":
            continue
        rows.append({"video_id": safe(f"{model}__{action}__{v.stem}"), "path": str(v.relative_to(CFG.DATA)),
                     "label": label, "dataset": "deepaction", "group": action.lower(), "split": split,
                     "scenario": "everyday", "generator": "" if label == 0 else model, "holdout": int(ho)})
    _report_split("DeepAction (everyday actions; groups = action classes)", rows, skipped)
    return rows


def _report_split(name, rows, skipped=()):
    from collections import Counter as C
    c = C((r["split"], r["label"]) for r in rows)
    people = {s: len({r["group"] for r in rows if r["split"] == s}) for s in ("train", "val", "test")}
    print(f"  {name}: {len(rows)} videos")
    for s in ("train", "val", "test"):
        print(f"    {s:<5} {c[(s, 0)]:>5} real / {c[(s, 1)]:>5} fake   ({people[s]} people)")
    ho = sum(int(r.get("holdout", 0)) for r in rows)
    if ho:
        print(f"    of which {ho} from HELD-OUT generators/methods (test only)")
    if skipped:
        print(f"    skipped {len(skipped)} with names not understood, e.g. {list(skipped)[:3]}")


def assign_splits(ds: str, rows):
    """v3: every video gets 'train' | 'val' | 'test' (by person / source), plus its category."""
    if ds == "celeb":
        pool = [r for r in rows if r["split"] != "test"]          # official test list stays test
        for r in pool:
            r["split"] = splits_v3.hash_split("celeb", r["group"], (0.8, 0.2, 0.0))
        rows = _cap_celeb(rows)
    elif ds == "df26":
        for r in rows:
            r["split"] = splits_v3.hash_split("df26", r["group"], CFG.SPLIT_SHARES)
    elif ds in CFG.TEST_ONLY_SETS:
        for r in rows:
            r["split"] = "test"
    elif ds == "extra_real":
        for r in rows:
            r["split"] = "train"
    elif ds == "real_pool":
        for r in rows:
            r["split"] = "val"
    elif ds == "real_check":
        for r in rows:
            r["split"] = {"calib": "val"}.get(r["split"], r["split"])
    for r in rows:
        r["category"] = "full_body" if ds == "ttdf" else "everyday" if ds == "deepaction" else "talking"
        r.setdefault("holdout", 0)
    return rows


def _cap_celeb(rows):
    """Celeb-DF has 6,000+ videos: v3 uses CELEB_TRAIN_MAX training + CELEB_VAL_MAX validation videos
    (half real, half fake, spread over people) and the whole official test list."""
    import random as _r
    rng = _r.Random(CFG.SEED)
    keep = [r for r in rows if r["split"] == "test"]
    for split, cap in (("train", CFG.CELEB_TRAIN_MAX), ("val", CFG.CELEB_VAL_MAX)):
        for label in (0, 1):
            pool = sorted([r for r in rows if r["split"] == split and r["label"] == label], key=lambda r: r["video_id"])
            rng.shuffle(pool)
            by, out = defaultdict(list), []
            for r in pool:
                by[r["group"]].append(r)
            while len(out) < cap // 2 and any(by.values()):       # round-robin over people
                for g in list(by):
                    if by[g] and len(out) < cap // 2:
                        out.append(by[g].pop())
            keep += out
    return keep


def prepare(ds: str, allow_errors: bool = False) -> bool:
    print(f"\n=== {ds} ===")
    root = bring_local(ds)
    if ds == "celeb":
        rows, errors = build_celeb(root), []
    elif ds == "df26":
        rows, errors = build_df26(root)
    elif ds in ("extra_real", "real_pool", "real_check"):
        rows, errors = build_realset(ds, root), []
    elif ds in CFG.SWAP_SETS:
        rows, errors = build_swapset(ds, root), []
    elif ds == "ffpp":
        rows, errors = build_ffpp(root), []
    elif ds == "synthforensics":
        rows, errors = build_synthforensics(root), []
    elif ds == "ttdf":
        rows, errors = build_ttdf(root), []
    elif ds == "deepaction":
        rows, errors = build_deepaction(root), []
    else:
        rows, errors = build_testset(ds, root), []
    if errors and not allow_errors:
        print("  Fix the ERROR lines (in your Drive upload), then run this step again. No manifest written.")
        return False
    rows = assign_splits(ds, rows)
    if ds not in ("ffpp", "synthforensics", "ttdf", "deepaction"):
        from collections import Counter as C
        c = C((r["split"], r["label"]) for r in rows)
        print("  v3 split: " + " | ".join(f"{s} {c[(s, 0)]} real / {c[(s, 1)]} fake" for s in ("train", "val", "test")
                                          if c[(s, 0)] + c[(s, 1)]))
    write_manifest(ds, rows)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help=" | ".join(DATASET_FOLDERS) + " | all")
    ap.add_argument("--report", action="store_true", help="only print the DF26 report from the saved manifest")
    ap.add_argument("--allow_errors", action="store_true")
    ap.add_argument("--force", action="store_true", help="with 'all': also redo datasets already extracted")
    args = ap.parse_args()
    ensure_dirs()
    if args.report:
        rows = read_manifest("df26")
        if rows is None:
            sys.exit("no DF26 manifest yet")
        report_df26(rows)
        return
    todo = list(RAW_NAMES) if args.dataset == "all" else [args.dataset]
    ok = True
    for ds in todo:
        if ds not in RAW_NAMES:
            sys.exit(f"unknown dataset {ds}")
        name = RAW_NAMES[ds]
        present = bool(find_all_sources(ds)) if ds in CFG.SWAP_SETS else any(find_source(ds))
        if args.dataset == "all" and cache_up_to_date(ds) and features_up_to_date(ds) and not args.force:
            print(f"\n=== {ds} === faces + features already made/restored, skipping (use --force to redo)")
            continue
        if args.dataset == "all" and not present and not (CFG.DATA / ds).exists():
            print(f"\n=== {ds} === not found (datasets/{name} in DeepGuard_v3), skipping")
            continue
        ok &= prepare(ds, args.allow_errors)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
