"""
splits_v3.py — who is in a video and which split it belongs to, for the datasets new in v3
============================================================================================
One rule everywhere: a PERSON (or source video) is on exactly one side - train, val or test - fixed by a
hash of their id, so adding videos later never moves anyone. A fake that shows two people on different
sides is 'unused'. Videos of HELD-OUT generators are kept only when their person is on the test side,
so "unseen generator" results also come from unseen people.

  FaceForensics++   000.mp4 (YouTube original, person 000)   000_003.mp4 (000's video, 003's face)
  SynthForensics    <ID>_<generator>_<t2v|i2v>.mp4; <ID> = an FF++ id (000-999) -> same side as that FF++ video,
                    or a DFD file name (01__talking...) -> the DFD actor's side (swapsplit.py)
  TT-DF             person = the TikTok source video number in the name/path (see ttdf_person)
  anything else     hash of the given key
"""
import hashlib
import re

import swapsplit


def _h(salt: str, key: str) -> float:
    return int(hashlib.md5(f"{salt}:{key}".encode()).hexdigest(), 16) % 10000 / 10000


def hash_split(salt: str, key: str, shares=(0.70, 0.15, 0.15)) -> str:
    h = _h(salt, key)
    return "train" if h < shares[0] else "val" if h < shares[0] + shares[1] else "test"


def combine(sides):
    sides = set(sides)
    return sides.pop() if len(sides) == 1 else "unused"


# ------------------------------------------------------------------ FaceForensics++
FFPP_REAL = re.compile(r"^(\d{3})\.mp4$", re.I)
FFPP_FAKE = re.compile(r"^(\d{3})_(\d{3})\.mp4$", re.I)


def ffpp_side(fid: str) -> str:
    return hash_split("ffpp", fid)


def ffpp_split(name: str):
    """(split, group, label) for an FF++ file name, or None if it is not an FF++ video name."""
    m = FFPP_FAKE.match(name)
    if m:
        a, b = m.groups()
        return combine([ffpp_side(a), ffpp_side(b)]), f"ff{a}+ff{b}", 1
    m = FFPP_REAL.match(name)
    if m:
        return ffpp_side(m.group(1)), f"ff{m.group(1)}", 0
    return None


# ------------------------------------------------------------------ SynthForensics
SF_NAME = re.compile(r"^(?P<id>.+?)_(?P<tag>[A-Za-z][A-Za-z0-9.\-]*(?:_[0-9][A-Za-z0-9.\-]*)?)_(?P<mode>t2v|i2v)\.mp4$",
                     re.I)


def sf_source(name: str):
    """('ffpp', '071') or ('dfd', '01__talking_angry_couch') or (None, stem) for a SynthForensics file name."""
    m = re.match(r"^(\d{3})_", name)
    if m:
        return "ffpp", m.group(1)
    m = re.match(r"^(\d{1,2}__.+?)_[^_]+(?:_[0-9][^_]*)?_(?:t2v|i2v)\.mp4$", name, re.I)
    if m:
        return "dfd", m.group(1)
    return None, name.rsplit(".", 1)[0]


def sf_split(name: str):
    """(split, group) for a SynthForensics video: the same side as its real source person."""
    kind, key = sf_source(name)
    if kind == "ffpp":
        return ffpp_side(key), f"ff{key}"
    if kind == "dfd":
        split, group = swapsplit.split_of("dfd", key + ".mp4", 0)
        return split, group
    return hash_split("synthforensics", key), f"sf:{key}"


# ------------------------------------------------------------------ TT-DF
TTDF_METHODS = {"magicdance": ("magicdance", "magic_dance", "md"), "magicanimate": ("magicanimate", "magic_animate", "ma"),
                "animateanyone": ("animateanyone", "animate_anyone", "aa")}


def ttdf_method(rel_path: str) -> str:
    """Animation method from the folder / file names ('' for real videos or unknown)."""
    parts = [p.lower() for p in rel_path.replace("\\", "/").split("/")]
    for key, words in TTDF_METHODS.items():
        for p in parts:
            tokens = re.split(r"[^a-z0-9]+", p)
            if any(w in p for w in words if len(w) > 2) or any(t == w for t in tokens for w in words if len(w) <= 2):
                return key
    return ""


def ttdf_people(rel_path: str):
    """TikTok source video numbers in a TT-DF path (a 'mismatch' fake uses two: identity + pose).
    Numbers with 3+ digits are taken as TikTok video ids; otherwise the file name is the person."""
    name = rel_path.replace("\\", "/").split("/")[-1].rsplit(".", 1)[0]
    nums = re.findall(r"(?<!\d)(\d{3,6})(?!\d)", name)
    return sorted(set(nums)) or [name]


def ttdf_split(rel_path: str):
    people = ttdf_people(rel_path)
    return combine(hash_split("ttdf", p) for p in people), "+".join(f"tt{p}" for p in people)
