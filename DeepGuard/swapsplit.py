"""
swapsplit.py — who is in a DFD / DeeperForensics video, and which side of the split it belongs to
====================================================================================================
DFD and DeeperForensics are used for TRAINING (more kinds of fakes) AND for TESTING (the mass test),
so they are split BY ACTOR: every actor is either a training actor or a test actor, fixed by a hash of
the actor's id (adding more videos later never moves an actor to the other side).

  a video goes to "train"  if every person in it is a training actor
              to "val"     if every person in it is a validation actor (v3: picks epochs, fits the fusion)
              to "test"    if every person in it is a test actor
              "unused"     if it mixes sides (a face swap of a training actor onto a test actor) - left out,
                           so no test video shows a face or a body the model trained on

Who is in a video (from the file name / path):
  DFD             01__talking_angry_couch.mp4                 real, actor 01
                  01_03__talking_angry_couch__ABCD1234.mp4    fake: actor 01's video with actor 03's face -> {01, 03}
  DeeperForensics 000_M101.mp4  (end_to_end fakes)            FF++ YouTube video 000 with actor M101's face -> {yt000, M101}
                  .../M101/...  or  M101_*.mp4  (source videos) real, actor M101
                  000.mp4 (FF++ YouTube originals)            real, yt000
  anything else   the file name itself is the "person" (each video split on its own)
"""
import hashlib
import re

SWAP_TEST_SHARE = 0.35            # share of actors held out for testing (fixed per actor by a hash)

_DFD_FAKE = re.compile(r"^(\d{1,2})_(\d{1,2})__")
_DFD_REAL = re.compile(r"^(\d{1,2})__")
_DFR_FAKE = re.compile(r"^(\d{3})_([MW]\d{3})(?![0-9])")
_DFR_ACTOR = re.compile(r"(?<![A-Za-z0-9])([MW]\d{3})(?![0-9])")
_YT = re.compile(r"^(\d{3})$")


def identities(ds: str, rel_path: str, label=None):
    """Set of people shown in a video (rel_path = path inside the dataset folder, any layout)."""
    rel = rel_path.replace("\\", "/")
    name = rel.split("/")[-1]
    stem = name.rsplit(".", 1)[0]
    if ds == "dfd":
        m = _DFD_FAKE.match(name)
        if m:
            return {f"dfd{int(m.group(1)):02d}", f"dfd{int(m.group(2)):02d}"}
        m = _DFD_REAL.match(name)
        if m:
            return {f"dfd{int(m.group(1)):02d}"}
    elif ds == "dforensics":
        m = _DFR_FAKE.match(stem)
        if m:
            return {f"yt{m.group(1)}", m.group(2)}
        m = _DFR_ACTOR.search(rel)
        if m:
            return {m.group(1)}
        m = _YT.match(stem)
        if m:
            return {f"yt{m.group(1)}"}
    return {f"file:{stem}"}


def _h(ds, person):
    return int(hashlib.md5(f"{ds}:{person}".encode()).hexdigest(), 16) % 10000 / 10000


# DFD has exactly 28 actors (01-28): hold out a FIXED 10 of them (the 10 with the lowest hash), so the test
# side always has enough actors no matter which DFD files you have
DFD_TEST_ACTORS = frozenset(sorted((f"dfd{i:02d}" for i in range(1, 29)), key=lambda p: _h("dfd", p))[:10])


_DFD_ACTORS = [f"dfd{i:02d}" for i in range(1, 29)]
# v3: 3 of the 18 training actors are kept aside for VALIDATION (fixed, lowest hash with another salt)
DFD_VAL_ACTORS = frozenset(sorted((p for p in _DFD_ACTORS if p not in DFD_TEST_ACTORS),
                                  key=lambda p: _h("dfd-val", p))[:3])
SWAP_VAL_SHARE = 0.12


def side(ds: str, person: str, test_share: float = SWAP_TEST_SHARE) -> str:
    """'train' | 'val' | 'test' for one person (fixed by a hash, or the fixed DFD lists)."""
    if ds == "dfd" and person in _DFD_ACTORS:
        return "test" if person in DFD_TEST_ACTORS else "val" if person in DFD_VAL_ACTORS else "train"
    h = _h(ds, person)
    return "test" if h < test_share else "val" if h < test_share + SWAP_VAL_SHARE else "train"


def split_of(ds: str, rel_path: str, label=None, test_share: float = SWAP_TEST_SHARE):
    """('train' | 'val' | 'test' | 'unused', group) for one video. group = the people in it, joined.
    A video whose people are on different sides is 'unused' (no face or body crosses a split)."""
    ids = identities(ds, rel_path, label)
    sides = {side(ds, p, test_share) for p in ids}
    split = sides.pop() if len(sides) == 1 else "unused"
    return split, "+".join(sorted(ids))


def label_from_name(rel_path: str):
    """1 = fake, 0 = real, None = cannot tell. The datasets' own file names win (a DFD swap is always named
    01_03__scene__ID.mp4, even if it sits in a folder called real/), then folder words."""
    rel = rel_path.replace("\\", "/").lower()
    parts = rel.split("/")[:-1]
    name = rel.split("/")[-1]
    if _DFD_FAKE.match(name) or _DFR_FAKE.match(name.rsplit(".", 1)[0].upper()):
        return 1
    if _DFD_REAL.match(name):
        return 0
    fake_w = ("fake", "manipulated", "deepfake", "synthetic", "generated", "end_to_end")
    real_w = ("real", "original", "pristine", "source_videos")
    if any(any(w in p for w in fake_w) for p in parts):
        return 1
    if any(any(w in p for w in real_w) for p in parts):
        return 0
    return None


if __name__ == "__main__":                      # print which DFD / DeeperForensics actors are test actors
    for ds, people in (("dfd", [f"dfd{i:02d}" for i in range(1, 29)]),
                       ("dforensics", [f"{g}{i:03d}" for g in "MW" for i in range(1, 121)])):
        test = [p for p in people if side(ds, p) == "test"]
        print(f"{ds}: {len(test)} of {len(people)} actors held out for testing: {', '.join(test[:40])}"
              + (" ..." if len(test) > 40 else ""))
