"""
features.py — the ONE place where a video becomes MOTION + APPEARANCE features (DeepGuard v3)
==============================================================================================
Used by training (step 4) AND by the live bot (infer.py), so the bot sees exactly what the models learned.
If you change anything here, re-run step 4 (the feature cache records the settings it was made with).

Per video:
  1. 16 frames sampled by TIME at 8 fps (the middle 2 s; shorter videos: spread over the whole video), so
     24, 30 and 60 fps videos look the same. Frames are shrunk to at most 480 px first (WhatsApp size).
  2. PERSON CROP: a small COCO person detector (torchvision) on 3 of the frames; the union of the largest
     person's boxes, squared and grown by a margin, is cut from all 16 frames (one fixed box, so the camera's
     own crop never moves). No person -> the whole frame (centre square). -> 16 crops of 224 x 224
  3. MOTION: optical flow between consecutive crops (15 pairs), OpenCV Farneback (fast on CPU) or RAFT-small
     (GPU). Each flow is stored as an image: R = horizontal motion, G = vertical motion, B = speed
     (fixed scale, FLOW_CLIP px = full colour), so the same motion always gives the same colours.
  4. APPEARANCE: each crop -> frozen CLIP image embedding (unit length).
No enhancement (sharpening, denoising, upscaling): it would change the traces the models read.
"""
import cv2
import numpy as np


# ------------------------------------------------------------------ frames by time
def sample_indices(total: int, fps: float, n: int, fps_out: float):
    """n frame indices at fps_out frames per second from the middle of the video (spread if too short)."""
    if total <= 0:
        return []
    fps = fps if fps and fps > 1 else 25.0
    span = (n - 1) * fps / fps_out                     # frames covered by n samples at fps_out
    if span > total - 1:
        return sorted(set(int(round(x)) for x in np.linspace(0, total - 1, num=min(n, total))))
    start = (total - 1 - span) / 2
    return [int(round(start + k * fps / fps_out)) for k in range(n)]


def read_frames_timed(path, n: int, fps_out: float, max_side: int):
    """(frames RGB uint8, info). Sequential decode (reliable for H.264)."""
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0) or 25.0
    cap.release()
    if total <= 0:                                     # some containers do not report a count
        cap, total = cv2.VideoCapture(str(path)), 0
        while cap.grab():
            total += 1
        cap.release()
    info = {"total_frames": total, "fps": fps, "duration_s": total / fps if fps else 0.0}
    want = sample_indices(total, fps, n, fps_out)
    if not want:
        return [], info
    frames, wanted, i, last = {}, set(want), 0, max(want)
    cap = cv2.VideoCapture(str(path))
    while i <= last and cap.grab():
        if i in wanted:
            ok, bgr = cap.retrieve()
            if ok and bgr is not None:
                h, w = bgr.shape[:2]
                s = min(1.0, max_side / max(h, w))
                if s < 1.0:
                    bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
                frames[i] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()
    out = [frames[k] for k in want if k in frames]
    while out and len(out) < n:                        # a short read: repeat the last frame
        out.append(out[-1])
    info["indices"] = want
    return out, info


# ------------------------------------------------------------------ person crop
class PersonDetector:
    """Largest person (COCO class 1) with a torchvision detector; None if torchvision detection is unavailable."""

    def __init__(self, name: str, device: str = "cpu", min_score: float = 0.6):
        import torch
        import torchvision
        self.torch, self.device, self.min_score = torch, device, min_score
        builder = getattr(torchvision.models.detection, name)
        self.model = builder(weights="DEFAULT").to(device).eval()

    def largest(self, frames):
        """Largest person box [x1,y1,x2,y2] per frame (or None)."""
        t = self.torch
        with t.no_grad():
            x = [t.from_numpy(f).permute(2, 0, 1).float().div(255).to(self.device) for f in frames]
            outs = self.model(x)
        res = []
        for o in outs:
            keep = (o["labels"] == 1) & (o["scores"] >= self.min_score)
            b = o["boxes"][keep].cpu().numpy()
            if len(b) == 0:
                res.append(None)
                continue
            areas = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
            res.append(b[int(np.argmax(areas))])
        return res


def person_box(detector, frames, margin: float):
    """One square box for the whole clip: union of the largest person over 3 frames. None = no person."""
    if detector is None or not frames:
        return None
    pick = sorted({0, len(frames) // 2, len(frames) - 1})
    boxes = [b for b in detector.largest([frames[i] for i in pick]) if b is not None]
    if not boxes:
        return None
    b = np.array(boxes)
    x1, y1, x2, y2 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    h, w = frames[0].shape[:2]
    side = min(max(x2 - x1, y2 - y1) * (1 + 2 * margin), w, h)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x0 = int(round(min(max(cx - side / 2, 0), w - side)))
    y0 = int(round(min(max(cy - side / 2, 0), h - side)))
    return [x0, y0, x0 + int(round(side)), y0 + int(round(side))]


def crop_all(frames, box, size: int):
    """Cut the same box from every frame (no box: centre square of the whole frame), resize to size x size."""
    out = []
    for f in frames:
        h, w = f.shape[:2]
        if box is None:
            s = min(h, w)
            x0, y0 = (w - s) // 2, (h - s) // 2
            c = f[y0:y0 + s, x0:x0 + s]
        else:
            x0, y0, x1, y1 = box
            c = f[y0:y1, x0:x1]
        out.append(cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA))
    return out


# ------------------------------------------------------------------ optical flow -> images
def encode_flow(flow, clip: float):
    """(H,W,2) flow in pixels -> RGB uint8: R,G = horizontal / vertical motion (128 = still), B = speed."""
    u = np.clip(flow[..., 0] / clip, -1, 1)
    v = np.clip(flow[..., 1] / clip, -1, 1)
    m = np.clip(np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2) / clip, 0, 1)
    return np.stack([128 + 127 * u, 128 + 127 * v, 255 * m], -1).astype(np.uint8)


def farneback_flows(crops):
    g = [cv2.cvtColor(c, cv2.COLOR_RGB2GRAY) for c in crops]
    return [cv2.calcOpticalFlowFarneback(g[i], g[i + 1], None, 0.5, 3, 15, 3, 5, 1.2, 0) for i in range(len(g) - 1)]


class RaftFlow:
    def __init__(self, device: str = "cpu"):
        import torch
        from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
        self.torch, self.device = torch, device
        self.model = raft_small(weights=Raft_Small_Weights.DEFAULT).to(device).eval()

    def __call__(self, crops):
        t = self.torch
        x = t.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float().div(127.5).sub(1).to(self.device)
        with t.no_grad():
            flows = self.model(x[:-1].contiguous(), x[1:].contiguous())[-1]
        return [f for f in flows.permute(0, 2, 3, 1).cpu().numpy()]


def flow_images(crops, method: str, clip: float, raft=None):
    flows = raft(crops) if (method == "raft" and raft is not None) else farneback_flows(crops)
    return [encode_flow(f, clip) for f in flows]


def strip_encode(images, quality: int = 92) -> bytes:
    """Many images side by side in ONE jpg (fast to store and load)."""
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.concatenate(images, axis=1), cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes()


def strip_decode(data, size: int):
    img = cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return [img[:, i:i + size] for i in range(0, img.shape[1], size)]


# ------------------------------------------------------------------ CLIP appearance
class ClipEmbedder:
    def __init__(self, name: str, device: str = "cpu"):
        import torch
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
        self.torch, self.device = torch, device
        self.proc = CLIPImageProcessor.from_pretrained(name)
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = CLIPVisionModelWithProjection.from_pretrained(name, torch_dtype=dtype).to(device).eval()
        self.dtype = dtype

    def __call__(self, crops):
        t = self.torch
        with t.no_grad():
            px = self.proc(images=list(crops), return_tensors="pt")["pixel_values"].to(self.device, self.dtype)
            e = self.model(pixel_values=px).image_embeds.float()
            e = e / e.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return e.cpu().numpy().astype(np.float16)


# ------------------------------------------------------------------ everything for one video
class FeatureExtractor:
    """settings: dict with CLIP_FRAMES, CLIP_FPS, FEAT_MAX_SIDE, CROP_SIZE, PERSON_DETECTOR, PERSON_MIN_SCORE,
    PERSON_MARGIN, FLOW_METHOD, FLOW_CLIP, CLIP_MODEL (config.py or the bot bundle)."""

    def __init__(self, s: dict, device: str = "cpu", load_clip: bool = True):
        self.s, self.device = s, device
        try:
            self.person = PersonDetector(s["PERSON_DETECTOR"], device, s["PERSON_MIN_SCORE"])
        except Exception as e:                          # still works, on whole frames
            print(f"  person detector unavailable ({str(e)[:80]}) - using whole frames")
            self.person = None
        self.raft = RaftFlow(device) if s["FLOW_METHOD"] == "raft" else None
        self.clip = ClipEmbedder(s["CLIP_MODEL"], device) if load_clip else None

    def __call__(self, path, frames=None, info=None):
        """dict: flow_strip (jpg bytes), clip (16 x D float16), person (bool), crops (16 RGB), info."""
        s = self.s
        if frames is None:
            frames, info = read_frames_timed(path, s["CLIP_FRAMES"], s["CLIP_FPS"], s["FEAT_MAX_SIDE"])
        if len(frames) < 2:
            return {"ok": False, "info": info or {}}
        box = person_box(self.person, frames, s["PERSON_MARGIN"])
        crops = crop_all(frames, box, s["CROP_SIZE"])
        flows = flow_images(crops, s["FLOW_METHOD"], s["FLOW_CLIP"] * s["CROP_SIZE"] / 224.0, self.raft)
        out = {"ok": True, "person": box is not None, "box": box, "crops": crops, "info": info,
               "flow_strip": strip_encode(flows)}
        if self.clip is not None:
            out["clip"] = self.clip(crops)
        return out
