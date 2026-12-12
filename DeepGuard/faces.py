"""
faces.py — the ONE place where videos become face crops
=========================================================
Used by training (step 3) AND by the live bot (infer.py), so the bot sees faces cut
exactly the way the model was trained on. If you change anything here, re-extract.

Pipeline per video:
  1. pick FRAMES_PER_VIDEO frames spread evenly from start to end
  2. detect the largest face in each (MTCNN; OpenCV Haar fallback), in a shrunken copy
  3. frames where detection failed borrow the box of the nearest frame that has one
  4. cut a SQUARE around each face, grown by FACE_MARGIN, resized to FACE_SIZE
No sharpening, denoising or other "enhancement": those change the traces the model reads.
"""
import cv2
import numpy as np


# ------------------------------------------------------------------ frames
def frame_indices(total: int, n: int):
    if total <= 0:
        return []
    return sorted(set(int(round(x)) for x in np.linspace(0, total - 1, num=min(n, total))))


def count_frames(path: str) -> int:
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n


def read_frames(path, n: int, offset: float = 0.0, span: float = 1.0):
    """Return (frames_rgb, info). Frames are spread evenly over [offset, offset+span] of the video
    (fractions of its length). Decodes sequentially (reliable for H.264, unlike seeking)."""
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0) or 25.0
    cap.release()
    if total <= 0:
        total = count_frames(path)
    info = {"total_frames": total, "fps": fps, "duration_s": total / fps if fps else 0.0}
    if total <= 0:
        return [], info
    a = int(offset * (total - 1))
    b = max(a, int(min(1.0, offset + span) * (total - 1)))
    want = [a + i for i in frame_indices(b - a + 1, n)]
    frames, wanted, i = [], set(want), 0
    cap = cv2.VideoCapture(str(path))
    last = max(want)
    while i <= last and cap.grab():
        if i in wanted:
            ok, bgr = cap.retrieve()
            if ok and bgr is not None:
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        i += 1
    cap.release()
    info["indices"] = want[:len(frames)]
    return frames, info


# ------------------------------------------------------------------ detection
class FaceDetector:
    """Largest face per frame. MTCNN (facenet-pytorch) on GPU if available, else Haar cascade."""

    def __init__(self, device: str = "cpu", max_side: int = 960):
        self.max_side = max_side
        try:
            from facenet_pytorch import MTCNN
            self.mtcnn = MTCNN(keep_all=True, select_largest=True, post_process=False, device=device)
            self.kind = "mtcnn"
        except Exception:
            self.mtcnn = None
            self.haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            self.kind = "haar"

    def _shrink(self, frames):
        h, w = frames[0].shape[:2]
        s = min(1.0, self.max_side / max(h, w))
        if s >= 1.0:
            return frames, 1.0
        size = (max(1, int(w * s)), max(1, int(h * s)))
        return [cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in frames], s

    def detect(self, frames):
        """frames: list of RGB arrays of one video (same size). Returns a box [x1,y1,x2,y2] or None per frame,
        in the ORIGINAL frame's pixel coordinates."""
        if not frames:
            return []
        small, s = self._shrink(frames)
        out = []
        if self.kind == "mtcnn":
            try:
                boxes, _ = self.mtcnn.detect(small)               # batched: one call per video
            except Exception:
                boxes = [self.mtcnn.detect(f)[0] for f in small]  # odd sizes: frame by frame
            for b in boxes:
                out.append(None if b is None or len(b) == 0 else np.asarray(b[0], dtype=float) / s)
        else:
            for f in small:
                g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
                faces = self.haar.detectMultiScale(g, 1.1, 5, minSize=(40, 40))
                if len(faces) == 0:
                    out.append(None)
                    continue
                x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
                out.append(np.array([x, y, x + w, y + h], dtype=float) / s)
        return out


def fill_missing(boxes):
    """Frames without a detection borrow the nearest detected box. Returns (filled, n_detected)."""
    have = [i for i, b in enumerate(boxes) if b is not None]
    if not have:
        return [None] * len(boxes), 0
    filled = [boxes[min(have, key=lambda j: abs(j - i))] if b is None else b for i, b in enumerate(boxes)]
    return filled, len(have)


def square_crop(frame, box, margin: float, size: int):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + 2 * margin)
    side = min(side, w, h)
    x0 = int(round(min(max(cx - side / 2, 0), w - side)))
    y0 = int(round(min(max(cy - side / 2, 0), h - side)))
    s = int(round(side))
    crop = frame[y0:y0 + s, x0:x0 + s]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def crops_from_frames(frames, boxes, margin: float, size: int):
    """Returns (crops, stats). stats: n_frames, n_detected, face_px (median short side of detected faces)."""
    filled, n_det = fill_missing(boxes)
    stats = {"n_frames": len(frames), "n_detected": n_det, "face_px": 0}
    if n_det == 0:
        return [], stats
    sizes = [min(b[2] - b[0], b[3] - b[1]) for b in boxes if b is not None]
    stats["face_px"] = int(np.median(sizes))
    return [square_crop(f, b, margin, size) for f, b in zip(frames, filled)], stats


def video_to_crops(path, detector: FaceDetector, n_frames: int, margin: float, size: int,
                   offset: float = 0.0, span: float = 1.0):
    frames, info = read_frames(path, n_frames, offset, span)
    if not frames:
        return [], {**info, "n_frames": 0, "n_detected": 0, "face_px": 0}
    crops, stats = crops_from_frames(frames, detector.detect(frames), margin, size)
    return crops, {**info, **stats}
