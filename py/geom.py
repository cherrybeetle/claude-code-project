"""Shared geometry helpers: per-frame transform of each clip into master coordinates."""
import json, numpy as np, cv2
W = "work"
A = json.load(open(f"{W}/align_refs.json"))
NAMES = ["9272", "9274", "9275", "9278", "9283"]
SIZE = {"9272": (1066, 1896), "9274": (720, 1280), "9275": (1038, 1846), "9278": (1080, 1920), "9283": (934, 1662)}
_tr = {}
def track(name):
    if name not in _tr: _tr[name] = np.load(f"{W}/track_{name}.npy")
    return _tr[name]
def to3(M):
    return np.vstack([np.asarray(M, np.float64), [0, 0, 1]])
def par_to_M(p):
    tx, ty, s, r = p
    c, si = s * np.cos(r), s * np.sin(r)
    return np.array([[c, -si, tx], [si, c, ty], [0, 0, 1]], np.float64)
def frame_to_master(name, fidx):
    """3x3 matrix mapping pixel coords of frame fidx (may be fractional) of clip -> master coords."""
    tr = track(name)
    f = float(np.clip(fidx, 0, len(tr) - 1)); i0 = int(np.floor(f)); i1 = min(i0 + 1, len(tr) - 1); a = f - i0
    p = tr[i0] * (1 - a) + tr[i1] * a
    return to3(A[name]["M"]) @ par_to_M(p)
