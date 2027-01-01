"""Rendering core: stabilized/aligned sampling of clips into a master-coordinate window, grade and glow."""
import numpy as np, cv2, sys
sys.path.insert(0, "py")
from geom import *

OUT_W, OUT_H = 1080, 1920
TOWER_X = 574.0
# framing windows in master coords: (center x, center y, width); height = width*16/9
WIN = {
    "W": (573.5, 872.5, 850.0),
    "M": (TOWER_X, 850.0, 640.0),
    "C": (TOWER_X, 832.0, 470.0),
}
_caps, _cache = {}, {}
def get_frame(name, i):
    n = len(track(name)); i = int(np.clip(i, 0, n - 1))
    key = (name, i)
    if key in _cache: return _cache[key]
    if name not in _caps:
        _caps[name] = [cv2.VideoCapture(f"{W}/c{name}.mkv"), -1]
    cap, pos = _caps[name]
    if pos != i: cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, fr = cap.read()
    assert ok, (name, i)
    _caps[name][1] = i + 1
    if len(_cache) > 12: _cache.pop(next(iter(_cache)))
    _cache[key] = fr
    return fr
def win_matrix(win, ow=OUT_W, oh=OUT_H, roll_deg=0.0, shake=(0.0, 0.0)):
    """master coords -> output pixels for a window (cx, cy, width)."""
    cx, cy, ww = win
    s = ow / ww
    M = np.array([[s, 0, ow / 2 - s * cx + shake[0]], [0, s, oh / 2 - s * cy + shake[1]], [0, 0, 1]], np.float64)
    if roll_deg:
        r = np.radians(roll_deg); c, si = np.cos(r), np.sin(r)
        R = np.array([[c, -si, 0], [si, c, 0], [0, 0, 1]])
        T1 = np.array([[1, 0, -ow / 2], [0, 1, -oh / 2], [0, 0, 1]]); T2 = np.array([[1, 0, ow / 2], [0, 1, oh / 2], [0, 0, 1]])
        M = T2 @ R @ T1 @ M
    return M
def warp(name, i, win, ow=OUT_W, oh=OUT_H, **kw):
    fr = get_frame(name, i)
    M = win_matrix(win, ow, oh, **kw) @ frame_to_master(name, i)
    return cv2.warpAffine(fr, M[:2], (ow, oh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
_dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
def sample(name, f, win, ow=OUT_W, oh=OUT_H, interp="flow", **kw):
    """Frame at fractional index f (uint8 BGR)."""
    n = len(track(name)); f = float(np.clip(f, 0, n - 1))
    i0 = int(np.floor(f)); a = f - i0
    if a < 1e-3 or i0 + 1 >= n: return warp(name, i0, win, ow, oh, **kw)
    if a > 1 - 1e-3: return warp(name, i0 + 1, win, ow, oh, **kw)
    A0 = warp(name, i0, win, ow, oh, **kw); A1 = warp(name, i0 + 1, win, ow, oh, **kw)
    if interp == "blend":
        return cv2.addWeighted(A0, 1 - a, A1, a, 0)
    # motion-compensated interpolation at reduced resolution flow
    sc = 0.5
    g0 = cv2.cvtColor(cv2.resize(A0, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(cv2.resize(A1, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    f01 = _dis.calc(g0, g1, None); f10 = _dis.calc(g1, g0, None)
    f01 = cv2.resize(f01, (ow, oh), interpolation=cv2.INTER_LINEAR) / sc; f10 = cv2.resize(f10, (ow, oh), interpolation=cv2.INTER_LINEAR) / sc
    f01 = cv2.GaussianBlur(f01, (0, 0), 3); f10 = cv2.GaussianBlur(f10, (0, 0), 3)
    gx, gy = np.meshgrid(np.arange(ow, dtype=np.float32), np.arange(oh, dtype=np.float32))
    # backward-warp each frame toward time a
    w0 = cv2.remap(A0, gx + a * f10[..., 0] * 0 - a * f01[..., 0], gy - a * f01[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    w1 = cv2.remap(A1, gx - (1 - a) * f10[..., 0], gy - (1 - a) * f10[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return cv2.addWeighted(w0, 1 - a, w1, a, 0)

# ---------- look ----------
_vig = None
def vignette(ow, oh, strength=0.22):
    global _vig
    if _vig is None or _vig.shape[:2] != (oh, ow):
        y, x = np.mgrid[0:oh, 0:ow].astype(np.float32)
        d = np.sqrt(((x - ow / 2) / (ow * 0.78)) ** 2 + ((y - oh * 0.47) / (oh * 0.72)) ** 2)
        _vig = (1 - strength * np.clip(d, 0, 1.4) ** 2.2)[..., None].astype(np.float32)
    return _vig
def grade(bgr_u8, black=0.055, gain=1.10, gamma=0.96, sat=1.22, glow=0.42, glow_thresh=0.52, cool=0.035, vig=0.22):
    x = bgr_u8.astype(np.float32) / 255.0
    # black point + gain
    x = np.clip((x - black) / (1 - black), 0, None) * gain
    # filmic shoulder so highlights roll off instead of clipping
    x = np.where(x > 0.8, 0.8 + (1 - np.exp(-(x - 0.8) / 0.35)) * 0.2 / (1 - np.exp(-0.2 / 0.35 * 1.6)) * 0.86, x)
    x = np.power(np.clip(x, 0, 1.2), gamma)
    luma = (x[..., 0] * 0.114 + x[..., 1] * 0.587 + x[..., 2] * 0.299)[..., None]
    # cool shadows a touch (blue up, red down where dark)
    sh = np.clip(1 - luma / 0.35, 0, 1)
    x[..., 0:1] += cool * sh * 0.9; x[..., 2:3] -= cool * sh * 0.5
    # saturation (vibrance-ish: weaker on already saturated pixels)
    mx = x.max(axis=2, keepdims=True); mn = x.min(axis=2, keepdims=True)
    cur = (mx - mn) / np.maximum(mx, 1e-4)
    k = 1 + (sat - 1) * (1 - 0.5 * cur)
    x = luma + (x - luma) * k
    # glow / bloom
    if glow > 0:
        h, w = x.shape[:2]
        small = cv2.resize(x, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        hl = np.clip(small - glow_thresh, 0, None) / (1 - glow_thresh)
        b1 = cv2.GaussianBlur(hl, (0, 0), 5); b2 = cv2.GaussianBlur(hl, (0, 0), 16)
        bl = cv2.resize(b1 * 0.55 + b2 * 0.75, (w, h), interpolation=cv2.INTER_LINEAR)
        x = 1 - (1 - np.clip(x, 0, 1)) * (1 - np.clip(bl * glow, 0, 1))      # screen
    if vig > 0:
        x = x * vignette(x.shape[1], x.shape[0], vig)
    return np.clip(x, 0, 1)
