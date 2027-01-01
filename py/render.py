"""Final edit renderer.
  python3 py/render.py --range A B OUT.mkv     render output frames [A, B) to a lossless RGB file
  python3 py/render.py --stills n1,n2,... DIR   render single frames as JPEG (for checking)
Run with cwd = the edit directory."""
import sys, json, subprocess, time
import numpy as np, cv2
sys.path.insert(0, "py")
from core import *
from fx import *

FPS, T0F, BF, TOTAL = 30, 161, 15, 1296
def bf(b): return int(round(T0F + BF * b))
Wn, Mn, Cn = WIN["W"], WIN["M"], WIN["C"]
Tn = (574.0, 846.0, 560.0)                      # tightest framing used for the 720p clip
def tight(win, k): return (win[0], win[1], win[2] / k)
FONT = "fonts/"

# ----------------------------------------------------------------------------- shots
class Shot:
    def __init__(self, start, end, clip, src, w0, w1=None, ease="lin", trail=0.0, sharpen=None, tag=""):
        self.start, self.end, self.clip, self.w0 = start, end, clip, w0
        self.w1 = w1 if w1 is not None else tight(w0, 1.035)       # every shot drifts in a little
        self.ease, self.trail, self.tag = ease, trail, tag
        self.sharpen = (0.5 if clip == "9274" else 0.0) if sharpen is None else sharpen
        n = end - start
        if callable(src): self.pos = np.array([src(t) for t in range(n)], float)
        else: self.pos = src + np.arange(n, dtype=float)
    def window(self, t):
        u = t / max(1, self.end - self.start - 1)
        e = {"lin": u, "in": u * u, "out": 1 - (1 - u) ** 2, "inout": u * u * (3 - 2 * u)}[self.ease]
        (x0, y0, a0), (x1, y1, a1) = self.w0, self.w1
        return (x0 + (x1 - x0) * e, y0 + (y1 - y0) * e, float(np.exp(np.log(a0) + (np.log(a1) - np.log(a0)) * e)))

def ramp(f0, knots):
    """Source position for a piecewise-linear speed profile: knots = [(t, speed), ...]."""
    ts = [k[0] for k in knots]; vs = [k[1] for k in knots]
    def f(t):
        tt = np.linspace(0.0, float(t), max(2, int(t * 10) + 2))
        v = np.interp(tt, ts, vs)
        return f0 + float(((v[1:] + v[:-1]) / 2 * np.diff(tt)).sum())
    return f

S = []
def add(b0, b1, *a, **k): S.append(Shot(bf(b0) if b0 is not None else 0, bf(b1), *a, **k))
def addf(f0, f1, *a, **k): S.append(Shot(f0, f1, *a, **k))

# intro: the tower's light show, slow push-in; lights go out for the last beat
addf(0, bf(0), "9272", 0, Wn, (574.0, 866.0, 775.0), tag="intro")
# drop 1
ign = ramp(161, [(0, 3.4), (7, 3.0), (16, 1.0), (60, 1.0)])
addf(bf(0), bf(2), "9272", ign, Mn, tag="ignite")
p_ign = ign(30)
addf(bf(2), bf(4), "9272", p_ign, Cn, tag="gold fountains")
add(4, 6, "9274", 84, Wn, tag="violet")
add(6, 8, "9274", 138, Mn, tag="violet>red")
add(8, 10, "9274", 596, Tn, tag="red/blue")
add(10, 12, "9275", 26, Cn, tag="orange tiers")
add(12, 14, "9274", 316, Wn, tag="red tiers ignite")
add(14, 16, "9274", 346, Tn, tag="white>green")
add(16, 18, "9274", 519, Wn, tight(Wn, 1.05), tag="GOLD GIANT")
add(18, 20, "9274", 549, Tn, tag="gold fades")
add(20, 22, "9275", 217, Wn, tag="pink wave 1")
add(22, 24, "9275", 247, Mn, tag="pink wave 1b")
add(24, 26, "9275", 279, Cn, tag="pink wave 2")
add(26, 28, "9278", 0, Wn, tag="violet-blue")
add(28, 29, "9275", 340, Cn, tag="pink wave 3")
add(29, 30, "9278", 30, Mn, tag="blue sparks")
addf(611, 619, "9274", 328, Mn, tag="st red")
addf(619, 626, "9274", 354, Tn, tag="st green")
addf(626, 630, "9274", 158, Tn, tag="st magenta")
addf(630, 634, "9278", 8, Cn, tag="st blue")
addf(634, 637, "9275", 300, Cn, tag="st pink")
addf(637, 641, "9274", 606, Mn, tag="st red/blue")
# breakdown: the white giant rings out in slow motion
add(32, 40, "9274", ramp(893, [(0, 2.0), (9, 2.0), (18, 0.52), (120, 0.52)]), Wn, (574.0, 852.0, 660.0), ease="inout", trail=0.88, tag="WHITE GIANT")
# build: one real-time take that runs straight into the finale
add(40, 48, "9283", 22, Wn, (574.0, 846.0, 600.0), ease="in", tag="build")
# final drop: the finale burst, fast in and slow out
add(48, 56, "9283", ramp(142, [(0, 1.0), (11, 1.0), (22, 0.40), (120, 0.40)]), Wn, (574.0, 858.0, 720.0), ease="out", trail=0.88, tag="FINALE")
# victory lap
add(56, 57, "9274", 524, Wn, tag="m gold")
add(57, 58, "9275", 229, Cn, tag="m pink")
add(58, 59, "9278", 0, Mn, tag="m violet")
add(59, 60, "9274", 350, Tn, tag="m green")
add(60, 61, "9274", 464, Mn, tag="m magenta")
add(61, 62, "9272", 240, Cn, tag="m fountains")
addf(1091, 1099, "9274", 160, Wn, tag="m red")
addf(1099, 1106, "9274", 600, Tn, tag="m red/blue")
addf(1106, 1110, "9275", 100, Cn, tag="m orange")
addf(1110, 1114, "9274", 100, Mn, tag="m violet")
addf(1114, 1117, "9278", 16, Cn, tag="m blue")
addf(1117, 1121, "9274", 940, Tn, tag="m white rings")
# outro: the last sparks fall, slow pull-back
addf(bf(64), TOTAL, "9283", lambda t: min(192 + 0.55 * t, 286.0), (574.0, 858.0, 700.0), Wn, ease="out", trail=0.92, tag="outro")

S.sort(key=lambda s: s.start)
for a, b in zip(S[:-1], S[1:]): assert a.end == b.start, (a.tag, a.end, b.tag, b.start)
assert S[0].start == 0 and S[-1].end == TOTAL
CUTS = [s.start for s in S]
def shot_at(n):
    for s in S:
        if s.start <= n < s.end: return s
    raise IndexError(n)

# ----------------------------------------------------------------------------- beat-driven dynamics
PULSE = {}                                      # frame -> zoom pulse amplitude (kicks)
for b in list(range(0, 31)) + list(range(48, 64)):
    PULSE[bf(b)] = 0.026 if b % 4 == 0 else 0.017
for b in range(40, 48): PULSE[bf(b)] = 0.006 + 0.0022 * (b - 40)
for n in (611, 619, 626, 630, 634, 637, 1091, 1099, 1106, 1110, 1114, 1117): PULSE[n] = max(PULSE.get(n, 0), 0.02)
for n in (56, 86, 116): PULSE[n] = 0.012        # the 3-2-1 count
HITS = {                                        # frame -> big impact
    bf(0):  dict(zoom=0.10, zt=5.0, shake=9.0,  st=7.0, split=0.0050, flash=0.85, ft=2.6, tint=(1.0, 0.93, 0.80)),
    bf(16): dict(zoom=0.08, zt=5.0, shake=8.0,  st=7.0, split=0.0040, flash=0.50, ft=2.4, tint=(1.0, 0.86, 0.55)),
    bf(32): dict(zoom=0.07, zt=6.0, shake=6.0,  st=8.0, split=0.0040, flash=0.75, ft=3.0, tint=(1.0, 1.0, 1.0)),
    bf(48): dict(zoom=0.14, zt=7.0, shake=16.0, st=9.0, split=0.0070, flash=0.90, ft=3.0, tint=(1.0, 1.0, 1.0)),
    bf(64): dict(zoom=0.09, zt=6.0, shake=9.0,  st=8.0, split=0.0050, flash=0.85, ft=3.5, tint=(1.0, 0.97, 0.90)),
}
POPS = {bf(b): 0.07 for b in (4, 8, 12, 20, 24, 28, 56, 60)}     # small exposure lift on bar starts
POPS.update({56: 0.09, 86: 0.09, 116: 0.09})

def dyn(n):
    """Zoom factor, shake offset, colour split, flash, exposure for output frame n."""
    z, sx, sy, eps, fl, tint, ex = 1.0, 0.0, 0.0, 0.0, 0.0, (1, 1, 1), 1.0
    for k, a in PULSE.items():
        d = n - k
        if 0 <= d < 24: z += a * np.exp(-d / 3.2)
    for k, h in HITS.items():
        d = n - k
        if 0 <= d < 60:
            z += h["zoom"] * np.exp(-d / h["zt"])
            amp = h["shake"] * np.exp(-d / h["st"])
            sx += amp * np.sin(2 * np.pi * (d * 9.0 / FPS) + 0.7 + k); sy += amp * 0.8 * np.sin(2 * np.pi * (d * 7.0 / FPS) + 2.1 + k)
            eps += h["split"] * np.exp(-d / 5.0)
            f = h["flash"] * np.exp(-d / h["ft"])
            if f > fl: fl, tint = f, h["tint"]
    for k, a in POPS.items():
        d = n - k
        if 0 <= d < 16: ex += a * np.exp(-d / 3.5)
    # build: growing tremble, then a breath of darkness before the finale
    if bf(44) <= n < bf(48):
        u = (n - bf(44)) / (bf(48) - bf(44))
        sx += 2.2 * u * u * np.sin(2 * np.pi * n * 11.0 / FPS); sy += 1.8 * u * u * np.sin(2 * np.pi * n * 8.3 / FPS + 1.0)
    if 874 <= n < bf(48): ex *= 1.0 - 0.30 * (n - 873) / 7.0
    # intro: when the tower switches off, let the whole frame sink a little
    if 146 <= n < bf(0): ex *= 1.0 - 0.26 * min(1.0, (n - 145) / 9.0)
    return z, (sx, sy), eps, fl, tint, ex

def fades(n):
    """(picture gain, title opacity)."""
    pic = 1.0
    if n >= 1234: pic = max(0.0, 1 - (n - 1234) / 46.0) ** 1.4
    return pic

# ----------------------------------------------------------------------------- typography
def sm(a, b, n): return float(np.clip((n - a) / max(1e-6, b - a), 0, 1)) ** 2 * (3 - 2 * float(np.clip((n - a) / max(1e-6, b - a), 0, 1)))
_masks = {}
def mask(key):
    if key in _masks: return _masks[key]
    if key == "caption":
        m = text_mask([dict(text="SEOUL", font=FONT + "JosefinSans-300.ttf", size=40, tracking=0.62, y=392, dx=12, rule=(74, 30, 1.6)),
                       dict(text="2027 . 01 . 01", font=FONT + "JosefinSans-300.ttf", size=25, tracking=0.34, y=470, dx=4, alpha=0.92)])
    elif key in ("3", "2", "1"):
        m = text_mask([dict(text=key, font=FONT + "JosefinSans-100.ttf", size=330, tracking=0.0, y=500)])
    elif key == "title":
        m = text_mask([dict(text="HAPPY NEW YEAR", font=FONT + "JosefinSans-300.ttf", size=35, tracking=0.56, y=262, dx=10),
                       dict(text="2027", font=FONT + "JosefinSans-100.ttf", size=262, tracking=0.10, y=480, dx=13)])
    _masks[key] = m
    return m
def scaled(m, s, cy):
    if abs(s - 1) < 1e-4: return m
    h, w = m.shape
    A = np.array([[s, 0, (1 - s) * w / 2], [0, s, (1 - s) * cy]], np.float32)
    return cv2.warpAffine(m, A, (w, h), flags=cv2.INTER_LINEAR)
COUNT = {56: "3", 86: "2", 116: "1"}
def texts(x, n):
    if n < 54:
        x = comp_text(x, mask("caption"), opacity=1 - sm(42, 53, n), glow=0.25)
    for k, ch in COUNT.items():
        d = n - k
        if 0 <= d < 29:
            op = min(1.0, (d + 1) / 2.0) * (1 - sm(15, 28, d))
            x = comp_text(x, scaled(mask(ch), 1 + 0.10 * np.exp(-d / 4.5), 400), opacity=op, glow=0.45, shadow=0.15)
    t0 = bf(66)
    if n >= t0:
        op = sm(t0, t0 + 26, n) * (1 - sm(1262, 1291, n))
        x = comp_text(x, scaled(mask("title"), 1 + 0.035 * (1 - sm(t0, t0 + 110, n)), 375), opacity=op, glow=0.4, shadow=0.3)
    return x

# ----------------------------------------------------------------------------- frame
class State:
    acc = None; shot = None; Mprev = None; n = -1
def render(n, st):
    sh = shot_at(n); t = n - sh.start
    z, shake, eps, fl, tint, ex = dyn(n)
    cx, cy, ww = sh.window(t)
    win = (cx, cy, ww / z)
    img = sample(sh.clip, sh.pos[t], win, interp="blend", shake=shake)
    if sh.sharpen > 0: img = unsharp(img, sh.sharpen, 1.5)
    if sh.trail > 0:
        Mc = win_matrix(win, shake=shake)
        if st.acc is not None and st.shot is sh and st.n == n - 1:
            Tm = Mc @ np.linalg.inv(st.Mprev)
            accw = cv2.warpAffine(st.acc, Tm[:2], (OUT_W, OUT_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            img = cv2.max(img, cv2.convertScaleAbs(accw, alpha=sh.trail))
        st.acc, st.shot, st.Mprev = img, sh, Mc
    else:
        st.acc = None
    st.n = n
    x = grade(img)
    if abs(ex - 1) > 1e-4: x = x * ex
    x = rgb_split(x, eps)
    x = flash(np.clip(x, 0, 1), fl, tint)
    pic = fades(n)
    if pic < 0.999: x = x * pic
    x = texts(x, n)
    x = grain(x, n, 0.009)
    return (np.clip(x, 0, 1) * 255.0 + 0.5).astype(np.uint8)

def warm_start(n, st):
    """Trails need the frames before n in the same shot; replay them (cheaply capped)."""
    sh = shot_at(n)
    if sh.trail > 0 and n > sh.start:
        for m in range(max(sh.start, n - 40), n): render(m, st)

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "--list":
        for s in S: print(f"{s.start:5d}-{s.end:5d} ({(s.start - T0F) / BF:6.2f}b) {s.clip} src {s.pos[0]:7.1f}->{s.pos[-1]:7.1f}  w {s.w0[2]:.0f}->{s.w1[2]:.0f} {s.tag}")
    elif mode == "--stills":
        import os
        frames = [int(v) for v in sys.argv[2].split(",")]; outdir = sys.argv[3]; os.makedirs(outdir, exist_ok=True)
        for n in frames:
            st = State(); warm_start(n, st)
            cv2.imwrite(f"{outdir}/f{n:04d}.jpg", render(n, st), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("stills", frames)
    elif mode == "--range":
        a, b, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        cv2.setNumThreads(1)
        enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OUT_W}x{OUT_H}", "-r", str(FPS), "-i", "-",
                                "-c:v", "libx264rgb", "-preset", "ultrafast", "-qp", "0", "-pix_fmt", "bgr24", out], stdin=subprocess.PIPE)
        st = State(); t0 = time.time()
        assert a in CUTS or a == 0, "ranges must start on a cut"
        for n in range(a, b):
            enc.stdin.write(render(n, st).tobytes())
            if (n - a) % 50 == 49: print(f"{out}: {n - a + 1}/{b - a} frames, {(time.time() - t0) / (n - a + 1):.2f}s/frame", flush=True)
        enc.stdin.close(); enc.wait()
        print(f"{out}: done {b - a} frames in {time.time() - t0:.0f}s", flush=True)
