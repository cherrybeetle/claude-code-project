import numpy as np, cv2, sys
sys.path.insert(0, "py")
from geom import *
def inner_rect(name, f0=None, f1=None):
    tr = track(name); w, h = SIZE[name]
    f0 = 0 if f0 is None else f0; f1 = len(tr) if f1 is None else f1
    xl, xr, yt, yb = -1e9, 1e9, -1e9, 1e9
    for i in range(f0, f1):
        M = frame_to_master(name, i)
        c = (M @ np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], float).T).T[:, :2]
        xl = max(xl, c[0, 0], c[3, 0]); xr = min(xr, c[1, 0], c[2, 0]); yt = max(yt, c[0, 1], c[1, 1]); yb = min(yb, c[2, 1], c[3, 1])
    return xl, xr, yt, yb
tot = [-1e9, 1e9, -1e9, 1e9]
for n in NAMES:
    r = inner_rect(n)
    print(n, "inner rect in master: x %.0f..%.0f (%.0f)  y %.0f..%.0f (%.0f)" % (r[0], r[1], r[1] - r[0], r[2], r[3], r[3] - r[2]))
    tot = [max(tot[0], r[0]), min(tot[1], r[1]), max(tot[2], r[2]), min(tot[3], r[3])]
print("ALL: x %.0f..%.0f (%.0f)  y %.0f..%.0f (%.0f)" % (tot[0], tot[1], tot[1] - tot[0], tot[2], tot[3], tot[3] - tot[2]))

# tower axis tilt in master coords from symmetric tiered bursts
def axis_fit(name, times):
    cap = cv2.VideoCapture(f"{W}/c{name}.mkv")
    acc = None
    for t in times:
        i = int(round(t * 30)); cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, fr = cap.read()
        M = frame_to_master(name, i)[:2]
        m = cv2.warpAffine(fr, M, (1080, 1920), flags=cv2.INTER_LINEAR)
        g = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY).astype(np.float32)
        acc = g if acc is None else acc + g
    acc /= len(times)
    roi = acc[640:1000, 400:740]
    roi = np.clip(roi - np.percentile(roi, 80), 0, None)
    ys, cx, wts = [], [], []
    xs = np.arange(400, 740)
    for r in range(0, roi.shape[0], 10):
        band = roi[r:r + 10].sum(0)
        if band.sum() > 50:
            ys.append(640 + r + 5); cx.append((band * xs).sum() / band.sum()); wts.append(band.sum())
    ys, cx, wts = map(np.array, (ys, cx, wts))
    b, a = np.polyfit(ys, cx, 1, w=np.sqrt(wts))
    print(f"   {name}: axis x = {a + b*820:.1f} at y=820, slope {b:+.4f} px/px => tilt {np.degrees(np.arctan(b)):+.2f} deg ({len(ys)} bands)")
    return a, b
print("tower axis:")
axis_fit("9278", [0.2, 0.4, 0.6, 0.8, 1.0])
axis_fit("9275", [8.0, 9.0, 10.0, 11.0, 12.0])
axis_fit("9283", [0.3, 0.8, 1.3, 1.8])
axis_fit("9272", [7.0, 7.5, 8.0, 8.5])
axis_fit("9274", [11.0, 11.3, 12.0, 12.3])
