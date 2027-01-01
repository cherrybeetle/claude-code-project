"""Slit-scan timeline of the tower region for each clip + brightness curves, to find burst onsets."""
import numpy as np, cv2, sys, json
sys.path.insert(0, "py")
from geom import *
ROI = (430, 720, 560, 1050)     # x0, x1, y0, y1 in master coords (tower + fireworks)
stats = {}
for name in NAMES:
    cap = cv2.VideoCapture(f"{W}/c{name}.mkv"); n = len(track(name))
    cols = []; roi_l = []; full_l = []; roi_rgb = []
    for i in range(n):
        ok, fr = cap.read()
        if not ok: break
        M = frame_to_master(name, i)
        # sample ROI at half res
        S = np.array([[0.5, 0, -ROI[0] * 0.5], [0, 0.5, -ROI[2] * 0.5], [0, 0, 1]])
        roi = cv2.warpAffine(fr, (S @ M)[:2], ((ROI[1] - ROI[0]) // 2, (ROI[3] - ROI[2]) // 2), flags=cv2.INTER_AREA)
        cols.append(roi.max(axis=1))            # brightest pixel per row -> column of the strip
        g = roi.astype(np.float32).mean(axis=2)
        roi_l.append(float(g.mean())); roi_rgb.append(roi.reshape(-1, 3)[g.ravel() > np.percentile(g, 97)].mean(axis=0)[::-1].tolist())
        full_l.append(float(cv2.resize(fr, None, fx=0.1, fy=0.1, interpolation=cv2.INTER_AREA).mean()))
    strip = np.stack(cols, axis=1)              # H x N x 3
    sc = max(1, int(round(2200 / len(cols))))
    strip = cv2.resize(strip, (len(cols) * sc, strip.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
    # time ruler
    ruler = np.zeros((34, strip.shape[1], 3), np.uint8)
    step = 0.5 if len(cols) < 600 else 1.0
    t = 0.0
    while t * 30 < len(cols):
        x = int(t * 30 * sc); cv2.line(ruler, (x, 20), (x, 33), (255, 255, 255), 1)
        cv2.putText(ruler, ("%g" % t), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1); t += step
    for k in range(0, len(cols), 3):           # tick every 0.1s
        ruler[30:34, k * sc] = (120, 120, 120)
    cv2.imwrite(f"preview/strip_{name}.png", np.vstack([ruler, strip]))
    stats[name] = {"roi": roi_l, "full": full_l, "rgb": roi_rgb}
    rl = np.array(roi_l); fl = np.array(full_l)
    d = np.diff(rl, prepend=rl[0])
    # onsets: local maxima of positive derivative
    on = [i for i in range(2, len(d) - 2) if d[i] > max(1.2, 0.06 * rl.max()) and d[i] >= d[i - 2:i + 3].max()]
    print(f"{name}: {len(cols)} frames; ROI luma min {rl.min():.0f} max {rl.max():.0f}; full-frame luma min {fl.min():.0f} max {fl.max():.0f}")
    print("   sharp brightening onsets (t, dLuma):", [(round(i / 30, 2), round(float(d[i]), 1)) for i in on])
    pk = [i for i in range(3, len(rl) - 3) if rl[i] == rl[max(0, i - 12):i + 13].max() and rl[i] > rl.mean() + 0.6 * rl.std()]
    print("   brightness peaks (t, luma, full):", [(round(i / 30, 2), round(float(rl[i])), round(float(fl[i]))) for i in pk])
    print(f"   strip image scale: {sc}px/frame, size {strip.shape[1]}x{strip.shape[0] + 34}")
json.dump(stats, open("work/scan_stats.json", "w"))
