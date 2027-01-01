import sys, numpy as np, cv2, time
sys.path.insert(0, "py")
from core import *
from fx import *
T = (574.0, 846.0, 560.0)
def u8(x): return (np.clip(x, 0, 1) * 255).astype(np.uint8)
def lab(img, s):
    img = img.copy(); cv2.putText(img, s, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (120, 255, 120), 2, cv2.LINE_AA); return img
# 1) sharpen on 9274 tight
a = warp("9274", 356, T)
row = [lab(u8(grade(a)), "9274@T plain"), lab(u8(grade(unsharp(a, 0.6, 1.6))), "unsharp .6/1.6"), lab(u8(grade(unsharp(a, 1.0, 2.2))), "unsharp 1.0/2.2")]
cv2.imwrite("preview/look_sharp.jpg", np.hstack([r[500:1300] for r in row]), [cv2.IMWRITE_JPEG_QUALITY, 90])
# 2) streak + rgb split on gold giant and finale
t0 = time.time()
g = grade(warp("9274", 526, WIN["W"]))
f = grade(warp("9283", 176, WIN["W"]))
print("grade+warp x2: %.2fs" % (time.time() - t0))
row = [lab(u8(g), "gold plain"), lab(u8(streak(g, 0.35)), "streak .35"), lab(u8(rgb_split(streak(g, 0.35), 0.006)), "+split .006")]
cv2.imwrite("preview/look_streak1.jpg", np.hstack([cv2.resize(r, (540, 960), interpolation=cv2.INTER_AREA) for r in row]), [cv2.IMWRITE_JPEG_QUALITY, 90])
row = [lab(u8(f), "finale plain"), lab(u8(streak(f, 0.35)), "streak .35"), lab(u8(grain(rgb_split(streak(f, 0.2), 0.004), 3)), "streak .2 split grain")]
cv2.imwrite("preview/look_streak2.jpg", np.hstack([cv2.resize(r, (540, 960), interpolation=cv2.INTER_AREA) for r in row]), [cv2.IMWRITE_JPEG_QUALITY, 90])
# 3) trails: outro slow-mo 0.55x from 9283:205, 40 output frames; compare plain blend vs trails
def run(name, f0, speed, nfr, win, decay):
    acc = None
    for t in range(nfr):
        cur = sample(name, f0 + speed * t, win, interp="blend")
        if decay > 0:
            acc = cur if acc is None else cv2.max(cur, cv2.convertScaleAbs(acc, alpha=decay))
        else: acc = cur
    return acc
M = WIN["M"]
t0 = time.time()
a0 = run("9283", 215, 0.55, 40, M, 0.0); a1 = run("9283", 215, 0.55, 40, M, 0.88); a2 = run("9283", 215, 0.55, 40, M, 0.94)
print("trail runs: %.2fs for 120 frames" % (time.time() - t0))
row = [lab(u8(grade(a0)), "9283 f237 blend"), lab(u8(grade(a1)), "trail .88"), lab(u8(grade(a2)), "trail .94")]
cv2.imwrite("preview/look_trail1.jpg", np.hstack([r[300:1300] for r in row]), [cv2.IMWRITE_JPEG_QUALITY, 90])
b0 = run("9274", 930, 0.5, 40, M, 0.0); b1 = run("9274", 930, 0.5, 40, M, 0.88); b2 = run("9283", 244, 0.55, 30, M, 0.92)
row = [lab(u8(grade(b0)), "9274 f950 blend"), lab(u8(grade(b1)), "trail .88"), lab(u8(grade(b2)), "9283 f260 trail .92")]
cv2.imwrite("preview/look_trail2.jpg", np.hstack([r[300:1300] for r in row]), [cv2.IMWRITE_JPEG_QUALITY, 90])
