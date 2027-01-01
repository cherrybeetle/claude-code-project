"""How well is the scene locked? Measure the residual shift of the static city (output pixels, wide framing)
for many frames of every clip against one reference frame."""
import sys, numpy as np, cv2
sys.path.insert(0, "py")
from core import *
cv2.setNumThreads(1)
def crop(name, i):
    im = warp(name, i, WIN["W"])
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = g[1180:1560, 60:1020]                                  # city lights, roads, river bank
    g = g - cv2.GaussianBlur(g, (0, 0), 8)                     # high-pass: ignore the changing glow
    return g
ref = crop("9278", 60)
win = cv2.createHanningWindow((ref.shape[1], ref.shape[0]), cv2.CV_32F)
allv = []
for name, frames in [("9272", range(0, 276, 25)), ("9274", range(0, 1188, 60)), ("9275", range(0, 495, 40)), ("9278", range(0, 113, 12)), ("9283", range(0, 287, 25))]:
    d = []
    for i in frames:
        (dx, dy), resp = cv2.phaseCorrelate(ref, crop(name, i), win)
        d.append((dx, dy, resp))
    d = np.array(d); allv.append(d[:, :2])
    print(f"{name}: n={len(d)} mean shift ({d[:,0].mean():+.2f}, {d[:,1].mean():+.2f}) px, max |shift| {np.abs(d[:,:2]).max():.2f} px, std ({d[:,0].std():.2f}, {d[:,1].std():.2f}), min response {d[:,2].min():.2f}")
a = np.vstack(allv)
print("all clips: max |shift| %.2f px, rms %.2f px" % (np.abs(a).max(), np.sqrt((a ** 2).sum(axis=1).mean())))
