"""Estimate similarity transforms that map each clip's reference frame onto the master reference."""
import cv2, numpy as np, json, sys, os
W = "work"
REFS = {"9272": 5.0, "9274": 8.6, "9275": 15.2, "9278": 3.0, "9283": 9.3}
MASTER = "9278"
def grab(name, t):
    cap = cv2.VideoCapture(f"{W}/c{name}.mkv")
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * 30)))
    ok, fr = cap.read(); cap.release()
    assert ok, name
    return fr
frames = {k: grab(k, t) for k, t in REFS.items()}
for k, f in frames.items():
    cv2.imwrite(f"preview/ref_{k}.png", f)
sift = cv2.SIFT_create(nfeatures=6000, contrastThreshold=0.02)
def feats(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g)
    return sift.detectAndCompute(g, None)
kd = {k: feats(f) for k, f in frames.items()}
out = {}
bf = cv2.BFMatcher(cv2.NORM_L2)
for k in REFS:
    if k == MASTER:
        out[k] = {"M": [[1, 0, 0], [0, 1, 0]], "scale": 1.0, "rot_deg": 0.0, "inliers": -1}
        continue
    kp1, d1 = kd[k]; kp2, d2 = kd[MASTER]
    m = bf.knnMatch(d1, d2, k=2)
    good = [a for a, b in m if a.distance < 0.72 * b.distance]
    src = np.float32([kp1[g.queryIdx].pt for g in good]); dst = np.float32([kp2[g.trainIdx].pt for g in good])
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0, maxIters=5000, confidence=0.999)
    s = float(np.hypot(M[0, 0], M[1, 0])); r = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    res = np.linalg.norm((src[inl.ravel() == 1] @ M[:, :2].T + M[:, 2]) - dst[inl.ravel() == 1], axis=1)
    out[k] = {"M": M.tolist(), "scale": s, "rot_deg": r, "inliers": int(inl.sum()), "matches": len(good), "rms": float(np.sqrt((res ** 2).mean()))}
    h, w = frames[k].shape[:2]
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]) @ M[:, :2].T + M[:, 2]
    out[k]["corners_in_master"] = corners.round(1).tolist()
    print(k, f"size {w}x{h} scale {s:.4f} rot {r:+.3f}deg t=({M[0,2]:+.1f},{M[1,2]:+.1f}) inliers {int(inl.sum())}/{len(good)} rms {out[k]['rms']:.2f}px")
    print("   corners in master:", corners.round(0).tolist())
json.dump(out, open("work/align_refs.json", "w"), indent=1)
