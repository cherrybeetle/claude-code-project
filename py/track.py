"""Per-frame similarity transform (frame -> clip reference frame) by tracking static city lights."""
import cv2, numpy as np, json, sys
W = "work"
REFS = {"9272": 5.0, "9274": 8.6, "9275": 15.2, "9278": 3.0, "9283": 9.3}
A = json.load(open(f"{W}/align_refs.json"))
TOWER_M = (565.0, 640.0, 1010.0)   # axis x, top y, base y in master coords
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
def prep(fr):
    g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    return clahe.apply(g)
def run(name):
    cap = cv2.VideoCapture(f"{W}/c{name}.mkv")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); w = int(cap.get(3)); h = int(cap.get(4))
    ref_idx = int(round(REFS[name] * 30))
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx); ok, ref = cap.read(); assert ok
    refg = prep(ref)
    # mask: exclude the tower / fireworks column and the sky above the skyline
    M = np.array(A[name]["M"], dtype=np.float64); Mi = cv2.invertAffineTransform(M)
    tx, ty0, ty1 = TOWER_M
    top = Mi @ np.array([tx, ty0, 1.0]); base = Mi @ np.array([tx, ty1, 1.0])
    s = 1.0 / A[name]["scale"]
    mask = np.full((h, w), 255, np.uint8)
    mask[: int(base[1] - 40 * s), :] = 0                       # sky + tower: fireworks light changes there
    mask[:, max(0, int(base[0] - 170 * s)): int(base[0] + 170 * s)][: int(base[1] + 60 * s)] = 0
    mask[int(h * 0.80):, :] = 0                                 # foreground road with moving cars
    pts = cv2.goodFeaturesToTrack(refg, maxCorners=1200, qualityLevel=0.01, minDistance=9, mask=mask, blockSize=7)
    pts = pts.reshape(-1, 2).astype(np.float32)
    lk = dict(winSize=(41, 41), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01))
    Ms = np.zeros((n, 2, 3)); ok_flags = np.zeros(n, bool); ninl = np.zeros(n, int); err = np.zeros(n)
    def solve(g, guess):
        init = (pts @ guess[:, :2].T + guess[:, 2]).astype(np.float32)   # ref -> frame guess
        p1, st, _ = cv2.calcOpticalFlowPyrLK(refg, g, pts.reshape(-1, 1, 2), init.reshape(-1, 1, 2).copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
        p0, st2, _ = cv2.calcOpticalFlowPyrLK(g, refg, p1, pts.reshape(-1, 1, 2).copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
        fb = np.linalg.norm(p0.reshape(-1, 2) - pts, axis=1)
        good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0)
        if good.sum() < 40: return None, 0, 99.0
        Mf, inl = cv2.estimateAffinePartial2D(p1.reshape(-1, 2)[good], pts[good], method=cv2.RANSAC, ransacReprojThreshold=1.2, maxIters=3000, confidence=0.999)
        if Mf is None: return None, 0, 99.0
        k = int(inl.sum())
        res = np.linalg.norm((p1.reshape(-1, 2)[good][inl.ravel() == 1] @ Mf[:, :2].T + Mf[:, 2]) - pts[good][inl.ravel() == 1], axis=1)
        return Mf, k, float(np.sqrt((res ** 2).mean()))
    # walk outward from the reference frame in both directions, using the previous solution as the guess
    def sweep(order):
        guess = np.array([[1, 0, 0], [0, 1, 0]], np.float64)   # ref -> frame
        for i in order:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i) if False else None
            fr = frames[i]
            Mf, k, e = solve(prep(fr), guess)
            if Mf is not None and k >= 60:
                Ms[i] = Mf; ok_flags[i] = True; ninl[i] = k; err[i] = e
                guess = cv2.invertAffineTransform(Mf)
            else:
                ninl[i] = k; err[i] = e
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok: break
        frames.append(cv2.resize(fr, (w, h)) if fr.shape[:2] != (h, w) else fr)
    n = len(frames); Ms = Ms[:n]; ok_flags = ok_flags[:n]; ninl = ninl[:n]; err = err[:n]
    sweep(range(min(ref_idx, n - 1), n)); sweep(range(min(ref_idx, n - 1) - 1, -1, -1))
    # fill failures by interpolating parameters (tx, ty, scale, rot)
    par = np.zeros((n, 4))
    for i in range(n):
        if ok_flags[i]:
            a, b = Ms[i][0, 0], Ms[i][1, 0]
            par[i] = [Ms[i][0, 2], Ms[i][1, 2], np.hypot(a, b), np.arctan2(b, a)]
    idx = np.arange(n); good = np.where(ok_flags)[0]
    for c in range(4):
        par[:, c] = np.interp(idx, good, par[good, c])
    np.save(f"{W}/track_{name}.npy", par)
    print(f"{name}: frames {n}, pts {len(pts)}, ok {ok_flags.sum()}/{n}, failed {list(np.where(~ok_flags)[0][:30])}")
    print(f"   inliers median {int(np.median(ninl[ok_flags]))}, min {ninl[ok_flags].min()}, rms median {np.median(err[ok_flags]):.2f}px max {err[ok_flags].max():.2f}px")
    print(f"   tx range {par[:,0].min():+.1f}..{par[:,0].max():+.1f}  ty range {par[:,1].min():+.1f}..{par[:,1].max():+.1f}  scale {par[:,2].min():.4f}..{par[:,2].max():.4f}  rot {np.degrees(par[:,3].min()):+.2f}..{np.degrees(par[:,3].max()):+.2f} deg")
    d = np.diff(par[:, :2], axis=0)
    print(f"   frame-to-frame jitter: mean |d| {np.linalg.norm(d,axis=1).mean():.2f}px, p95 {np.percentile(np.linalg.norm(d,axis=1),95):.2f}px, max {np.linalg.norm(d,axis=1).max():.2f}px")
for name in (sys.argv[1:] or list(REFS)):
    run(name)
