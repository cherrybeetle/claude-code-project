"""Contact sheets of stabilized/graded frames: python3 py/sheet.py out.jpg WIN COLS clip:a-b/step clip:f0,f1,..."""
import sys, numpy as np, cv2
sys.path.insert(0, "py")
from core import *
out, win, cols = sys.argv[1], sys.argv[2], int(sys.argv[3])
tw, th = 216, 384
cells = []
for spec in sys.argv[4:]:
    name, fr = spec.split(":")
    if "-" in fr:
        rng, st = (fr.split("/") + ["1"])[:2]
        a, b = rng.split("-")
        frames = list(range(int(a), int(b) + 1, int(st)))
    else:
        frames = [int(v) for v in fr.split(",")]
    for f in frames:
        img = (grade(warp(name, f, WIN[win], tw * 2, th * 2)) * 255).astype(np.uint8)
        img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.putText(img, f"{name}:{f}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cells.append(img)
rows = []
for r in range(0, len(cells), cols):
    row = cells[r:r + cols]
    while len(row) < cols: row.append(np.zeros_like(cells[0]))
    rows.append(np.hstack(row))
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
print(out, len(cells))
