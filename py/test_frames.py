import sys; sys.path.insert(0, "py")
from core import *
tests = [("9272", 240), ("9274", 350), ("9274", 526), ("9275", 232), ("9278", 6), ("9283", 190)]
rows = []
for wn in ("W", "M", "C"):
    row = []
    for name, i in tests:
        im = grade(warp(name, i, WIN[wn]))
        im = (im * 255 + 0.5).astype(np.uint8)
        row.append(cv2.resize(im, (405, 720), interpolation=cv2.INTER_AREA))
    rows.append(np.hstack(row))
cv2.imwrite("preview/test_framing.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
# full-res crops to judge sharpness
for name, i, wn in [("9274", 350, "C"), ("9275", 232, "C"), ("9283", 190, "M"), ("9274", 526, "M")]:
    im = (grade(warp(name, i, WIN[wn])) * 255 + 0.5).astype(np.uint8)
    cv2.imwrite(f"preview/test_full_{name}_{i}_{wn}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])
print("ok")
