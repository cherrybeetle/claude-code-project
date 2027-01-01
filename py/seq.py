"""Contact sheet of consecutive frames from a video: seq.py video out.jpg cols a-b[/step] [a-b ...] [--crop x,y,w,h] [--tw N]"""
import sys, subprocess, numpy as np, cv2
args = sys.argv[1:]
crop = None; tw = 216
if "--crop" in args:
    i = args.index("--crop"); crop = [int(v) for v in args[i + 1].split(",")]; del args[i:i + 2]
if "--tw" in args:
    i = args.index("--tw"); tw = int(args[i + 1]); del args[i:i + 2]
video, out, cols = args[0], args[1], int(args[2])
frames = []
for spec in args[3:]:
    rng, st = (spec.split("/") + ["1"])[:2]; a, b = rng.split("-")
    frames += list(range(int(a), int(b) + 1, int(st)))
sel = "+".join(f"eq(n\\,{n})" for n in frames)
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-vf", f"select={sel}", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
fr = np.frombuffer(raw, np.uint8).reshape(-1, 1920, 1080, 3)
assert len(fr) == len(frames), (len(fr), len(frames))
cells = []
for n, im in zip(frames, fr):
    if crop: x, y, w, h = crop; im = im[y:y + h, x:x + w]
    th = int(round(tw * im.shape[0] / im.shape[1]))
    im = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
    cv2.putText(im, str(n), (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 255, 120), 2, cv2.LINE_AA)
    cells.append(im)
while len(cells) % cols: cells.append(np.zeros_like(cells[0]))
cv2.imwrite(out, np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
print(out, len(frames))
