"""Checks on the finished file: structure, cut positions, flash/impact sync, loudness."""
import sys, json, subprocess, numpy as np
sys.path.insert(0, "py")
f = sys.argv[1]
pr = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-count_frames", "-of", "json", f], capture_output=True, text=True).stdout)
for s in pr["streams"]:
    if s["codec_type"] == "video":
        print("video:", s["codec_name"], s["profile"], f'{s["width"]}x{s["height"]}', s["pix_fmt"], "fps", s["avg_frame_rate"], "frames", s.get("nb_read_frames"), "dur", s.get("duration"),
              "color", s.get("color_space"), s.get("color_transfer"), s.get("color_primaries"), s.get("color_range"), "rotation", [d.get("rotation") for d in s.get("side_data_list", [])])
    else:
        print("audio:", s["codec_name"], s.get("profile"), s["sample_rate"], "ch", s["channels"], "dur", s.get("duration"), "bitrate", s.get("bit_rate"))
print("container: dur", pr["format"]["duration"], "size %.1f MB" % (int(pr["format"]["size"]) / 1e6), "bitrate %.1f Mbps" % (int(pr["format"]["bit_rate"]) / 1e6))
# decode small gray frames
w, h = 135, 240
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f, "-vf", f"scale={w}:{h}:flags=area,format=gray", "-f", "rawvideo", "-"], capture_output=True).stdout
fr = np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)
n = len(fr); print("decoded frames:", n)
luma = fr.mean(axis=(1, 2))
diff = np.abs(np.diff(fr, axis=0)).mean(axis=(1, 2))               # diff[i] = change from frame i to i+1
import render as R
cuts = R.CUTS[1:]
med = np.median(diff)
missing = [c for c in cuts if diff[c - 1] < 2.2 * max(np.median(diff[max(0, c - 8):c - 1]), 0.15)]
print("intended cuts: %d; cuts without a clear picture change at that exact frame: %s" % (len(cuts), missing))
# strongest unexpected changes
order = np.argsort(diff)[::-1]
unexp = [(int(i + 1), round(float(diff[i]), 1)) for i in order[:60] if (i + 1) not in cuts][:8]
print("largest frame-to-frame changes NOT at a cut (frame, mean abs diff):", unexp)
print("flash frames: luma at hits:", {k: [round(float(luma[k + d]), 0) for d in (-1, 0, 1, 2, 4)] for k in sorted(R.HITS)})
print("first/last frame luma: %.1f %.1f ; black frames (luma<2): %s" % (luma[0], luma[-1], [int(i) for i in np.where(luma < 2)[0]][:12]))
# audio
a = subprocess.run(["ffmpeg", "-v", "error", "-i", f, "-vn", "-ac", "1", "-ar", "48000", "-f", "f32le", "-"], capture_output=True).stdout
x = np.frombuffer(a, np.float32); sr = 48000
print("audio samples %d = %.3f s" % (len(x), len(x) / sr))
from scipy import signal
lo = signal.sosfilt(signal.butter(4, 150 / (sr / 2), output="sos"), x)
env = np.sqrt(signal.convolve(lo ** 2, np.ones(240) / 240, mode="same"))
for k in sorted(R.HITS):
    t = k / 30.0; i0 = int((t - 0.25) * sr); seg = env[i0:int((t + 0.25) * sr)]
    d = np.diff(seg); on = i0 + int(np.argmax(d))                      # steepest rise of low-band energy near the hit
    print("hit frame %4d (%.3fs): steepest low-band rise at %.3fs -> audio %+.0f ms vs picture" % (k, t, on / sr, (on / sr - t) * 1000))
r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", f, "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
tail = [l.strip() for l in r.splitlines() if any(k in l for k in ("I:", "LRA:", "Peak:"))][-3:]
print("loudness:", " | ".join(tail))
