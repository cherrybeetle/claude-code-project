"""Original soundtrack for the fireworks edit, synthesized from scratch (no samples).
120 BPM, A major / F# minor. The beat grid is anchored so the drop lands on the first ignition."""
import numpy as np, sys, json
from scipy import signal
from scipy.io import wavfile

SR = 48000
BEAT = 0.5
T0 = 161 / 30.0                    # drop = ignition frame of the first clip
END_BEAT = 75.0
TOTAL = T0 + END_BEAT * BEAT + 0.35
N = int(round(TOTAL * SR))
rng = np.random.default_rng(2027)

def bs(b): return int(round((T0 + b * BEAT) * SR))        # beat -> sample
def midi(m): return 440.0 * 2 ** ((m - 69) / 12.0)
def sos_f(x, kind, fc, order=2):
    sos = signal.butter(order, np.asarray(fc) / (SR / 2), btype=kind, output="sos")
    return signal.sosfilt(sos, x, axis=0)
def lp(x, fc, order=2): return sos_f(x, "low", min(fc, SR * 0.45), order)
def hp(x, fc, order=2): return sos_f(x, "high", fc, order)
def bp(x, lo, hi, order=2): return sos_f(x, "band", [lo, hi], order)
def fade(x, a=0.003, r=0.01):
    n = len(x); na, nr = min(int(a * SR), n // 2), min(int(r * SR), n // 2)
    e = np.ones(n)
    if na > 0: e[:na] = np.linspace(0, 1, na)
    if nr > 0: e[-nr:] *= np.linspace(1, 0, nr)
    return x * (e if x.ndim == 1 else e[:, None])
def st(x, pan=0.0):
    """mono -> stereo with constant-power pan (-1..1)."""
    a = (pan + 1) * np.pi / 4
    return np.stack([x * np.cos(a), x * np.sin(a)], axis=1)
def saw(freq, n, phase0=0.0):
    dt = np.broadcast_to(np.asarray(freq, float) / SR, (n,)).copy()
    ph = (phase0 + np.cumsum(dt)) % 1.0
    y = 2 * ph - 1
    m = ph < dt; t = ph[m] / dt[m]; y[m] -= (t + t - t * t - 1)
    m = ph > 1 - dt; t = (ph[m] - 1) / dt[m]; y[m] -= (t * t + t + t + 1)
    return y
def sine(freq, n, phase0=0.0):
    f = np.broadcast_to(np.asarray(freq, float), (n,))
    return np.sin(2 * np.pi * (phase0 + np.cumsum(f) / SR))
def supersaw(f, n, cents=17.0, voices=7, width=0.9):
    out = np.zeros((n, 2))
    offs = np.linspace(-1, 1, voices)
    for k, o in enumerate(offs):
        ff = f * 2 ** (o * cents / 1200.0)
        v = saw(ff, n, rng.random())
        amp = 1.0 if abs(o) < 1e-9 else 0.72
        out += st(v * amp, width * (o if k % 2 == 0 else -o))
    return out / np.sqrt(voices)
def sweep_lp(x, fc):
    """time-varying low-pass by crossfading a bank of static filters. fc: array (n,) in Hz."""
    cuts = [180, 360, 720, 1440, 2880, 5760, 11520]
    bank = np.stack([lp(x, c) for c in cuts])
    pos = np.clip(np.log2(np.maximum(fc, 1) / cuts[0]), 0, len(cuts) - 1)
    i0 = np.floor(pos).astype(int); i1 = np.minimum(i0 + 1, len(cuts) - 1); a = (pos - i0)
    idx = np.arange(len(x))
    a = a[:, None] if x.ndim == 2 else a
    return bank[i0, idx] * (1 - a) + bank[i1, idx] * a

KICK_S = []
BUS = {k: np.zeros((N, 2)) for k in ["kick", "drums", "sub", "bass", "pad", "lead", "arp", "keys", "fx", "tick"]}
SEND = {k: np.zeros((N, 2)) for k in ["rev", "bigrev", "delay"]}
def put(bus, s0, x, gain=1.0, rev=0.0, bigrev=0.0, delay=0.0):
    if x.ndim == 1: x = st(x)
    if s0 < 0: x = x[-s0:]; s0 = 0
    n = min(len(x), N - s0)
    if n <= 0: return
    BUS[bus][s0:s0 + n] += x[:n] * gain
    if rev: SEND["rev"][s0:s0 + n] += x[:n] * gain * rev
    if bigrev: SEND["bigrev"][s0:s0 + n] += x[:n] * gain * bigrev
    if delay: SEND["delay"][s0:s0 + n] += x[:n] * gain * delay

# ------------------------------------------------------------------ instruments
def kick():
    n = int(0.42 * SR); t = np.arange(n) / SR
    f = 47 + 135 * np.exp(-t / 0.024) + 60 * np.exp(-t / 0.006)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.15)
    click = hp(rng.standard_normal(n), 2500) * np.exp(-t / 0.0035) * 0.45
    knock = np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.018) * 0.35
    return fade(np.tanh(2.0 * (body + click + knock)) * 0.9, 0.0005, 0.03)
KICK = kick()
def clap():
    n = int(0.36 * SR); t = np.arange(n) / SR
    out = np.zeros((n, 2))
    for ch in range(2):
        nz = bp(rng.standard_normal(n), 850, 4200)
        env = np.zeros(n)
        for d in (0.0, 0.010 + 0.002 * ch, 0.021, 0.030):
            k = int(d * SR); env[k:] += np.exp(-(t[: n - k]) / 0.0065) * 0.8
        k = int(0.032 * SR); env[k:] += np.exp(-(t[: n - k]) / 0.085) * 0.75
        out[:, ch] = nz * env
    body = np.sin(2 * np.pi * (185 + 60 * np.exp(-t / 0.02)) * t) * np.exp(-t / 0.05) * 0.5
    out += st(body)
    return fade(out / np.abs(out).max(), 0.0005, 0.03)
CLAP = clap()
def snare(pitch=1.0):
    n = int(0.2 * SR); t = np.arange(n) / SR
    nz = bp(rng.standard_normal(n), 1200, 7000) * np.exp(-t / 0.055)
    tone = np.sin(2 * np.pi * 210 * pitch * t) * np.exp(-t / 0.045) * 0.7
    x = nz * 0.9 + tone
    return fade(x / np.abs(x).max(), 0.0005, 0.02)
def hat(open_=False):
    n = int((0.26 if open_ else 0.07) * SR); t = np.arange(n) / SR
    nz = hp(rng.standard_normal(n), 6200 if open_ else 7800, 4)
    # a little metallic ring
    ring = sum(np.sign(np.sin(2 * np.pi * f * t)) for f in (5210, 6830, 8170, 9440)) * 0.06
    env = np.exp(-t / (0.085 if open_ else 0.016))
    x = (nz + hp(ring, 6000)) * env
    return fade(x / np.abs(x).max(), 0.0005, 0.01)
def crash(dur=3.0):
    n = int(dur * SR); t = np.arange(n) / SR
    out = np.zeros((n, 2))
    for ch in range(2):
        nz = hp(rng.standard_normal(n), 2600, 2)
        out[:, ch] = nz * (0.75 * np.exp(-t / 0.75) + 0.25 * np.exp(-t / 0.12))
    return fade(out / np.abs(out).max(), 0.001, 0.2)
def impact(big=1.0):
    n = int(2.6 * SR); t = np.arange(n) / SR
    f = 33 + 52 * np.exp(-t / 0.11)
    sub = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / (0.55 * big))
    thud = lp(rng.standard_normal(n), 170, 4) * np.exp(-t / 0.22) * 2.2
    punch = bp(rng.standard_normal(n), 180, 1800) * np.exp(-t / 0.05) * 0.8
    rumble = bp(rng.standard_normal(n), 60, 400) * np.exp(-t / 0.9) * 0.5
    x = np.tanh(1.6 * (sub + thud * 0.5 + punch * 0.5 + rumble * 0.4))
    return fade(x, 0.0005, 0.3)
def sub_drop(dur=0.5):
    n = int(dur * SR); t = np.arange(n) / SR
    f = 30 + 70 * np.exp(-t / 0.16)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.3)
    return fade(np.tanh(1.5 * x), 0.002, 0.08)
def noise_riser(dur, f0=350, f1=9000, curve=2.2):
    n = int(dur * SR); t = np.linspace(0, 1, n)
    nz = np.stack([rng.standard_normal(n), rng.standard_normal(n)], axis=1)
    fc = f0 * (f1 / f0) ** (t ** 1.3)
    x = sweep_lp(hp(nz, 250), fc)
    x = x - sweep_lp(x, fc * 0.3) * 0.7
    return x * (t ** curve)[:, None]
def pitch_riser(dur, m0, m1):
    n = int(dur * SR); t = np.linspace(0, 1, n)
    f = midi(m0) * (midi(m1) / midi(m0)) ** (t ** 1.5)
    x = supersaw(f, n, cents=14, voices=5)
    trem = 0.6 + 0.4 * np.sin(2 * np.pi * np.cumsum(4 + 20 * t ** 2) / SR)
    return lp(x, 5000) * (trem * t ** 1.8)[:, None]
def tick(hi=True):
    n = int(0.09 * SR); t = np.arange(n) / SR
    f = 2350 if hi else 1760
    x = np.sin(2 * np.pi * f * t) * np.exp(-t / 0.007) + 0.5 * np.sin(2 * np.pi * f * 2.02 * t) * np.exp(-t / 0.0035)
    x += hp(rng.standard_normal(n), 4000) * np.exp(-t / 0.0015) * 0.5
    return fade(x / np.abs(x).max(), 0.0002, 0.01)
def pluck(m, dur=0.42, bright=1.0):
    n = int(dur * SR); t = np.arange(n) / SR
    f = midi(m)
    raw = supersaw(f, n, cents=11, voices=5, width=0.6) + st(saw(f / 2, n, rng.random()) * 0.35)
    fenv = np.exp(-t / 0.085)
    x = lp(raw, 7500 * bright) * fenv[:, None] + lp(raw, 1100) * (1 - fenv)[:, None]
    amp = (1 - np.exp(-t / 0.002)) * np.exp(-t / 0.2)
    return fade(x * amp[:, None], 0.001, 0.03)
def bell(m, dur=0.9, tau=0.28):
    n = int(dur * SR); t = np.arange(n) / SR
    f = midi(m)
    mod = np.sin(2 * np.pi * f * 3.01 * t) * (2.2 * np.exp(-t / 0.06) + 0.25)
    x = np.sin(2 * np.pi * f * t + mod) * np.exp(-t / tau)
    x += 0.3 * np.sin(2 * np.pi * f * 2 * t) * np.exp(-t / (tau * 0.6))
    return fade(x, 0.001, 0.05)
def keys(m, dur=2.2, tau=0.9):
    """soft electric-piano-like tone"""
    n = int(dur * SR); t = np.arange(n) / SR
    f = midi(m)
    mod = np.sin(2 * np.pi * f * t) * (1.5 * np.exp(-t / 0.25) + 0.25)
    x = np.sin(2 * np.pi * f * t + mod) * np.exp(-t / tau)
    x += 0.22 * np.sin(2 * np.pi * f * 4.0 * t + 0.3) * np.exp(-t / 0.09)          # tine
    x *= (1 - np.exp(-t / 0.004))
    trem = 1 + 0.12 * np.sin(2 * np.pi * 4.6 * t)
    return fade(np.stack([x * trem, x * (2 - trem)], axis=1) * 0.7, 0.001, 0.08)
def midbass(m, dur=0.21):
    n = int(dur * SR); t = np.arange(n) / SR
    f = midi(m)
    raw = saw(f, n, 0.0) + 0.6 * np.sign(np.sin(2 * np.pi * f * t)) * 0.6
    fenv = np.exp(-t / 0.05)
    x = lp(raw, 1500, 2) * fenv + lp(raw, 320, 2) * (1 - fenv)
    return fade(np.tanh(1.4 * x) * np.exp(-t / 0.3), 0.002, 0.02)
def sub_note(m, dur):
    n = int(dur * SR); t = np.arange(n) / SR
    x = np.sin(2 * np.pi * midi(m) * t)
    return fade(np.tanh(1.7 * x) * 0.8, 0.006, 0.03)
def crackle(dur, density=55.0):
    n = int(dur * SR)
    imp = (rng.random(n) < density / SR) * rng.uniform(0.3, 1.0, n) * rng.choice([-1, 1], n)
    k = np.exp(-np.arange(int(0.004 * SR)) / (0.0009 * SR))
    x = signal.fftconvolve(imp, k)[:n]
    x = bp(x, 1800, 9000)
    pans = lp(rng.standard_normal(n), 3.0)
    pans = pans / (np.abs(pans).max() + 1e-9)
    a = (pans + 1) * np.pi / 4
    return np.stack([x * np.cos(a), x * np.sin(a)], axis=1)

# ------------------------------------------------------------------ harmony
CH = {
    "vi": dict(sub=30, bass=42, pad=[54, 57, 61, 64, 69], arp=[78, 81, 85, 88]),
    "IV": dict(sub=38, bass=50, pad=[50, 57, 61, 64, 66], arp=[74, 78, 81, 85]),
    "I":  dict(sub=33, bass=45, pad=[52, 57, 59, 61, 64], arp=[76, 81, 83, 85]),
    "V":  dict(sub=28, bass=40, pad=[52, 56, 59, 64, 66], arp=[76, 80, 83, 88]),
}
LEAD = {
    "vi": [(0, 73), (3, 76), (6, 78), (8, 76), (11, 73), (14, 76)],
    "IV": [(0, 78), (3, 76), (6, 73), (8, 69), (11, 71), (14, 73)],
    "I":  [(0, 76), (3, 73), (6, 76), (8, 81), (11, 78), (14, 76)],
    "V":  [(0, 71), (3, 73), (6, 76), (8, 78), (11, 80), (14, 83)],
    "V2": [(0, 71), (3, 73), (6, 76), (8, 80), (10, 83), (12, 85), (14, 88)],
}
STEP = BEAT / 4.0
def step_s(bar_beat, step): return bs(bar_beat + step * 0.25)

def pad_chord(name, b0, b1, gain=1.0, fc0=2600, fc1=2600, attack=0.03, release=0.12, rev=0.25):
    s0, s1 = bs(b0), bs(b1); n = s1 - s0 + int(release * SR)
    x = np.zeros((n, 2))
    for m in CH[name]["pad"]:
        x += supersaw(midi(m), n, cents=16, voices=7)
    x += supersaw(midi(CH[name]["pad"][0] - 12), n, cents=9, voices=3) * 0.5
    fc = np.linspace(fc0, fc1, n)
    x = sweep_lp(x, fc) / 2.6
    e = np.ones(n); na = int(attack * SR); nr = int(release * SR)
    e[:na] = np.linspace(0, 1, na); e[-nr:] = np.linspace(1, 0, nr)
    put("pad", s0, x * e[:, None], gain, rev=rev)

def drum_bar(b0, kick_steps=(0, 4, 8, 12), clap_steps=(4, 12), hats=True, open_hats=True, gain=1.0, extra16=False):
    for s in kick_steps:
        put("kick", step_s(b0, s), KICK, 0.95 * gain); KICK_S.append(step_s(b0, s))
    for s in clap_steps: put("drums", step_s(b0, s), CLAP, 0.36 * gain, rev=0.22)
    if hats:
        for s in range(16):
            if open_hats and s % 4 == 2:
                put("drums", step_s(b0, s), st(hat(True), 0.25), 0.13 * gain, rev=0.08)
            else:
                v = [0.42, 0.20, 0.0, 0.30][s % 4]
                if extra16: v = max(v, 0.26)
                if v > 0: put("drums", step_s(b0, s) + int(rng.uniform(-0.002, 0.002) * SR), st(hat(False), -0.2 + 0.4 * (s % 2)), 0.11 * v / 0.42 * gain)
def bass_bar(name, b0, gain=1.0):
    c = CH[name]
    put("sub", bs(b0), sub_note(c["sub"], 4 * BEAT - 0.02), 0.50 * gain)
    for s in (2, 6, 10, 14):
        put("bass", step_s(b0, s), midbass(c["bass"]), 0.36 * gain)
    put("bass", step_s(b0, 15), midbass(c["bass"] + 12, 0.1), 0.2 * gain)
def lead_bar(key, b0, gain=1.0, octave=False, bright=1.0):
    for s, m in LEAD[key]:
        p = pluck(m, bright=bright)
        put("lead", step_s(b0, s), p, 0.40 * gain, rev=0.22, delay=0.30)
        if octave:
            put("lead", step_s(b0, s), pluck(m + 12, dur=0.3, bright=bright), 0.17 * gain, rev=0.3, delay=0.25)
def arp_bar(name, b0, gain=1.0):
    notes = CH[name]["arp"]; order = [0, 1, 2, 3, 2, 1, 0, 1, 2, 3, 2, 1, 0, 1, 2, 3]
    for s in range(16):
        m = notes[order[s]]
        put("arp", step_s(b0, s), st(bell(m, 0.5, 0.16), rng.uniform(-0.75, 0.75)), 0.11 * gain * (1.0 if s % 2 == 0 else 0.7), rev=0.5, delay=0.2)
def snare_roll(hits, gain0, gain1, pitch0=1.0, pitch1=1.25, rev=0.2):
    for i, b in enumerate(hits):
        a = i / max(1, len(hits) - 1)
        put("drums", bs(b), snare(pitch0 + (pitch1 - pitch0) * a), gain0 + (gain1 - gain0) * a, rev=rev)
def rev_crash(b_end, dur=1.0, gain=0.3):
    c = crash(dur + 0.4)[: int(dur * SR)][::-1]
    c = c * (np.linspace(0, 1, len(c)) ** 2.5)[:, None]
    put("fx", bs(b_end) - len(c), c, gain, rev=0.15)

# ------------------------------------------------------------------ arrangement
b_start = -T0 / BEAT                                   # beat position of t=0 (about -10.73)
# ---- intro
pad_chord("IV", b_start, -6, gain=0.55, fc0=260, fc1=900, attack=1.3, release=0.05, rev=0.4)
pad_chord("V", -6, -1, gain=0.62, fc0=900, fc1=3600, attack=0.05, release=0.03, rev=0.4)
for b, m in [(-10, 73), (-9, 76), (-8, 78), (-7, 76), (-6, 80), (-5, 83), (-4, 85), (-3, 88)]:
    put("keys", bs(b), keys(m, 2.0, 0.8), 0.20, rev=0.25, bigrev=0.4, delay=0.25)
for i, b in enumerate(range(-10, -1)):
    put("tick", bs(b), st(tick(i % 2 == 0), -0.15 if i % 2 == 0 else 0.15), 0.20 + 0.012 * i, rev=0.3)
for b in (-2.5, -1.5):
    put("tick", bs(b), st(tick(False), 0.0), 0.16, rev=0.3)
for b, m in [(-7, 57), (-5, 57), (-3, 57)]:            # the "3, 2, 1" count hits
    put("fx", bs(b), impact(0.5), 0.34, bigrev=0.25)
    put("keys", bs(b), st(bell(m + 24, 1.6, 0.5)), 0.16, bigrev=0.6)
put("fx", bs(-6), noise_riser(5 * BEAT, 300, 9000), 0.22, rev=0.2)
put("fx", bs(-4), pitch_riser(3 * BEAT, 57, 81), 0.12, rev=0.3)
snare_roll([-3, -2.75, -2.5, -2.25] + [-2 + i * 0.125 for i in range(8)], 0.10, 0.34)
put("fx", bs(-1), sub_drop(0.5), 0.30)
rev_crash(0, 0.45, 0.20)

# ---- drop 1 (8 bars)
prog = ["vi", "IV", "I", "V"]
def drop(b0, bars, final=False):
    for k in range(bars):
        name = prog[k % 4]; bb = b0 + 4 * k
        last = (k == bars - 1)
        second = k >= 4 or final
        ks = (0, 4, 8, 12)
        if last: ks = (0, 4, 8) if not final else (0, 4, 8, 12, 14)
        drum_bar(bb, kick_steps=ks, extra16=second, gain=1.0)
        bass_bar(name, bb, gain=1.0 if not last else 0.9)
        pad_chord(name, bb, bb + 4, gain=0.70 if not final else 0.78, fc0=3800 if not second else 5200, fc1=4600 if not second else 6500, rev=0.25)
        key = "V2" if (name == "V" and k == bars - 1 and not final) else name
        lead_bar(key, bb, gain=1.0, octave=second, bright=1.0 if not second else 1.15)
        if second: arp_bar(name, bb, gain=1.0 if final else 0.85)
drop(0, 8)
put("fx", bs(0), impact(1.0), 0.80, bigrev=0.2); put("fx", bs(0), crash(3.0), 0.30, rev=0.2)
put("fx", bs(16), impact(1.0), 0.70, bigrev=0.25); put("fx", bs(16), crash(3.2), 0.32, rev=0.2)
snare_roll([15, 15.25, 15.5, 15.75], 0.14, 0.32); rev_crash(16, 0.9, 0.22)
put("fx", bs(28), noise_riser(4 * BEAT, 500, 10000), 0.20, rev=0.2)
snare_roll([30, 30.25, 30.5, 30.75] + [31 + i * 0.125 for i in range(8)], 0.12, 0.36)
rev_crash(32, 1.0, 0.26)

# ---- breakdown (2 bars): the white burst rings out into smoke
put("fx", bs(32), impact(1.25), 0.95, bigrev=0.35); put("fx", bs(32), crash(3.6), 0.34, rev=0.3, bigrev=0.3)
pad_chord("IV", 32, 36, gain=0.50, fc0=2400, fc1=900, attack=0.02, release=0.2, rev=0.5)
pad_chord("vi", 36, 40, gain=0.50, fc0=900, fc1=1300, attack=0.2, release=0.2, rev=0.5)
put("sub", bs(32), sub_note(38, 4 * BEAT - 0.05), 0.30); put("sub", bs(36), sub_note(30, 4 * BEAT - 0.05), 0.30)
for i, (b, m) in enumerate([(32, 78), (34, 76), (36, 73), (38, 76), (39, 78)]):
    put("lead", bs(b), pluck(m, 0.6, 0.8), 0.30, rev=0.3, bigrev=0.5, delay=0.45)
ar = {32: [62, 66, 69, 73, 76, 73, 69, 66], 36: [54, 61, 64, 69, 73, 69, 64, 61]}
for b0, notes in ar.items():
    for i, m in enumerate(notes):
        put("keys", bs(b0 + i * 0.5), keys(m + 12, 1.6, 0.6), 0.20, rev=0.3, bigrev=0.35, delay=0.2)
put("fx", bs(33), crackle(3.2, 40) * np.linspace(1, 0, int(3.2 * SR))[:, None] ** 1.5, 0.22, rev=0.4)

# ---- build (2 bars)
pad_chord("IV", 40, 44, gain=0.55, fc0=900, fc1=2200, attack=0.1, release=0.05, rev=0.4)
pad_chord("V", 44, 47.5, gain=0.66, fc0=2200, fc1=6500, attack=0.02, release=0.02, rev=0.4)
put("sub", bs(40), sub_note(38, 4 * BEAT - 0.05), 0.34); put("sub", bs(44), sub_note(28, 3.5 * BEAT - 0.05), 0.36)
for b in (40, 41, 42, 43, 44, 45, 46, 47):
    put("kick", bs(b), lp(KICK, 300 + 500 * (b - 40)), 0.50 + 0.05 * (b - 40)); KICK_S.append(bs(b))
snare_roll([40, 41, 42, 43, 44, 44.5, 45, 45.5] + [46 + i * 0.25 for i in range(4)] + [47 + i * 0.125 for i in range(4)], 0.10, 0.40, 1.0, 1.4)
for i, m in enumerate([62, 66, 69, 73, 76, 78, 81, 85, 64, 68, 71, 76, 80, 83, 88]):
    put("keys", bs(40 + i * 0.5), keys(m + 12, 0.9, 0.35), 0.16 + 0.006 * i, rev=0.3, delay=0.2)
put("fx", bs(40), noise_riser(7.5 * BEAT, 300, 12000, 2.0), 0.30, rev=0.2)
put("fx", bs(43), pitch_riser(4.5 * BEAT, 52, 88), 0.15, rev=0.3)
put("fx", bs(47.5), sub_drop(0.25), 0.28)
rev_crash(48, 0.25, 0.22)

# ---- final drop (4 bars)
drop(48, 4, final=True)
put("fx", bs(48), impact(1.4), 1.0, bigrev=0.3); put("fx", bs(48), crash(3.6), 0.36, rev=0.25, bigrev=0.2)
put("fx", bs(56), crash(2.6), 0.26, rev=0.2); put("fx", bs(56), impact(0.8), 0.5, bigrev=0.2)
put("fx", bs(49), crackle(3.4, 70) * (np.linspace(1, 0.2, int(3.4 * SR))[:, None]), 0.16, rev=0.3)
snare_roll([62, 62.25, 62.5, 62.75, 63, 63.125, 63.25, 63.375, 63.5, 63.625, 63.75, 63.875], 0.14, 0.38, 1.0, 1.3)
rev_crash(64, 0.9, 0.24)

# ---- outro: resolve to the tonic and let it ring
put("fx", bs(64), impact(1.3), 0.90, bigrev=0.4); put("fx", bs(64), crash(4.0), 0.30, rev=0.3, bigrev=0.3)
pad_chord("I", 64, 73.5, gain=0.60, fc0=3800, fc1=350, attack=0.02, release=1.4, rev=0.6)
put("sub", bs(64), fade(sub_note(33, 5.0), 0.01, 3.0), 0.34)
for i, (b, m) in enumerate([(64, 69), (65, 76), (66, 83), (67, 85), (68, 88), (70, 93)]):
    put("keys", bs(b), keys(m, 3.0, 1.3), 0.22, rev=0.3, bigrev=0.5, delay=0.3)
for s, m in [(0, 76), (3, 73), (6, 76), (8, 81)]:
    put("lead", step_s(64, s), pluck(m, 0.6, 0.9), 0.30, rev=0.3, bigrev=0.4, delay=0.4)
cr = crackle(5.5, 60); env = np.interp(np.arange(len(cr)) / SR, [0, 0.4, 2.5, 5.5], [0.3, 1.0, 0.6, 0.0])
put("fx", bs(64.5), cr * env[:, None], 0.20, rev=0.35)
for i, b in enumerate(range(67, 74)):
    put("tick", bs(b), st(tick(i % 2 == 0), -0.15 if i % 2 == 0 else 0.15), 0.17 * (1 - i / 8.0), rev=0.4)

# ------------------------------------------------------------------ sidechain, effects, mix
kick_times = []
def collect_kicks():
    # every place a kick was put: detect from the kick bus onsets
    env = np.abs(BUS["kick"]).max(axis=1)
    thr = 0.25; above = env > thr
    idx = np.where(above[1:] & ~above[:-1])[0]
    last = -99999; out = []
    for i in idx:
        if i - last > 0.2 * SR: out.append(i); last = i
    return out
kick_times = sorted(KICK_S)
def sidechain(depth, tau=0.115, pre=0.008):
    e = np.ones(N); L = int(0.5 * SR); t = np.arange(L) / SR
    shape = depth * np.exp(-t / tau)
    npre = int(pre * SR)
    for k in kick_times:
        a = max(0, k - npre)
        e[a:k] = np.minimum(e[a:k], 1 - depth * np.linspace(0, 1, k - a))
        n = min(L, N - k)
        e[k:k + n] = np.minimum(e[k:k + n], 1 - shape[:n])
    return e[:, None]
BUS["sub"] *= sidechain(0.92, 0.10)
BUS["bass"] *= sidechain(0.75, 0.09)
BUS["pad"] *= sidechain(0.72, 0.13)
BUS["lead"] *= sidechain(0.30, 0.10)
BUS["arp"] *= sidechain(0.30, 0.10)

def make_ir(rt60, seed, pre=0.018, bright=1.0):
    r = np.random.default_rng(seed)
    n = int(rt60 * 1.25 * SR); t = np.arange(n) / SR
    ir = np.zeros((n, 2))
    for lo, hi, k in [(90, 400, 1.05), (400, 1600, 1.0), (1600, 5000, 0.72 * bright), (5000, 14000, 0.42 * bright)]:
        nz = np.stack([r.standard_normal(n), r.standard_normal(n)], axis=1)
        ir += bp(nz, lo, hi) * np.exp(-6.91 * t / (rt60 * k))[:, None]
    ir *= (1 - np.exp(-t / 0.012))[:, None]              # soft onset (diffusion)
    ir = np.vstack([np.zeros((int(pre * SR), 2)), ir])
    return ir / np.sqrt((ir ** 2).sum(axis=0).mean())
def convolve(x, ir):
    return np.stack([signal.fftconvolve(x[:, c], ir[:, c])[:N] for c in range(2)], axis=1)
rev = convolve(hp(SEND["rev"], 180), make_ir(1.7, 11)) * 0.115
bigrev = convolve(hp(SEND["bigrev"], 140), make_ir(4.2, 23, pre=0.03, bright=0.8)) * 0.105
# ping-pong delay, dotted eighth
D = int(0.375 * SR); dl = np.zeros((N, 2)); src = lp(hp(SEND["delay"], 300), 6000)
g = 1.0
for k in range(1, 7):
    g *= 0.52
    sh = k * D
    if sh >= N: break
    ch = k % 2
    dl[sh:, ch] += src[: N - sh].mean(axis=1) * g * 1.3
    dl[sh:, 1 - ch] += src[: N - sh].mean(axis=1) * g * 0.35
rev += convolve(dl, make_ir(1.7, 31)) * 0.03
wet = ((rev + bigrev) * sidechain(0.25, 0.12) + dl * 0.55) * 3.0

DRIVE, OUTG = 0.72, 0.90
GAIN = {"kick": 1.0, "drums": 1.8, "sub": 0.62, "bass": 3.0, "pad": 0.85, "lead": 2.2, "arp": 1.8, "keys": 1.35, "fx": 1.0, "tick": 1.2}
BUS["pad"] = hp(BUS["pad"], 160); BUS["lead"] = hp(BUS["lead"], 220); BUS["keys"] = hp(BUS["keys"], 180)
BUS["sub"] = lp(BUS["sub"], 170, 4)
mix = sum(BUS[k] * GAIN[k] for k in BUS) + wet
# hard gap before each drop: the tower goes dark / half-beat of air
def gate(b0, b1, floor=0.0, keep=("fx",)):
    pass
# master: gentle glue + soft clip
def soft_clip(x, drive=1.0):
    return np.tanh(x * drive) / np.tanh(drive)
mix = hp(mix, 26, 2)
mix = mix + 0.2 * hp(mix, 3500, 1)          # gentle air shelf
peak = np.abs(mix).max()
ref = np.percentile(np.abs(mix), 99.9)          # set level by the body of the mix, let rare peaks saturate
mix = np.tanh(mix / ref * DRIVE) * OUTG
# fades
fi = int(0.02 * SR); mix[:fi] *= np.linspace(0, 1, fi)[:, None]
fo = int(1.6 * SR); mix[-fo:] *= (np.linspace(1, 0, fo) ** 1.5)[:, None]

out = sys.argv[1] if len(sys.argv) > 1 else "audio/music.wav"
wavfile.write(out, SR, (np.clip(mix, -1, 1) * 32767).astype(np.int16))
def rms_db(x, b0, b1):
    seg = x[bs(b0):bs(b1)]
    return 20 * np.log10(np.sqrt((seg ** 2).mean()) + 1e-12)
print("length %.2fs  premaster peak %.2f  p99.9 %.2f  kicks %d" % (N / SR, peak, ref, len(kick_times)))
print("bus RMS dB in drop1 (beats 16-32):", {k: round(rms_db(BUS[k], 16, 32), 1) for k in BUS}, "wet", round(rms_db(wet, 16, 32), 1))
print("section RMS dB of master: intro %.1f | drop1 %.1f | breakdown %.1f | build %.1f | final %.1f | outro %.1f" % (
    rms_db(mix, b_start, -1), rms_db(mix, 0, 32), rms_db(mix, 32, 40), rms_db(mix, 40, 48), rms_db(mix, 48, 64), rms_db(mix, 64, 72)))
json.dump({"T0": T0, "BEAT": BEAT, "END_BEAT": END_BEAT, "kicks": [k / SR for k in kick_times]}, open("work/music_meta.json", "w"))
