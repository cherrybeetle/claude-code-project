"""Post effects and typography for the edit."""
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

def text_mask(lines, W=1080, H=1920, ss=2):
    """Alpha mask (float32 0..1) of centered, letter-spaced lines.
    lines: dicts with text, font (path), size (px), tracking (em), y (baseline px), alpha."""
    img = Image.new("L", (W * ss, H * ss), 0)
    d = ImageDraw.Draw(img)
    for ln in lines:
        size = ln["size"] * ss
        font = ImageFont.truetype(ln["font"], int(round(size)))
        tr = ln.get("tracking", 0.0) * size
        text = ln["text"]
        widths = [font.getlength(ch) for ch in text]
        total = sum(widths) + tr * (len(text) - 1)
        x = (W * ss - total) / 2 + ln.get("dx", 0) * ss
        for ch, w in zip(text, widths):
            d.text((x, ln["y"] * ss), ch, font=font, fill=int(255 * ln.get("alpha", 1.0)), anchor="ls")
            x += w + tr
        if ln.get("rule"):                       # thin horizontal rule under the line: (width px, offset px, thickness px)
            rw, off, th = ln["rule"]
            y0 = (ln["y"] + off) * ss
            d.rectangle([(W * ss - rw * ss) / 2, y0, (W * ss + rw * ss) / 2, y0 + max(1, th * ss)], fill=int(255 * ln.get("alpha", 1.0) * 0.8))
    m = np.asarray(img, np.float32) / 255.0
    if ss > 1: m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
    return m

def comp_text(x, mask, opacity=1.0, color=(1.0, 0.985, 0.955), glow=0.35, shadow=0.25):
    """Composite a text mask onto float BGR image x (0..1). color is RGB."""
    if opacity <= 0: return x
    a = (mask * opacity)[..., None]
    col = np.array(color[::-1], np.float32)
    if shadow > 0:                               # soft dark halo keeps thin letters readable over sparks
        sh = cv2.GaussianBlur(mask, (0, 0), 14) * opacity * shadow
        x = x * (1 - np.clip(sh, 0, 1)[..., None])
    if glow > 0:
        g = cv2.GaussianBlur(mask, (0, 0), 9) * opacity * glow
        x = 1 - (1 - x) * (1 - np.clip(g, 0, 1)[..., None] * col)
    return x * (1 - a) + col * a

def flash(x, amount, tint=(1.0, 1.0, 1.0)):
    """Screen a tinted white over the frame (amount 0..1). tint is RGB."""
    if amount <= 1e-3: return x
    t = np.array(tint[::-1], np.float32) * amount
    return 1 - (1 - x) * (1 - t)

def rgb_split(x, eps):
    """Radial chromatic aberration: scale red out and blue in by eps around the frame centre."""
    if abs(eps) < 2e-4: return x
    h, w = x.shape[:2]; cx, cy = w / 2, h / 2
    out = x.copy()
    for ch, k in ((2, 1 + eps), (0, 1 - eps)):
        M = np.array([[k, 0, cx * (1 - k)], [0, k, cy * (1 - k)]], np.float32)
        out[..., ch] = cv2.warpAffine(x[..., ch], M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return out

def streak(x, amount=0.35, thresh=0.72, length=90, tint=(0.55, 0.75, 1.0)):
    """Anamorphic-style horizontal streak from the brightest highlights (screen blend)."""
    if amount <= 1e-3: return x
    h, w = x.shape[:2]
    small = cv2.resize(x, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    l = small.max(axis=2)
    hl = np.clip(l - thresh, 0, None) / (1 - thresh)
    k = max(3, int(length / 4) | 1)
    s = cv2.blur(hl, (k, 1)); s = cv2.blur(s, (k, 1)); s = cv2.GaussianBlur(s, (0, 0), sigmaX=k / 3, sigmaY=0.8)
    s = cv2.resize(s, (w, h), interpolation=cv2.INTER_LINEAR)
    t = np.array(tint[::-1], np.float32)
    return 1 - (1 - x) * (1 - np.clip(s * amount * 4.0, 0, 1)[..., None] * t)

_grain = None
def grain(x, n, sigma=0.016):
    """Film grain: weaker in bright areas, cycled from a small bank of tiles."""
    global _grain
    h, w = x.shape[:2]
    if _grain is None or _grain.shape[1:3] != (h, w):
        r = np.random.default_rng(7)
        bank = []
        for i in range(12):
            g = r.standard_normal((h, w)).astype(np.float32)
            g = cv2.GaussianBlur(g, (0, 0), 0.7)
            bank.append(g / g.std())
        _grain = np.stack(bank)
    g = _grain[(n * 5) % len(_grain)]
    if (n // len(_grain)) % 2: g = g[::-1, ::-1]
    luma = x[..., 0] * 0.114 + x[..., 1] * 0.587 + x[..., 2] * 0.299
    amp = sigma * (0.35 + 0.65 * (1 - np.clip(luma, 0, 1)) ** 1.5)
    return x + (g * amp)[..., None]

def unsharp(u8, amount=0.5, sigma=1.4):
    if amount <= 0: return u8
    b = cv2.GaussianBlur(u8, (0, 0), sigma)
    return cv2.addWeighted(u8, 1 + amount, b, -amount, 0)
