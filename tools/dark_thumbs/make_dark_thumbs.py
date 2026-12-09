"""Make the dark-mode versions of the research thumbnails.

    python3 tools/dark_thumbs/make_dark_thumbs.py            # all thumbnails
    python3 tools/dark_thumbs/make_dark_thumbs.py Iris DTWM  # only these
    (add --debug to print the detected regions)

Reads research/thumb/<name>.jpg, writes research/thumb/dark/<name>.jpg.
After regenerating one, bump the ?v= of its dark <source> in index.html.

How it works:
- Photo-like regions (photos, video frames, depth maps, spectrograms) are found as big,
  colour-rich blobs, split into rectangles by XY-cut, and kept unchanged.
- Everything else gets its Lab lightness flipped onto the dark background (#111a2e), so white
  becomes dark and black text becomes light. Saturated colours keep their lightness unless that
  would make them darker (yellow bars stay yellow, dark blue text gets lighter).
- overrides.json (next to this script) fixes images the detection gets wrong:
    {"name": {"auto": false,                       # no photo detection, convert everything
              "keep": [[x0, y0, x1, y1, radius]],  # keep these rectangles unchanged
              "recolor": [[x0, y0, x1, y1]]}}      # force-convert these rectangles
  Coordinates are in the 800x600 thumbnail.
"""
import sys, os, json
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

BG = np.array([0x11, 0x1a, 0x2e]) / 255.0
L_TXT = 93.0

M = np.array([[0.4124564, 0.3575761, 0.1804375],
              [0.2126729, 0.7151522, 0.0721750],
              [0.0193339, 0.1191920, 0.9503041]])
Minv = np.linalg.inv(M)
WHITE = np.array([0.95047, 1.0, 1.08883])

def srgb2lin(c): return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
def lin2srgb(c): return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055)

def rgb2lab(rgb):
    xyz = srgb2lin(rgb) @ M.T / WHITE
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)

def lab2rgb(lab):
    fy = (lab[..., 0] + 16) / 116
    fx = fy + lab[..., 1] / 500
    fz = fy - lab[..., 2] / 200
    f = np.stack([fx, fy, fz], -1)
    xyz = np.where(f ** 3 > 216 / 24389, f ** 3, (116 * f - 16) / (24389 / 27)) * WHITE
    return np.clip(lin2srgb(xyz @ Minv.T), 0, 1)

BG_LAB = rgb2lab(BG[None, None])[0, 0]

def smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

def recolor(rgb):
    lab = rgb2lab(rgb)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(a, b)
    Lf = BG_LAB[0] + (L_TXT - BG_LAB[0]) * (1 - L / 100.0)
    s = smooth(C, 18, 45)                                  # saturated -> don't darken
    Lo = Lf * (1 - s) + np.maximum(L, Lf) * s
    w = smooth(L, 60, 100) * (1 - s)                       # background-like -> tint towards BG
    out = np.stack([Lo, a + w * BG_LAB[1], b + w * BG_LAB[2]], -1)
    return lab2rgb(out)

def entropy(px):
    q = (px * 15.999).astype(int)
    code = q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2]
    h = np.bincount(code, minlength=4096).astype(float)
    p = h[h > 0] / h.sum()
    return float(-(p * np.log2(p)).sum())

def xycut(m, x0, y0, x1, y1, out, gap_frac=0.08, min_gap=6, depth=0):
    # trim empty borders
    while x1 - x0 > 2 and m[y0:y1, x0].mean() < 0.02: x0 += 1
    while x1 - x0 > 2 and m[y0:y1, x1 - 1].mean() < 0.02: x1 -= 1
    while y1 - y0 > 2 and m[y0, x0:x1].mean() < 0.02: y0 += 1
    while y1 - y0 > 2 and m[y1 - 1, x0:x1].mean() < 0.02: y1 -= 1
    sub = m[y0:y1, x0:x1]
    best = None
    for axis, frac in ((0, sub.mean(0)), (1, sub.mean(1))):
        low = frac < gap_frac
        i = 0
        while i < len(low):
            if low[i]:
                j = i
                while j < len(low) and low[j]: j += 1
                if i > 0 and j < len(low) and j - i >= min_gap and (best is None or j - i > best[3] - best[2]):
                    best = (axis, None, i, j)
                i = j
            else:
                i += 1
    if best is None or depth > 12:
        out.append((x0, y0, x1, y1)); return
    axis, _, i, j = best
    if axis == 0:
        xycut(m, x0, y0, x0 + i, y1, out, gap_frac, min_gap, depth + 1)
        xycut(m, x0 + j, y0, x1, y1, out, gap_frac, min_gap, depth + 1)
    else:
        xycut(m, x0, y0, x1, y0 + i, out, gap_frac, min_gap, depth + 1)
        xycut(m, x0, y0 + j, x1, y1, out, gap_frac, min_gap, depth + 1)

def photo_mask(rgb, cfg, log):
    H, W, _ = rgb.shape
    content = (rgb.min(-1) < 0.84) | ((rgb.max(-1) - rgb.min(-1)) > 0.3)
    lightish = rgb.min(-1) > 0.88
    lab = Image.fromarray(content.astype(np.int32), 'I').copy()
    k = 2
    keep = np.zeros((H, W), bool)
    R = cfg['corner']
    while True:
        arr = np.asarray(lab)
        idx = np.flatnonzero(arr == 1)
        if not len(idx): break
        y, x = divmod(int(idx[0]), W)
        ImageDraw.floodfill(lab, (x, y), k)
        comp = np.asarray(lab) == k
        k += 1
        if comp.sum() < cfg['minarea']:
            continue
        ys, xs = np.nonzero(comp)
        bx0, bx1, by0, by1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        sub = Image.fromarray(np.pad(comp[by0:by1, bx0:bx1], 1).astype(np.uint8) * 255, 'L').copy()
        ImageDraw.floodfill(sub, (0, 0), 128)
        filled = np.zeros((H, W), bool)
        filled[by0:by1, bx0:bx1] = np.asarray(sub)[1:-1, 1:-1] != 128
        leaves = []
        xycut(filled, bx0, by0, bx1, by1, leaves)
        for x0, y0, x1, y1 in leaves:
            area = (x1 - x0) * (y1 - y0)
            if area < cfg['minarea']:
                continue
            lm = filled[y0:y1, x0:x1]
            dens = float(lm.mean())
            px = rgb[y0:y1, x0:x1][lm]
            ent = entropy(px)
            meanl = float((px @ [0.299, 0.587, 0.114]).mean())
            is_photo = dens >= cfg['minfill'] and (ent >= cfg['minent'] or meanl < 0.16)
            log.append((int(x0), int(y0), int(x1), int(y1), round(dens, 2), round(ent, 2), round(meanl, 2), is_photo))
            if not is_photo:
                continue
            rect = np.ones((y1 - y0, x1 - x0), bool)
            r = min(R, (x1 - x0) // 3, (y1 - y0) // 3)
            for cy, cx in ((0, 0), (0, x1 - x0 - r), (y1 - y0 - r, 0), (y1 - y0 - r, x1 - x0 - r)):
                zone = rect[cy:cy + r, cx:cx + r]
                drop = (~lm[cy:cy + r, cx:cx + r]) & lightish[y0 + cy:y0 + cy + r, x0 + cx:x0 + cx + r]
                zone[drop] = False
            keep[y0:y1, x0:x1] |= rect
    return keep

DEFAULT = dict(minent=4.6, minfill=0.6, minarea=2500, corner=16, auto=True)

def process(src, cfg, log):
    rgb = np.asarray(Image.open(src).convert('RGB')).astype(float) / 255
    H, W, _ = rgb.shape
    keep = photo_mask(rgb, cfg, log) if cfg.get('auto', True) else np.zeros((H, W), bool)
    m = Image.fromarray(keep.astype(np.uint8) * 255, 'L')
    d = ImageDraw.Draw(m)
    for r in cfg.get('recolor', []):
        d.rectangle([r[0], r[1], r[2] - 1, r[3] - 1], fill=0)
    for r in cfg.get('keep', []):
        rad = r[4] if len(r) > 4 else 0
        d.rounded_rectangle([r[0], r[1], r[2] - 1, r[3] - 1], radius=rad, fill=255)
    m = m.filter(ImageFilter.GaussianBlur(0.6))
    a = (np.asarray(m).astype(float) / 255)[..., None]
    out = recolor(rgb)
    return rgb * a + out * (1 - a), np.asarray(m) > 127

if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(os.path.dirname(here))
    src_dir = os.path.join(repo, 'research', 'thumb')
    out_dir = os.path.join(src_dir, 'dark')
    args = sys.argv[1:]
    debug = '--debug' in args
    names = [x[:-4] if x.endswith('.jpg') else x for x in args if x != '--debug']
    os.makedirs(out_dir, exist_ok=True)
    ov_path = os.path.join(here, 'overrides.json')
    ov = json.load(open(ov_path)) if os.path.exists(ov_path) else {}
    if not names:
        names = sorted(f[:-4] for f in os.listdir(src_dir) if f.endswith('.jpg'))
    for n in names:
        cfg = dict(DEFAULT, **ov.get(n, {}))
        log = []
        res, keep = process(os.path.join(src_dir, n + '.jpg'), cfg, log)
        Image.fromarray((res * 255 + 0.5).astype(np.uint8)).save(os.path.join(out_dir, n + '.jpg'), quality=92)
        print(n, log if debug else '')
