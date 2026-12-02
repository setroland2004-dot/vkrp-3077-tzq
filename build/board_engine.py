"""Series template board engine — Kaz V1 evidence-board machinery, parameterized.

ALL per-film data lives in an episode.json next to the project's assets; this
file is never edited per film (Kaz's original method copied the engine and
re-authored its data blocks — the series replaces that with data).

Usage:
  python3 board_engine.py stills EPISODE.json t1,t2,... [out.mp4]
  python3 board_engine.py full   EPISODE.json START_FRAME END_FRAME out.mp4
  python3 board_engine.py chunk  EPISODE.json START_FRAME END_FRAME out.mp4

episode.json schema: see README.md in this folder. Captions (optional) render
in-engine via caption_layer.py (Kaz V2 textfx, Whisper-synced highlight).
Machinery adapted from kaz-plugin board_engine.py (Sarajevo demo): one
continuous camera, cards/papers/stamps, tags, strings, ellipses, route,
highlights, counters, year cards, thesis, end title, grain/vignette/flicker.
"""
import json
import math
import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H, FPS = 1920, 1080, 30
RED = (208, 49, 45)
R = 2.0  # card pixels per world unit

_FONT_CANDIDATES = {
    "mono": ["/usr/share/fonts/truetype/freefont/FreeMonoBold.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
             "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"],
    "serif": ["/usr/share/fonts/truetype/crosextra/Caladea-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf"],
}


def _pick_font(kind, override=None):
    cands = ([override] if override else []) + _FONT_CANDIDATES[kind]
    for p in cands:
        if p and os.path.exists(p):
            return p
    raise FileNotFoundError(f"no {kind} font found in {cands}")


def font(path, s):
    return ImageFont.truetype(path, int(s))


def clamp(x, a=0, b=1):
    return max(a, min(b, x))


def ss(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ease(x):
    x = clamp(x)
    return 4 * x * x * x if x < .5 else 1 - (-2 * x + 2) ** 3 / 2


def backout(x, s=1.7):
    x = clamp(x) - 1
    return 1 + (s + 1) * x ** 3 + s * x ** 2


class Episode:
    def __init__(self, path):
        self.dir = os.path.dirname(os.path.abspath(path))
        self.cfg = json.load(open(path))
        c = self.cfg
        self.duration = float(c["duration"])
        self.ww, self.wh = c.get("world", [5000, 4100])
        fonts = c.get("fonts", {})
        self.mono = _pick_font("mono", fonts.get("mono"))
        self.serif = _pick_font("serif", fonts.get("serif"))
        self.assets = {k: os.path.join(self.dir, v)
                       for k, v in c.get("assets", {}).items()}
        self.bg_cfg = c.get("background", {})
        self.camera_keys = [tuple(k) for k in c["camera"]]
        self.tags = c.get("tags", [])
        self.finale_t = c.get("finale_t")
        self.lines = c.get("lines", [])
        self.ells = c.get("ells", [])
        self.route = c.get("route")
        self.highlights = c.get("highlights", [])
        self.counters = c.get("counters", [])
        self.overlays = c.get("overlays", {})
        self.shakes = [float(x) for x in c.get("shakes", [])]
        self.flashes = [float(x) for x in c.get("flashes", [])]
        # Screen Standard enforcement (~/workspace/doc-series/SCREEN_STANDARD.md):
        # warn — never silently pass — if the opener cards are missing or a
        # difficult-flagged card lands inside the first 30 seconds.
        ov = c.get("overlays", {})
        for key in ("warning", "disclaimer"):
            if key not in ov:
                print(f"SCREEN-STANDARD WARNING: overlays.{key} missing",
                      file=sys.stderr)
        for spec in c.get("cards", []):
            if spec.get("difficult") and float(spec["t"]) < 30:
                print(f"SCREEN-STANDARD WARNING: difficult card "
                      f"'{spec.get('img')}' at t={spec['t']} < 30s",
                      file=sys.stderr)
        self.caption_track = None
        if c.get("captions"):
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from caption_layer import CaptionTrack
            self.caption_track = CaptionTrack(c["captions"], self.dir)
        self._bg = None
        self._cards = None
        self._stamps = None

    # ---------- background world ----------
    def build_bg(self):
        if self._bg is not None:
            return self._bg
        rng = np.random.default_rng(1)
        WW, WH = self.ww, self.wh
        base = self.bg_cfg.get("color_bgr", [42, 40, 22])
        bg = np.zeros((WH, WW, 3), np.float32) + np.array(base, np.float32)
        n = cv2.resize(rng.random((WH // 40, WW // 40)).astype(np.float32),
                       (WW, WH), interpolation=cv2.INTER_CUBIC)
        bg += (n[..., None] - .5) * 14
        for spec in self.bg_cfg.get("maps", []):
            m = cv2.cvtColor(cv2.imread(self.assets[spec["img"]]),
                             cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
            mw, mh = int(spec["w"]), int(spec["h"])
            m = cv2.resize(m, (mw, mh), interpolation=cv2.INTER_CUBIC)
            m = cv2.GaussianBlur(m, (0, 0), 1.2)
            dark = np.array(spec.get("dark", [40, 38, 20]))
            light = np.array(spec.get("light", [150, 150, 112]))
            tint = dark + (light - dark) * m[..., None]
            x0, y0 = int(spec["x"]), int(spec["y"])
            fy = np.minimum(np.arange(mh), np.arange(mh)[::-1]) / 320
            fx = np.minimum(np.arange(mw), np.arange(mw)[::-1]) / 320
            f = np.clip(np.minimum(fy[:, None], fx[None, :]), 0, 1)[..., None] * .8
            reg = bg[y0:y0 + mh, x0:x0 + mw]
            bg[y0:y0 + mh, x0:x0 + mw] = reg * (1 - f) + tint * f
        for g in range(0, WW, 250):
            bg[:, g:g + 2] += 6
        for g in range(0, WH, 250):
            bg[g:g + 2, :] += 6
        self._bg = np.clip(bg, 0, 255).astype(np.uint8)
        return self._bg

    # ---------- cards ----------
    def make_card(self, path, wworld, border=14, crop=None, gray=True):
        im = Image.open(path).convert("RGB")
        if crop:
            im = im.crop(tuple(crop))
        if gray:
            im = im.convert("L").convert("RGB")
        pw = int(wworld * R)
        ph = int(im.height * pw / im.width)
        im = im.resize((pw, ph), Image.LANCZOS)
        b = int(border * R)
        pad = int(50 * R)
        cw, ch = pw + 2 * b, ph + 2 * b
        c = Image.new("RGBA", (cw + 2 * pad, ch + 2 * pad), (0, 0, 0, 0))
        sh = Image.new("L", c.size, 0)
        ImageDraw.Draw(sh).rectangle([pad, pad + 16 * R, pad + cw, pad + ch + 16 * R], fill=130)
        sh = sh.filter(ImageFilter.GaussianBlur(14 * R))
        c.paste((0, 0, 0, 255), (0, 0), sh)
        paper = Image.new("RGBA", (cw, ch), (234, 227, 210, 255))
        paper.paste(im, (b, b))
        c.alpha_composite(paper, (pad, pad))
        return cv2.cvtColor(np.array(c), cv2.COLOR_RGBA2BGRA)

    def make_paper(self, lines, wworld, hworld):
        rng = np.random.default_rng(1)
        pw, ph = int(wworld * R), int(hworld * R)
        pad = int(50 * R)
        c = Image.new("RGBA", (pw + 2 * pad, ph + 2 * pad), (0, 0, 0, 0))
        sh = Image.new("L", c.size, 0)
        ImageDraw.Draw(sh).rectangle([pad, pad + 16 * R, pad + pw, pad + ph + 16 * R], fill=130)
        c.paste((0, 0, 0, 255), (0, 0), sh.filter(ImageFilter.GaussianBlur(14 * R)))
        p = Image.new("RGBA", (pw, ph), (228, 218, 196, 255))
        d = ImageDraw.Draw(p)
        for i in range(0, ph, int(26 * R)):
            d.line([(0, i), (pw, i)], fill=(205, 196, 176), width=2)
        y = 40 * R
        for txt, sz in lines:
            d.text((36 * R, y), txt, font=font(self.mono, sz * R), fill=(40, 36, 32))
            y += sz * R * 1.7
        c.alpha_composite(p, (pad, pad))
        return cv2.cvtColor(np.array(c), cv2.COLOR_RGBA2BGRA)

    def make_stamp(self, text):
        rng = np.random.default_rng(1)
        f = font(self.serif, 120 * R)
        tw = f.getbbox(text)[2] + 60 * R
        th = 170 * R
        c = Image.new("RGBA", (int(tw), int(th)), (0, 0, 0, 0))
        d = ImageDraw.Draw(c)
        d.rectangle([6 * R, 6 * R, tw - 6 * R, th - 6 * R], outline=RED + (235,), width=int(9 * R))
        d.text((30 * R, 12 * R), text, font=f, fill=RED + (235,))
        a = np.array(c)
        noise = rng.random(a.shape[:2]) > .22
        a[..., 3] = a[..., 3] * noise
        return cv2.cvtColor(a, cv2.COLOR_RGBA2BGRA)

    def build_cards(self):
        if self._cards is not None:
            return self._cards, self._stamps
        cards = []
        for spec in self.cfg.get("cards", []):
            img = self.make_card(self.assets[spec["img"]], spec["w"],
                                 crop=spec.get("crop"),
                                 gray=spec.get("gray", True))
            cards.append(dict(img=img, c=(spec["cx"], spec["cy"]),
                              rot=spec.get("rot", 0), t0=float(spec["t"])))
        for spec in self.cfg.get("papers", []):
            img = self.make_paper(spec["lines"], spec["w"], spec["h"])
            cards.append(dict(img=img, c=(spec["cx"], spec["cy"]),
                              rot=spec.get("rot", 0), t0=float(spec["t"])))
        stamps = []
        for spec in self.cfg.get("stamps", []):
            stamps.append(dict(img=self.make_stamp(spec["text"]),
                               c=(spec["cx"], spec["cy"]),
                               rot=spec.get("rot", -11), t0=float(spec["t"])))
        self._cards, self._stamps = cards, stamps
        return cards, stamps

    # ---------- camera ----------
    def cam(self, t):
        K = self.camera_keys
        for i in range(len(K) - 1):
            a, b = K[i], K[i + 1]
            if a[0] <= t <= b[0]:
                u = ease((t - a[0]) / (b[0] - a[0]))
                z = math.exp(math.log(a[3]) + (math.log(b[3]) - math.log(a[3])) * u)
                return (a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u,
                        z, a[4] + (b[4] - a[4]) * u)
        return K[-1][1:]


def to_screen(p, C):
    cx, cy, z, r = C
    a = math.radians(-r)
    x, y = (p[0] - cx) * z, (p[1] - cy) * z
    return (x * math.cos(a) - y * math.sin(a) + W / 2,
            x * math.sin(a) + y * math.cos(a) + H / 2)


def world_M(C):
    cx, cy, z, r = C
    a = math.radians(-r)
    c, s = math.cos(a) * z, math.sin(a) * z
    return np.array([[c, -s, W / 2 - c * cx + s * cy],
                     [s, c, H / 2 - s * cx - c * cy]], np.float32)


def blend(frame, bgra, M):
    w = cv2.warpAffine(bgra, M, (W, H), flags=cv2.INTER_LINEAR,
                       borderValue=(0, 0, 0, 0))
    a = w[..., 3:4].astype(np.float32) / 255
    frame[:] = frame * (1 - a) + w[..., :3] * a


def card_M(cd, C, extra_scale=1, dy=0):
    h, w = cd["img"].shape[:2]
    rr = math.radians(cd["rot"])
    k = extra_scale / R
    c, s = math.cos(rr) * k, math.sin(rr) * k
    L = np.array([[c, -s, cd["c"][0] - (c * w / 2 - s * h / 2)],
                  [s, c, cd["c"][1] + dy - (s * w / 2 + c * h / 2)], [0, 0, 1]])
    Wm = np.vstack([world_M(C), [0, 0, 1]])
    return (Wm @ L)[:2].astype(np.float32)


def wobble_ellipse(c, rx, ry, frac, C, seed=0):
    n = int(90 * frac) + 2
    pts = []
    for i in range(n):
        th = -2.3 + 2 * math.pi * 1.08 * (i / 89)
        jit = 1 + .04 * math.sin(i * .7 + seed)
        pts.append(to_screen((c[0] + rx * jit * math.cos(th),
                              c[1] + ry * jit * math.sin(th)), C))
    return np.array(pts, np.int32)


def draw_overlays(ep, img, t, C):
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil, "RGBA")
    z = C[2]
    for e in ep.ells:
        t0, du = float(e["t"]), float(e.get("dur", 0.5))
        if t < t0:
            continue
        pts = wobble_ellipse(tuple(e["c"]), e["rx"], e["ry"],
                             clamp((t - t0) / du), C, seed=t0)
        d.line([tuple(p) for p in pts], fill=RED + (240,),
               width=max(3, int(5 * z)), joint="curve")
    for ln in ep.lines:
        t0, du = float(ln["t"]), float(ln.get("dur", 0.9))
        if t < t0:
            continue
        u = ease((t - t0) / du)
        a = to_screen(tuple(ln["a"]), C)
        b0 = to_screen(tuple(ln["b"]), C)
        b = (a[0] + (b0[0] - a[0]) * u, a[1] + (b0[1] - a[1]) * u + math.sin(u * math.pi) * 25 * z)
        d.line([a, b], fill=RED + (230,), width=max(2, int(4 * z)))
        for p in (a, b):
            d.ellipse([p[0] - 7, p[1] - 7, p[0] + 7, p[1] + 7], fill=RED + (255,))
    if ep.route:
        rt = ep.route
        t0, du = float(rt["t"]), float(rt.get("dur", 1.2))
        if t > t0:
            u = clamp((t - t0) / du)
            pts = [to_screen(tuple(p), C) for p in rt["points"]]
            segs = len(pts) - 1
            L = u * segs
            for i in range(segs):
                if L <= i:
                    break
                f = min(1, L - i)
                a, b = pts[i], pts[i + 1]
                b = (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)
                n = int(math.dist(a, b) // 14)
                for k in range(0, n, 2):
                    p, q = k / max(n, 1), min(1, (k + 1) / max(n, 1))
                    d.line([(a[0] + (b[0] - a[0]) * p, a[1] + (b[1] - a[1]) * p),
                            (a[0] + (b[0] - a[0]) * q, a[1] + (b[1] - a[1]) * q)],
                           fill=RED + (240,), width=5)
    # highlights: red brush/underline over a world-space segment, on its word
    for hl in ep.highlights:
        t0, du = float(hl["t"]), float(hl.get("dur", 0.5))
        if t < t0:
            continue
        u = ease((t - t0) / du)
        a = to_screen(tuple(hl["a"]), C)
        b = to_screen(tuple(hl["b"]), C)
        b = (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)
        wdt = max(4, int((22 if hl.get("kind") == "swipe" else 6) * z))
        alpha = 120 if hl.get("kind") == "swipe" else 240
        d.line([a, b], fill=RED + (alpha,), width=wdt)
    # counters: animated count-up, world-anchored
    for ct in ep.counters:
        t0, du = float(ct["t"]), float(ct.get("dur", 2.0))
        if t < t0:
            continue
        u = ease((t - t0) / du)
        val = int(round(ct.get("from", 0) + (ct["to"] - ct.get("from", 0)) * u))
        p = to_screen(tuple(ct["c"]), C)
        f = font(ep.serif, int(ct.get("size", 150) * z))
        txt = f"{val:,}"
        tw = f.getbbox(txt)[2]
        d.text((p[0] - tw / 2, p[1]), txt, font=f, fill=(242, 238, 228, 255))
        if ct.get("label"):
            fm = font(ep.mono, int(34 * z))
            lt = ct["label"]
            lw = fm.getbbox(lt)[2]
            d.text((p[0] - lw / 2, p[1] + int(ct.get("size", 150) * z * 1.25)),
                   lt, font=fm, fill=RED + (255,))
    # tags: type-on mono labels with leader line + pin; finale return
    fm = font(ep.mono, 30)
    for tg in ep.tags:
        t0 = float(tg["t"])
        if t < t0:
            continue
        life = 1 - ss((t - t0 - 7) / .5)
        if ep.finale_t is not None and t > ep.finale_t:
            life = max(life, ss((t - ep.finale_t) / .6))
        if life <= 0:
            continue
        LA = int(235 * life)
        txt = tg["text"]
        n = min(len(txt), int((t - t0) * 22))
        s = txt[:n]
        if n < len(txt) or (int(t * 2.5) % 2 == 0 and t - t0 < 3):
            s += "_"
        p = to_screen(tuple(tg["anchor"]), C)
        off = tg.get("off", [40, 40])
        q = (p[0] + off[0], p[1] + off[1])
        if not (-400 < q[0] < W + 100 and -100 < q[1] < H + 100):
            continue
        tw = fm.getbbox(txt + "_")[2]
        d.line([p, (q[0], q[1] + 22)], fill=RED + (LA,), width=2)
        d.ellipse([p[0] - 6, p[1] - 6, p[0] + 6, p[1] + 6], fill=RED + (LA,))
        d.rectangle([q[0] - 10, q[1] - 4, q[0] + tw + 10, q[1] + 44],
                    fill=(14, 14, 14, LA))
        d.text((q[0], q[1] + 2), s, font=fm, fill=(235, 235, 228, LA))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def _text_center(d, y, s, f, fill):
    w = f.getbbox(s)[2]
    d.text(((W - w) / 2, y), s, font=f, fill=fill)


def _typed_card(ep, out, t, spec, heading_color):
    """Shared WARNING / DISCLAIMER opener card: dim, serif heading, red rule,
    mono lines typed on at spec['cps'] chars/s. Returns BGR frame or None."""
    t0, t1 = float(spec.get("t0", 0)), float(spec["t1"])
    if not (t0 <= t < t1):
        return None
    a = ss((t - t0) / .3) * (1 - ss((t - t1 + .4) / .4))
    out = out * (1 - .55 * a)
    pil = Image.fromarray(cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8),
                                       cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil, "RGBA")
    al = int(255 * a)
    _text_center(d, 300, spec.get("heading", ""), font(ep.serif, 84),
                 heading_color + (al,))
    d.line([(760, 420), (1160, 420)], fill=RED + (al,), width=5)
    lines = spec["lines"]
    full = "\n".join(lines)
    n = min(len(full), int(max(0, t - t0 - .3) * float(spec.get("cps", 55))))
    f = font(ep.mono, 34)
    for i, ln in enumerate(full[:n].split("\n")):
        _text_center(d, 470 + i * 52, ln, f, (220, 220, 212, al))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def screen_overlays(ep, img, t):
    ov = ep.overlays
    out = img.astype(np.float32)
    # Series opener, card 1 of 2: WARNING (always before the disclaimer)
    warn = ov.get("warning")
    if warn:
        r = _typed_card(ep, out, t, dict(warn, heading=warn.get("heading", "WARNING")),
                        RED)
        if r is not None:
            return r
    # Series opener, card 2 of 2: DISCLAIMER (follows the warning card)
    disc = ov.get("disclaimer")
    if disc:
        r = _typed_card(ep, out, t,
                        dict(disc, heading=disc.get("heading", "DISCLAIMER")),
                        (240, 236, 225))
        if r is not None:
            return r
    for yc in ov.get("year_cards", []):
        t0, t1 = float(yc["t0"]), float(yc["t1"])
        if t0 < t < t1:
            a = ss((t - t0 - .05) / .3) * (1 - ss((t - t1 + .4) / .4))
            out *= 1 - .45 * a
            fl = math.exp(-(t - t0 - .05) * 5) * a
            yy, xx = np.ogrid[:H, :W]
            g = np.exp(-(((xx - W / 2) / 700) ** 2 + ((yy - H / 2) / 400) ** 2))
            out += (g * fl * 120)[..., None] * np.array([40, 120, 230]) / 230
            pil = Image.fromarray(cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8),
                                               cv2.COLOR_BGR2RGB))
            d = ImageDraw.Draw(pil, "RGBA")
            al = int(255 * a)
            _text_center(d, 340, yc.get("top", ""), font(ep.mono, 44),
                         (220, 220, 210, al))
            _text_center(d, 420, yc["year"], font(ep.serif, 190),
                         (240, 236, 225, al))
            d.line([(560, 540), (860, 540)], fill=(200, 200, 190, al), width=2)
            d.line([(1060, 540), (1360, 540)], fill=(200, 200, 190, al), width=2)
            return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    th = ov.get("thesis")
    if th and float(th["t0"]) < t < float(th["t1"]):
        t0, t1 = float(th["t0"]), float(th["t1"])
        a = ss((t - t0) / .5) * (1 - ss((t - t1 + .6) / .5))
        out *= 1 - .55 * a
        pil = Image.fromarray(cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8),
                                           cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil, "RGBA")
        al = int(255 * a)
        f1 = font(ep.mono, 50)
        s1 = th["line1"]
        n = min(len(s1), int(max(0, t - t0 - .4) * 16))
        w1 = f1.getbbox(s1)[2]
        x1 = (W - w1) / 2
        d.text((x1, 400), s1[:n], font=f1, fill=(220, 220, 212, al))
        if t > float(th["strike_t"]):
            u = ease((t - float(th["strike_t"])) / .5)
            d.line([(x1 - 10, 432), (x1 - 10 + (w1 + 20) * u, 432)],
                   fill=RED + (al,), width=6)
        if t > float(th["line2_t"]):
            f2 = font(ep.serif, 150)
            s2 = th["line2"]
            n2 = min(len(s2), int((t - float(th["line2_t"])) * 12))
            w2 = f2.getbbox(s2 + ".")[2]
            d.text(((W - w2) / 2, 500), s2[:n2], font=f2, fill=(242, 238, 228, al))
            if n2 == len(s2):
                d.text(((W - w2) / 2 + f2.getbbox(s2)[2], 500), ".",
                       font=f2, fill=RED + (al,))
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    et = ov.get("end_title")
    if et and t > float(et["t0"]):
        t0 = float(et["t0"])
        a = ss((t - t0 - .1) / .6)
        fade = 1 - ss((t - (ep.duration - .7)) / .6) if t > ep.duration - .7 else 1
        out *= (1 - .85 * a)
        pil = Image.fromarray(cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8),
                                           cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil, "RGBA")
        _text_center(d, 420, et["title"], font(ep.serif, int(et.get("size", 140))), RED + (int(255 * a),))
        if et.get("sub"):
            _text_center(d, 600, et["sub"], font(ep.mono, 40),
                         (220, 220, 212, int(255 * a)))
        o = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        if t0 + .1 < t < t0 + .6:  # glitch slices
            rng = np.random.default_rng(int(t * 30))
            for k in range(6):
                y = int(rng.integers(380, 640))
                hh = int(rng.integers(8, 30))
                sh = int(rng.integers(-60, 60))
                o[y:y + hh] = np.roll(o[y:y + hh], sh, axis=1)
        return (o * fade).astype(np.uint8)
    return np.clip(out, 0, 255).astype(np.uint8)


def render(ep, frames, out):
    bg = ep.build_bg()
    cards, stamps = ep.build_cards()
    rng = np.random.default_rng(1)
    yy, xx = np.ogrid[:H, :W]
    vig = 1 - .45 * np.clip(((xx - W / 2) / (W * .62)) ** 2 +
                            ((yy - H / 2) / (H * .62)) ** 2, 0, 1)
    vig = vig[..., None].astype(np.float32)
    grains = [rng.normal(0, 7, (H, W, 1)).astype(np.float32) for _ in range(6)]
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
         "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
         "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    for fi in frames:
        t = fi / FPS
        C = list(ep.cam(t))
        for st in ep.shakes + [s["t0"] for s in stamps]:
            if st < t < st + .35:
                k = (1 - (t - st) / .35) * 14
                C[0] += k * math.sin(t * 90) / C[2]
                C[1] += k * math.cos(t * 77) / C[2]
        frame = cv2.warpAffine(bg, world_M(C), (W, H), flags=cv2.INTER_LINEAR,
                               borderValue=(38, 38, 24)).astype(np.float32)
        for cd in cards:
            if t < cd["t0"]:
                continue
            u = (t - cd["t0"]) / .45
            sc = 1.12 - .12 * backout(u)
            dy = -60 * (1 - ease(u))
            p = to_screen(cd["c"], C)
            r = max(cd["img"].shape[:2]) / R * C[2]
            if p[0] + r < 0 or p[0] - r > W or p[1] + r < 0 or p[1] - r > H:
                continue
            im = cd["img"]
            if u < 1:
                im = im.copy()
                im[..., 3] = (im[..., 3] * ss(u * 1.6)).astype(np.uint8)
            blend(frame, im, card_M(dict(cd, img=im), C, sc, dy))
        for sd in stamps:
            if t > sd["t0"]:
                u = (t - sd["t0"]) / .2
                sc = 1.6 - .6 * backout(u, 2.2)
                blend(frame, sd["img"], card_M(sd, C, sc))
        frame = np.clip(frame, 0, 255).astype(np.uint8)
        frame = draw_overlays(ep, frame, t, C)
        frame = screen_overlays(ep, frame, t)
        f = frame.astype(np.float32)
        for st in ep.flashes:
            if st < t < st + .3:
                k = 1 - (t - st) / .3
                f = f + 160 * k
                f[..., 2] = np.roll(f[..., 2], int(12 * k), axis=1)
                f[..., 0] = np.roll(f[..., 0], -int(12 * k), axis=1)
        for sd in stamps:
            if sd["t0"] < t < sd["t0"] + .2:
                f[..., 2] = np.roll(f[..., 2], 10, axis=1)
                f[..., 0] = np.roll(f[..., 0], -10, axis=1)
        f = f * vig + grains[fi % 6]
        if t < .5:
            f *= t / .5
        frame = np.clip(f, 0, 255).astype(np.uint8)
        if ep.caption_track is not None:
            pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
            pil = ep.caption_track.draw(pil, t)
            frame = cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)
        ff.stdin.write(frame.tobytes())
    ff.stdin.close()
    ff.wait()


if __name__ == "__main__":
    mode = sys.argv[1]
    ep = Episode(sys.argv[2])
    if mode == "stills":
        ts = [float(x) for x in sys.argv[3].split(",")]
        out = sys.argv[4] if len(sys.argv) > 4 else "stills.mp4"
        render(ep, [int(t * FPS) for t in ts], out)
    else:  # full | chunk
        render(ep, range(int(sys.argv[3]), int(sys.argv[4])), sys.argv[5])
