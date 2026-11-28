import numpy as np, cv2, math, sys, subprocess, os
from PIL import Image, ImageDraw, ImageFont, ImageFilter

A = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"
IMG = {k: A + v for k, v in dict(map="build/map_nigeria.png", map2="build/map_borno.png",
       mosque="assets/abuja-mosque.jpg", night="assets/abuja-night.jpg", kano="assets/kano-1995.jpg",
       maiduguri="assets/maiduguri-mosque.jpg", bush="assets/borno-landscape.jpg",
       lake="assets/lake-chad.jpg", sat="assets/lake-chad-sat.jpg",
       hills="assets/chibok-hills.jpg", gate="assets/maiduguri-gate.jpg", bauchi="assets/bauchi-lake.jpg",
       assembly="assets/abuja-assembly.jpg", wall="assets/kano-wall.jpg", nyanya="assets/nyanya-traffic.jpg",
       woodland="assets/sambisa-woodland.jpg", fountain="assets/unity-fountain.jpg",
       modis="assets/lake-chad-modis.jpg", yobe="assets/yobe-bypass.jpg", aerial="assets/lake-chad-aerial.jpg",
       yusuf="assets/yusuf.jpg", shekau="assets/shekau.jpg", police="assets/police-contingent.jpg",
       policeman="assets/police-mobile.jpg", army="assets/army-parade.jpg", school="assets/chibok-school.jpg").items()}
W, H, FPS = 1920, 1080, 30
DUR = 717.5
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
SERIF = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
RED = (208, 49, 45)
WW, WH = 5000, 4100
R = 2.0  # card pixels per world unit

def font(p, s): return ImageFont.truetype(p, int(s))
def clamp(x, a=0, b=1): return max(a, min(b, x))
def ss(x): x = clamp(x); return x * x * (3 - 2 * x)
def ease(x): x = clamp(x); return 4*x*x*x if x < .5 else 1 - (-2*x+2)**3/2
def backout(x, s=1.7): x = clamp(x) - 1; return 1 + (s+1)*x**3 + s*x**2

# ---------- background world ----------
rng = np.random.default_rng(1)
def build_bg():
    _cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bg.npy")
    if os.path.exists(_cache): return np.load(_cache)
    bg = np.zeros((WH, WW, 3), np.float32) + np.array([42, 40, 22], np.float32)
    n = cv2.resize(rng.random((WH//40, WW//40)).astype(np.float32), (WW, WH), interpolation=cv2.INTER_CUBIC)
    bg += (n[..., None] - .5) * 14
    dark, light = np.array([40, 38, 20]), np.array([150, 150, 112])
    def paste_map(key, x0, y0):
        m = cv2.cvtColor(cv2.imread(IMG[key]), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        m = cv2.GaussianBlur(m, (0, 0), 1.2)
        tint = dark + (light - dark) * m[..., None]
        fy = np.minimum(np.arange(m.shape[0]), np.arange(m.shape[0])[::-1]) / 320
        fx = np.minimum(np.arange(m.shape[1]), np.arange(m.shape[1])[::-1]) / 320
        f = np.clip(np.minimum(fy[:, None], fx[None, :]), 0, 1)[..., None] * .8
        reg = bg[y0:y0+m.shape[0], x0:x0+m.shape[1]]
        bg[y0:y0+m.shape[0], x0:x0+m.shape[1]] = reg * (1 - f) + tint * f
    paste_map("map", 3150, 500)
    paste_map("map2", 250, 2250)
    # faint grid
    for g in range(0, WW, 250): bg[:, g:g+2] += 6
    for g in range(0, WH, 250): bg[g:g+2, :] += 6
    _out = np.clip(bg, 0, 255).astype(np.uint8); np.save(_cache, _out); return _out
MAPN = lambda x, y: (3150 + x, 500 + y)
MAPB = lambda x, y: (250 + x, 2250 + y)

# ---------- cards ----------
def make_card(path, wworld, border=14, crop=None, gray=True):
    im = Image.open(path).convert("RGB")
    if crop: im = im.crop(crop)
    if gray: im = im.convert("L").convert("RGB")
    pw = int(wworld * R); ph = int(im.height * pw / im.width)
    im = im.resize((pw, ph), Image.LANCZOS)
    b = int(border * R); pad = int(50 * R)
    cw, ch = pw + 2*b, ph + 2*b
    c = Image.new("RGBA", (cw + 2*pad, ch + 2*pad), (0, 0, 0, 0))
    sh = Image.new("L", c.size, 0); ImageDraw.Draw(sh).rectangle([pad, pad + 16*R, pad+cw, pad+ch+16*R], fill=130)
    sh = sh.filter(ImageFilter.GaussianBlur(14*R))
    c.paste((0, 0, 0, 255), (0, 0), sh)
    paper = Image.new("RGBA", (cw, ch), (234, 227, 210, 255))
    paper.paste(im, (b, b))
    c.alpha_composite(paper, (pad, pad))
    a = np.array(c); return cv2.cvtColor(a, cv2.COLOR_RGBA2BGRA)

def make_paper(lines, wworld, hworld):
    pw, ph = int(wworld*R), int(hworld*R); pad = int(50*R)
    c = Image.new("RGBA", (pw+2*pad, ph+2*pad), (0, 0, 0, 0))
    sh = Image.new("L", c.size, 0); ImageDraw.Draw(sh).rectangle([pad, pad+16*R, pad+pw, pad+ph+16*R], fill=130)
    c.paste((0, 0, 0, 255), (0, 0), sh.filter(ImageFilter.GaussianBlur(14*R)))
    p = Image.new("RGBA", (pw, ph), (228, 218, 196, 255)); d = ImageDraw.Draw(p)
    for i in range(0, ph, int(26*R)): d.line([(0, i), (pw, i)], fill=(205, 196, 176), width=2)
    y = 40*R
    for txt, sz in lines:
        d.text((36*R, y), txt, font=font(MONO, sz*R), fill=(40, 36, 32)); y += sz*R*1.7
    c.alpha_composite(p, (pad, pad))
    return cv2.cvtColor(np.array(c), cv2.COLOR_RGBA2BGRA)

def make_stamp(text):
    f = font(SERIF, 120*R); tw = f.getbbox(text)[2] + 60*R; th = 170*R
    c = Image.new("RGBA", (int(tw), int(th)), (0, 0, 0, 0)); d = ImageDraw.Draw(c)
    d.rectangle([6*R, 6*R, tw-6*R, th-6*R], outline=RED+(235,), width=int(9*R))
    d.text((30*R, 12*R), text, font=f, fill=RED+(235,))
    a = np.array(c); noise = rng.random(a.shape[:2]) > .22; a[..., 3] = a[..., 3] * noise
    return cv2.cvtColor(a, cv2.COLOR_RGBA2BGRA)

# card: key -> (img, center world, rot deg, appear time)
CARDS = []
def add(img, cx, cy, rot, t0): CARDS.append(dict(img=img, c=(cx, cy), rot=rot, t0=t0))

# ---------- timeline ----------
# camera keys: t, cx, cy, zoom, rot
K = [(0.0, 2500, 2050, 0.45, 0),
     (7.38, 2512, 2056, 0.482, 0),
     (9.0, 3900, 1150, 0.72, 0),
     (22.42, 3912, 1156, 0.77, 0),
     (25.36, 3750, 1152, 1.45, 0),
     (30.28, 3762, 1158, 1.552, 0),
     (31.36, 1800, 1250, 1.3, -1),
     (39.31, 1812, 1256, 1.391, -1),
     (41.06, 1036, 3398, 1.15, 0),
     (44.29, 1048, 3404, 1.23, 0),
     (45.0, 1400, 3200, 1.05, 0),
     (58.68, 1412, 3206, 1.124, 0),
     (61.68, 2500, 2050, 0.5, 0),
     (69.84, 2512, 2056, 0.535, 0),
     (71.63, 2350, 800, 1.25, -1),
     (75.88, 2362, 806, 1.338, -1),
     (76.81, 1450, 800, 1.15, 0),
     (93.54, 1462, 806, 1.23, 0),
     (97.21, 1750, 1650, 1.35, 0),
     (126.99, 1762, 1656, 1.445, 0),
     (133.53, 1141, 3071, 1.3, 0),
     (136.3, 1153, 3077, 1.391, 0),
     (137.0, 1750, 2700, 1.1, 0),
     (148.23, 1762, 2706, 1.177, 0),
     (150.69, 500, 1500, 1.3, 1),
     (157.73, 512, 1506, 1.391, 1),
     (159.27, 1150, 1950, 1.15, 0),
     (163.96, 1162, 1956, 1.23, 0),
     (164.99, 1090, 3030, 0.8, 0),
     (175.45, 1102, 3036, 0.856, 0),
     (177.75, 3750, 1152, 1.4, 0),
     (186.06, 3762, 1158, 1.498, 0),
     (187.89, 500, 600, 1.3, -1),
     (204.13, 512, 606, 1.391, -1),
     (207.69, 1600, 1200, 0.75, 0),
     (211.48, 1612, 1206, 0.802, 0),
     (212.31, 2400, 1650, 1.25, 1),
     (218.62, 2412, 1656, 1.338, 1),
     (220.0, 2900, 1850, 1.15, 0),
     (231.08, 2912, 1856, 1.23, 0),
     (233.51, 1750, 2080, 1.35, 0),
     (243.07, 1762, 2086, 1.445, 0),
     (245.17, 1090, 3030, 0.85, 0),
     (252.25, 1102, 3036, 0.909, 0),
     (253.8, 2250, 750, 1.25, -1),
     (260.23, 2262, 756, 1.338, -1),
     (261.64, 4000, 1300, 1.2, 0),
     (276.78, 4012, 1306, 1.284, 0),
     (280.1, 1036, 3398, 1.45, 0),
     (305.95, 1048, 3404, 1.552, 0),
     (311.62, 2900, 2700, 1.2, 0),
     (316.41, 2912, 2706, 1.284, 0),
     (317.46, 1036, 3398, 1.6, 0),
     (329.24, 1048, 3404, 1.712, 0),
     (331.82, 1231, 3271, 1.3, 0),
     (333.04, 1243, 3277, 1.391, 0),
     (333.74, 1100, 2900, 1.0, 0),
     (340.96, 1112, 2906, 1.07, 0),
     (342.55, 2500, 2050, 0.5, 0),
     (360.02, 2512, 2056, 0.535, 0),
     (363.85, 1800, 1250, 1.2, -1),
     (366.85, 1812, 1256, 1.284, -1),
     (367.55, 2400, 1400, 1.1, 0),
     (374.04, 2412, 1406, 1.177, 0),
     (375.47, 1800, 1250, 1.5, -1),
     (398.82, 1812, 1256, 1.605, -1),
     (403.95, 1600, 1200, 0.8, 0),
     (417.61, 1612, 1206, 0.856, 0),
     (420.61, 500, 2150, 1.3, 1),
     (437.92, 512, 2156, 1.391, 1),
     (441.72, 1380, 2627, 1.3, 0),
     (446.34, 1392, 2633, 1.391, 0),
     (447.36, 4200, 2750, 1.2, 0),
     (453.62, 4212, 2756, 1.284, 0),
     (455.0, 3600, 2900, 1.0, 0),
     (469.01, 3612, 2906, 1.07, 0),
     (472.08, 4400, 3500, 1.3, 0),
     (480.07, 4412, 3506, 1.391, 0),
     (481.82, 3550, 2150, 1.35, -1),
     (502.43, 3562, 2156, 1.445, -1),
     (506.96, 1090, 3030, 0.75, 0),
     (518.07, 1102, 3036, 0.802, 0),
     (520.51, 1750, 450, 1.25, 0),
     (528.28, 1762, 456, 1.338, 0),
     (529.99, 1750, 450, 1.45, 0),
     (558.8, 1762, 456, 1.552, 0),
     (565.13, 561, 2844, 1.4, 0),
     (568.29, 573, 2850, 1.498, 0),
     (568.99, 950, 3000, 1.15, 0),
     (578.93, 962, 3006, 1.23, 0),
     (581.11, 3500, 3600, 1.2, 0),
     (591.2, 3512, 3606, 1.284, 0),
     (593.41, 3500, 3600, 1.45, 0),
     (605.82, 3512, 3606, 1.552, 0),
     (608.54, 1231, 3271, 1.2, 0),
     (620.46, 1243, 3277, 1.284, 0),
     (623.08, 1231, 3271, 1.45, 0),
     (635.17, 1243, 3277, 1.552, 0),
     (637.82, 1090, 3030, 0.85, 0),
     (645.77, 1102, 3036, 0.909, 0),
     (647.52, 1300, 3300, 0.95, 0),
     (664.07, 1312, 3306, 1.016, 0),
     (667.7, 2150, 3300, 1.35, -1),
     (682.59, 2162, 3306, 1.445, -1),
     (685.86, 2150, 3300, 1.55, -1),
     (695.78, 2162, 3306, 1.659, -1),
     (697.96, 2150, 3300, 1.4, -1),
     (706.36, 2162, 3306, 1.498, -1),
     (708.2, 2500, 2050, 0.42, 0),
     (715.83, 2512, 2056, 0.449, 0),
     (717.5, 2500, 2050, 0.4, 0)]
def cam(t):
    for i in range(len(K)-1):
        a, b = K[i], K[i+1]
        if a[0] <= t <= b[0]:
            u = ease((t-a[0])/(b[0]-a[0]))
            # zoom interpolate in log space
            z = math.exp(math.log(a[3]) + (math.log(b[3])-math.log(a[3]))*u)
            return (a[1]+(b[1]-a[1])*u, a[2]+(b[2]-a[2])*u, z, a[4]+(b[4]-a[4])*u)
    return K[-1][1:]

NG_ABUJA, NG_KANO, NG_MAID = MAPN(600, 652), MAPN(726, 314), MAPN(1248, 333)
NG_CHIBOK, NG_BAGA, NG_DAPCHI = MAPN(1213, 444), MAPN(1329, 184), MAPN(1051, 257)
B_MAID, B_CHIBOK, B_BAGA = MAPB(891, 821), MAPB(786, 1148), MAPB(1130, 377)
B_DAPCHI, B_SAMB = MAPB(311, 594), MAPB(981, 1021)
# tags: world anchor, text, t0, offset(screen px)
TAGS = [(NG_ABUJA, "ABUJA \u2014 THE CAPITAL", 25.36, (30, -70)),
        (NG_CHIBOK, "CHIBOK, BORNO STATE", 41.06, (30, 30)),
        (B_MAID, "MAIDUGURI", 72.83, (30, -60)),
        ((1300, 1035), "MOHAMMED YUSUF", 76.81, (20, 15)),
        ((1600, 2940), "ABUBAKAR SHEKAU", 164.99, (30, 10)),
        (NG_ABUJA, "UNITED NATIONS HQ", 187.89, (-330, 40)),
        (NG_KANO, "KANO", 212.31, (30, -60)),
        ((3050, 2000), "KANO CITY WALL", 218.31, (30, -60)),
        (B_CHIBOK, "GOVERNMENT GIRLS SECONDARY SCHOOL", 280.1, (30, -80)),
        (B_SAMB, "SAMBISA FOREST", 331.82, (40, -40)),
        ((1800, 1250), "#BRINGBACKOURGIRLS", 363.85, (-160, -110)),
        ((2550, 1450), "UNITY FOUNTAIN, ABUJA", 367.55, (30, -70)),
        ((1800, 1250), "MICHELLE OBAMA", 375.47, (60, 60)),
        (NG_BAGA, "BAGA \u2014 LAKE CHAD", 441.72, (-260, -70)),
        (B_DAPCHI, "DAPCHI, YOBE STATE", 565.13, (30, -70)),
        (B_SAMB, "19 MAY 2021", 630.16, (40, 50))]
# lines: A, B, t0, dur, kind
LINES = [(NG_ABUJA, NG_CHIBOK, 41.06, 1.1, "string"),
         (B_CHIBOK, B_SAMB, 331.82, 1.0, "string"),
         (B_MAID, B_BAGA, 441.72, 1.0, "string"),
         ((2150, 3300), B_CHIBOK, 667.7, 1.1, "string")]
ROUTE = [(1036, 3398), (1100, 3340), (1165, 3300), (1231, 3271)]
ELLS = [(B_CHIBOK, 95, 62, 317.46, .5),
        (B_SAMB, 210, 135, 331.82, .6),
        (NG_BAGA, 80, 55, 441.72, .45),
        (B_DAPCHI, 85, 58, 565.13, .45)]


def to_screen(p, C):
    cx, cy, z, r = C; a = math.radians(-r)
    x, y = (p[0]-cx)*z, (p[1]-cy)*z
    return (x*math.cos(a) - y*math.sin(a) + W/2, x*math.sin(a) + y*math.cos(a) + H/2)

def world_M(C):
    cx, cy, z, r = C; a = math.radians(-r); c, s = math.cos(a)*z, math.sin(a)*z
    return np.array([[c, -s, W/2 - c*cx + s*cy], [s, c, H/2 - s*cx - c*cy]], np.float32)

def blend(frame, bgra, M):
    w = cv2.warpAffine(bgra, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    a = w[..., 3:4].astype(np.float32) / 255
    frame[:] = frame * (1 - a) + w[..., :3] * a

def card_M(cd, C, extra_scale=1, dy=0):
    h, w = cd["img"].shape[:2]
    rr = math.radians(cd["rot"]); k = extra_scale / R
    c, s = math.cos(rr)*k, math.sin(rr)*k
    L = np.array([[c, -s, cd["c"][0] - (c*w/2 - s*h/2)], [s, c, cd["c"][1] + dy - (s*w/2 + c*h/2)], [0, 0, 1]])
    Wm = np.vstack([world_M(C), [0, 0, 1]])
    return (Wm @ L)[:2].astype(np.float32)

def wobble_ellipse(c, rx, ry, frac, C, seed=0):
    n = int(90*frac)+2; pts = []
    for i in range(n):
        th = -2.3 + 2*math.pi*1.08*(i/89)*1
        jit = 1 + .04*math.sin(i*.7+seed)
        pts.append(to_screen((c[0]+rx*jit*math.cos(th), c[1]+ry*jit*math.sin(th)), C))
    return np.array(pts, np.int32)

def draw_overlays(img, t, C):
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(pil, "RGBA")
    z = C[2]
    for c, rx, ry, t0, du in ELLS:
        if t < t0: continue
        pts = wobble_ellipse(c, rx, ry, clamp((t-t0)/du), C, seed=t0)
        d.line([tuple(p) for p in pts], fill=RED+(240,), width=max(3, int(5*z)), joint="curve")
    for A_, B_, t0, du, kind in LINES:
        if t < t0: continue
        u = ease((t-t0)/du); a = to_screen(A_, C); b0 = to_screen(B_, C)
        b = (a[0]+(b0[0]-a[0])*u, a[1]+(b0[1]-a[1])*u + math.sin(u*math.pi)*25*z)
        d.line([a, b], fill=RED+(230,), width=max(2, int(4*z)))
        for p in (a, b): d.ellipse([p[0]-7, p[1]-7, p[0]+7, p[1]+7], fill=RED+(255,))
    if t > 331.82:  # route: Chibok -> Sambisa
        u = clamp((t-331.82)/2.0); pts = [to_screen(p, C) for p in ROUTE]
        segs = len(pts)-1; L = u*segs
        for i in range(segs):
            if L <= i: break
            f = min(1, L-i); a, b = pts[i], pts[i+1]; b = (a[0]+(b[0]-a[0])*f, a[1]+(b[1]-a[1])*f)
            n = int(math.dist(a, b)//14)
            for k in range(0, n, 2):
                p, q = k/max(n, 1), min(1, (k+1)/max(n, 1))
                d.line([(a[0]+(b[0]-a[0])*p, a[1]+(b[1]-a[1])*p), (a[0]+(b[0]-a[0])*q, a[1]+(b[1]-a[1])*q)], fill=RED+(240,), width=5)
    if t > 99999.0:  # headline underline unused in this film
        u = ease((t-72.4)/.5); a = to_screen((0, 0), C); b = to_screen((10, 0), C)
        d.line([a, (a[0]+(b[0]-a[0])*u, a[1]+(b[1]-a[1])*u)], fill=RED+(240,), width=max(4, int(6*z)))
    fm = font(MONO, 30)
    for anchor, txt, t0, off in TAGS:
        if t < t0: continue
        life = 1 - ss((t-t0-7)/.5)
        if t > 710.8: life = max(life, ss((t-710.8)/.6))
        if life <= 0: continue
        LA = int(235*life)
        n = min(len(txt), int((t-t0)*22)); s = txt[:n]
        if n < len(txt) or int(t*2.5) % 2 == 0 and t-t0 < 3: s += "_"
        p = to_screen(anchor, C); q = (p[0]+off[0], p[1]+off[1])
        if not (-400 < q[0] < W+100 and -100 < q[1] < H+100): continue
        tw = fm.getbbox(txt + "_")[2]
        d.line([p, (q[0], q[1]+22)], fill=RED+(LA,), width=2)
        d.ellipse([p[0]-6, p[1]-6, p[0]+6, p[1]+6], fill=RED+(LA,))
        d.rectangle([q[0]-10, q[1]-4, q[0]+tw+10, q[1]+44], fill=(14, 14, 14, LA))
        d.text((q[0], q[1]+2), s, font=fm, fill=(235, 235, 228, LA))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

def text_center(d, y, s, f, fill):
    w = f.getbbox(s)[2]; d.text(((W-w)/2, y), s, font=f, fill=fill)

YEAR_CARDS = [(71.33, "MAIDUGURI", "2002"),
              (133.23, "JULY", "2009"),
              (187.39, "26 AUGUST", "2011"),
              (211.81, "20 JANUARY", "2012"),
              (253.5, "14 APRIL", "2014"),
              (441.22, "JANUARY", "2015"),
              (564.63, "19 FEBRUARY", "2018"),
              (614.08, "19 MAY", "2021")]
DISC_LINES = ["This film documents real terrorist attacks and kidnappings,",
              "including the abduction of schoolgirls, as recorded by the",
              "United Nations, Amnesty International and international",
              "news agencies. The events are told in full.",
              "Viewer discretion is advised."]
WARN_LINES = ["This video contains real images of victims and",
              "graphic historical material.",
              "Viewer discretion is advised."]

def screen_overlays(img, t):
    out = img.astype(np.float32)
    # BEAT -1 — warning card, 0-4s, typed on the board surface
    if t < 4.0:
        a = ss(t/.5) * (1 - ss((t-3.55)/.45))
        out *= 1 - .62*a
        pil = Image.fromarray(cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(pil, "RGBA")
        al = int(255*a)
        text_center(d, 290, "WARNING", font(SERIF, 84), RED+(al,))
        d.line([(700, 398), (1220, 398)], fill=RED+(al,), width=4)
        full = "\n".join(WARN_LINES)
        n = min(len(full), int(max(0, t-.6)*95))
        shown = full[:n].split("\n")
        fb = font(MONO, 31)
        for i, ln in enumerate(WARN_LINES):
            part = shown[i] if i < len(shown) else ""
            text_center(d, 452 + i*52, part, fb, (222, 222, 214, al))
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    # BEAT 0 — disclaimer card, 4-9s, typed on the board surface
    td = t - 4.0
    if td < 5.05:
        a = ss(td/.5) * (1 - ss((td-4.55)/.45))
        out *= 1 - .62*a
        pil = Image.fromarray(cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(pil, "RGBA")
        al = int(255*a)
        text_center(d, 300, "DISCLAIMER", font(SERIF, 66), (240, 236, 225, al))
        d.line([(760, 396), (1160, 396)], fill=RED+(al,), width=3)
        full = "\n".join(DISC_LINES)
        n = min(len(full), int(max(0, td-.6)*95))
        shown = full[:n].split("\n")
        fb = font(MONO, 31)
        for i, ln in enumerate(DISC_LINES):
            part = shown[i] if i < len(shown) else ""
            text_center(d, 452 + i*52, part, fb, (222, 222, 214, al))
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    # year cards
    for t0, dtext, yr in YEAR_CARDS:
        if t0 < t < t0 + 4.6:
            a = ss((t-t0)/.3) * (1-ss((t-t0-4.2)/.4))
            out *= 1 - .45*a
            fl = math.exp(-(t-t0)*5) * a
            yy, xx = np.ogrid[:H, :W]; g = np.exp(-(((xx-W/2)/700)**2 + ((yy-H/2)/400)**2))
            out += (g*fl*120)[..., None] * np.array([40, 120, 230]) / 230
            pil = Image.fromarray(cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(pil, "RGBA")
            al = int(255*a)
            text_center(d, 340, dtext, font(MONO, 44), (220, 220, 210, al))
            text_center(d, 420, yr, font(SERIF, 190), (240, 236, 225, al))
            d.line([(560, 540), (860, 540)], fill=(200, 200, 190, al), width=2); d.line([(1060, 540), (1360, 540)], fill=(200, 200, 190, al), width=2)
            return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    # thesis at the hook's close
    T0 = 61.68
    if T0 < t < T0 + 8.6:
        a = ss((t-T0)/.5) * (1-ss((t-T0-8.0)/.5))
        out *= 1 - .55*a
        pil = Image.fromarray(cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(pil, "RGBA")
        al = int(255*a); f1 = font(MONO, 50); s1 = "ONE SCHOOL. ONE NIGHT."
        n = min(len(s1), int(max(0, t-T0-.4)*16)); w1 = f1.getbbox(s1)[2]; x1 = (W-w1)/2
        d.text((x1, 400), s1[:n], font=f1, fill=(220, 220, 212, al))
        if t > T0 + 2.2:
            u = ease((t-T0-2.2)/.5); d.line([(x1-10, 468), (x1-10+(w1+20)*u, 468)], fill=RED+(al,), width=6)
        if t > T0 + 3.4:
            f2 = font(SERIF, 150); s2 = "276 GIRLS"; n2 = min(len(s2), int((t-T0-3.4)*12)); w2 = f2.getbbox(s2 + ".")[2]
            d.text(((W-w2)/2, 500), s2[:n2], font=f2, fill=(242, 238, 228, al))
            if n2 == len(s2): d.text(((W-w2)/2 + f2.getbbox(s2)[2], 500), ".", font=f2, fill=RED+(al,))
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    # end title
    if t > 710.8:
        a = ss((t-710.8)/.6); fade = 1 - ss((t-716.3)/1.2)
        out *= (1 - .85*a)
        pil = Image.fromarray(cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(pil, "RGBA")
        text_center(d, 330, "THE NIGHT THEY TOOK", font(SERIF, 118), (240, 236, 225, int(255*a)))
        text_center(d, 480, "276 GIRLS", font(SERIF, 170), RED+(int(255*a),))
        text_center(d, 700, "BOKO HARAM AND THE CHIBOK KIDNAPPING", font(MONO, 34), (220, 220, 212, int(255*a)))
        o = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        if 710.8 < t < 710.8 + .5:  # glitch slices
            for k in range(6):
                y = int(rng.integers(320, 680)); hh = int(rng.integers(8, 30)); sh = int(rng.integers(-60, 60))
                o[y:y+hh] = np.roll(o[y:y+hh], sh, axis=1)
        return (o * fade).astype(np.uint8)
    return np.clip(out, 0, 255).astype(np.uint8)


def build():
    add(make_card(IMG["mosque"], 1000), 950, 800, -2, 24.36)
    add(make_paper([("14 APRIL 2014", 30), ("NYANYA, ABUJA \u2014 88 DEAD", 28), ("CHIBOK \u2014 276 GIRLS TAKEN", 28), ("ONE DAY. TWO BLOWS.", 28)], 560, 430), 1800, 1250, -1.5, 30.86)
    add(make_card(IMG["hills"], 900, crop=(0, 0, 3488, 2050)), 1600, 3150, 1.5, 44.06)
    add(make_card(IMG["maiduguri"], 920), 2350, 800, 2, 71.83)
    add(make_card(IMG["yusuf"], 560), 1300, 720, -1.5, 75.81)
    add(make_paper([("THE NAME", 30), ("BOKO \u2014 THE BOOK:", 28), ("WESTERN LEARNING", 28), ("HARAM \u2014 FORBIDDEN", 28)], 520, 430), 1750, 1650, 1.5, 96.71)
    add(make_card(IMG["gate"], 880), 1900, 2600, -1.5, 135.53)
    add(make_card(IMG["policeman"], 400), 1010, 1420, 1.5, 149.69)
    add(make_paper([("30 JULY 2009", 30), ("YUSUF KILLED", 28), ("IN POLICE CUSTODY", 28), ("MAIDUGURI", 28)], 520, 430), 500, 1500, -2, 150.19)
    add(make_card(IMG["bauchi"], 850), 1150, 1950, 2, 158.27)
    add(make_card(IMG["shekau"], 330), 1600, 2700, -2, 164.49)
    add(make_card(IMG["police"], 640), 3350, 1330, 1.5, 176.75)
    add(make_card(IMG["assembly"], 820), 3850, 980, -2, 176.75)
    add(make_paper([("26 AUGUST 2011", 30), ("UNITED NATIONS", 28), ("HEADQUARTERS BOMBED", 28), ("ABUJA \u2014 20+ KILLED", 28)], 540, 430), 500, 600, 2, 187.39)
    add(make_card(IMG["kano"], 950), 2400, 1650, -1.5, 211.31)
    add(make_card(IMG["wall"], 850), 3050, 2000, 2, 218.31)
    add(make_paper([("20 JANUARY 2012 \u2014 KANO", 30), ("185 DEAD IN ONE DAY", 28), ("150 OF THEM CIVILIANS", 28)], 560, 360), 1750, 2080, 1, 233.01)
    add(make_card(IMG["night"], 950), 2250, 750, 1.5, 252.8)
    add(make_card(IMG["nyanya"], 850), 4300, 1400, -1.5, 260.64)
    add(make_card(IMG["bush"], 1000), 2900, 2700, -2, 279.1)
    add(make_card(IMG["school"], 760), 700, 3550, 1.5, 279.6)
    add(make_card(IMG["woodland"], 850), 800, 2600, 1.5, 332.74)
    add(make_card(IMG["fountain"], 880), 2550, 1450, -2, 366.55)
    add(make_paper([("THE RELEASES", 30), ("OCT 2016 \u2014 21 GIRLS", 28), ("MAY 2017 \u2014 82 GIRLS", 28), ("TALKS + PRISONER SWAPS", 28)], 540, 430), 500, 2150, -1.5, 420.11)
    add(make_card(IMG["lake"], 950), 4200, 2750, 2, 446.36)
    add(make_card(IMG["army"], 760), 4550, 2500, -1.5, 446.36)
    add(make_card(IMG["modis"], 850), 3350, 2900, 1.5, 446.96000000000004)
    add(make_card(IMG["sat"], 760), 4400, 3500, -2, 471.08)
    add(make_paper([("BAGA \u2014 JANUARY 2015", 30), ("620 BUILDINGS \u2014 BAGA", 28), ("3,100 \u2014 DORON BAGA", 28), ("SATELLITE COUNT", 28)], 560, 430), 4050, 3350, 1.5, 471.58)
    add(make_paper([("HOW MANY DIED AT BAGA?", 30), ("AMNESTY: UP TO 2,000", 28), ("MILITARY: ABOUT 150", 28), ("NEVER SETTLED", 28)], 580, 430), 3550, 2150, -1, 481.32)
    add(make_paper([("TWO FACTIONS", 30), ("SHEKAU \u2014 BOKO HARAM", 28), ("SAMBISA FOREST", 28), ("AL-BARNAWI \u2014 ISWAP", 28), ("LAKE CHAD", 28)], 580, 500), 1750, 450, 1, 520.01)
    add(make_card(IMG["yobe"], 780, crop=(1750, 0, 5472, 3648)), 900, 3200, -1.5, 564.63)
    add(make_paper([("LEAH SHARIBU", 30), ("ONLY CHRISTIAN TAKEN", 28), ("FROM DAPCHI", 28), ("HELD FOR REFUSING", 28), ("TO CONVERT", 28)], 540, 500), 3500, 3600, -1.5, 592.91)
    add(make_card(IMG["aerial"], 820), 1600, 3620, 2, 646.52)
    add(make_paper([("THE COUNT", 30), ("276 TAKEN \u2014 APR 2014", 28), ("82 ESCAPED", 28), ("103 FREED BY TALKS", 28), ("91 STILL MISSING", 28), ("UN \u2014 SEPT 2025", 28)], 560, 500), 2150, 3300, 2, 667.2)
    return [(make_stamp("276 TAKEN"), (1500, 3560), -10, 317.46),
            (make_stamp("DISPUTED"), (3550, 2320), -11, 481.82),
            (make_stamp("STILL MISSING"), (2150, 3520), -9, 685.86)]


def render(frames, out):
    bg = build_bg(); stamp = build()
    yy, xx = np.ogrid[:H, :W]; vig = 1 - .45*np.clip(((xx-W/2)/(W*.62))**2 + ((yy-H/2)/(H*.62))**2, 0, 1)
    vig = vig[..., None].astype(np.float32)
    grains = [rng.normal(0, 7, (H, W, 1)).astype(np.float32) for _ in range(6)]
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                           "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    for fi in frames:
        t = fi / FPS; C = list(cam(t))
        for st in (317.46, 481.82, 685.86):  # shakes: stamps
            if st < t < st+.35:
                k = (1-(t-st)/.35)*14; C[0] += k*math.sin(t*90)/C[2]; C[1] += k*math.cos(t*77)/C[2]
        frame = cv2.warpAffine(bg, world_M(C), (W, H), flags=cv2.INTER_LINEAR, borderValue=(38, 38, 24)).astype(np.float32)
        for cd in CARDS:
            if t < cd["t0"]: continue
            u = (t - cd["t0"]) / .45
            sc = 1.12 - .12*backout(u); dy = -60*(1-ease(u))
            p = to_screen(cd["c"], C); r = max(cd["img"].shape[:2]) / R * C[2]
            if p[0]+r < 0 or p[0]-r > W or p[1]+r < 0 or p[1]-r > H: continue
            im = cd["img"]
            if u < 1:
                im = im.copy(); im[..., 3] = (im[..., 3] * ss(u*1.6)).astype(np.uint8)
            blend(frame, im, card_M(dict(cd, img=im), C, sc, dy))
        for simg, spos, srot, st0 in stamp:
            if t > st0:
                u = (t-st0)/.2; sc = 1.6 - .6*backout(u, 2.2)
                sd = dict(img=simg, c=spos, rot=srot)
                blend(frame, simg, card_M(sd, C, sc))
        frame = np.clip(frame, 0, 255).astype(np.uint8)
        frame = draw_overlays(frame, t, C)
        frame = screen_overlays(frame, t)
        f = frame.astype(np.float32)
        # fired flash + rgb split
        for st in ():
            if st < t < st+.3:
                k = 1-(t-st)/.3; f = f + 160*k
                f[..., 2] = np.roll(f[..., 2], int(12*k), axis=1); f[..., 0] = np.roll(f[..., 0], -int(12*k), axis=1)
        if any(st < t < st+.2 for st in (317.46, 481.82, 685.86)):
            f[..., 2] = np.roll(f[..., 2], 10, axis=1); f[..., 0] = np.roll(f[..., 0], -10, axis=1)
        f = f * vig + grains[fi % 6]
        if t < .5: f *= t/.5
        ff.stdin.write(np.clip(f, 0, 255).astype(np.uint8).tobytes())
    ff.stdin.close(); ff.wait()

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "stills":
        ts = [float(x) for x in sys.argv[2].split(",")]
        render([int(t*FPS) for t in ts], "stills.mp4")
    else:
        render(range(int(sys.argv[2]), int(sys.argv[3])), sys.argv[4])
