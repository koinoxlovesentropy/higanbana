#!/usr/bin/env python3
"""Higanbana: "until we meet again".

A red spider lily drawn as a point cloud with pygame-ce and numpy.

Words in 47 languages swirl into a bud, the flower opens, a sphere of text
saying "until we meet again" collapses into it and a whole field blooms.
Spider lily flowers and leaves never meet: the leaves only come out after the
flower is gone. In Japanese flower language one of its meanings is "looking
forward to the day we meet again".

Every part is rebuilt each frame from parametric shapes and sampled as points.
Point energy is area * (f/z)^2 with a cap, so surfaces look solid from far away
and single fibers show up close. Points are drawn additively.

  python higanbana.py                                # live preview
  python higanbana.py --snap 2,6,9,13,16 --out snaps
  python higanbana.py --video higanbana.mp4          # needs ffmpeg
"""
import argparse
import math
import os
import subprocess
import time

import numpy as np
import pygame as pg

F32 = np.float32
FPS = 60
T_END = 16.4
FOV = 38.0                       # vertical fov, degrees
UP = np.array([0, 1, 0], F32)
FONT_DIR = r"C:\Windows\Fonts"

# ---- timeline (s)
T_RISE = 3.3                     # stem grows, bud rises
RISE = 26.0                      # rise height (cm)
T_BLOOM = 3.4                    # main flower opens; bud pulses until then
T_WORDS = (7.0, 9.8)             # word sphere in / starts breaking up
T_FIELD = 9.9                    # field starts blooming
T_RING = 10.5                    # sphere collapses into the flower, light ring
RING_V = 170.0                   # ring speed (cm/s)
T_QUOTE = 13.2
PHASES = (("bud", 0.0, (255, 95, 140)), ("stem", 1.3, (90, 235, 180)), ("bloom", 3.4, (255, 70, 90)),
          ("words", 7.0, (140, 255, 215)), ("field", 9.9, (255, 200, 110)), ("quote", 13.2, (235, 235, 235)))

# camera keys: t, azimuth, elevation, distance (cm), target y (cm), screen offset (px @1920)
CAM_KEYS = np.array([
    [0.0, -2.20, 0.00, 15.0, 43.4, 0.0],      # orbit ~155° around the bud, rising from below
    [1.7, -0.80, 0.20, 12.8, 43.0, 0.0],
    [3.3, 0.40, 0.24, 24.0, 41.5, 0.0],
    [5.2, 0.80, 0.36, 31.0, 40.5, 0.0],
    [7.1, 1.00, 0.36, 30.0, 41.0, 0.0],
    [9.5, 1.26, 0.18, 46.0, 40.0, 0.0],
    [12.1, 1.48, -0.02, 86.0, 37.5, -150.0],
    [14.5, 1.60, -0.05, 96.0, 38.0, -225.0],
    [16.4, 1.67, -0.05, 100.0, 38.0, -235.0],
])

# ---- colors (linear, 0..1)
C_PETAL_DEEP = np.array([0.80, 0.05, 0.13], F32)
C_PETAL = np.array([1.00, 0.16, 0.26], F32)
C_PETAL_TIP = np.array([1.00, 0.42, 0.55], F32)
C_STAMEN = np.array([1.00, 0.24, 0.34], F32)
C_ANTHER = np.array([1.00, 0.76, 0.36], F32)
C_STIGMA = np.array([1.00, 0.80, 0.88], F32)
C_STEM = np.array([0.20, 0.88, 0.62], F32)
C_TEXT = np.array([0.48, 1.00, 0.80], F32)
C_GOLD = np.array([1.00, 0.74, 0.36], F32)
C_PINK = np.array([1.00, 0.40, 0.62], F32)
C_HAZE = np.array([0.55, 0.03, 0.08], F32)
C_GLOW = np.array([0.60, 0.05, 0.14], F32)
C_CORE = np.array([1.00, 0.70, 0.42], F32)
C_WORD_PINK = np.array([1.00, 0.45, 0.75], F32)
C_WORD_MINT = np.array([0.35, 1.00, 0.78], F32)
LIGHT = np.array([-0.45, 0.75, 0.50], F32)
LIGHT /= np.linalg.norm(LIGHT)

EXPOSURE = 1.7
E_CAP = 0.55                     # per-point energy cap, keeps close-ups fibrous

LOD = {
    "main": dict(W=17, S=320, SS=520, NA=36, NPED=40, NF=40, NSP=900),
    "near": dict(W=8, S=90, SS=110, NA=12, NPED=10, NF=8, NSP=160),
    "far": dict(W=4, S=36, SS=60, NA=6, NPED=6, NF=5, NSP=60),
}

# "until we meet again": language, text, font (None = auto for latin/cyrillic/greek), script, rtl
PHRASES = [
    ("English", "until we meet again", None, None, False),
    ("Türkçe", "tekrar görüşene dek", None, None, False),
    ("日本語", "また会う日まで", "simsun.ttc", None, False),
    ("한국어", "다시 만날 때까지", "malgun.ttf", None, False),
    ("中文", "后会有期", "simsun.ttc", None, False),
    ("Français", "jusqu’à ce qu’on se revoie", None, None, False),
    ("Español", "hasta que nos volvamos a ver", None, None, False),
    ("Italiano", "finché non ci rivedremo", None, None, False),
    ("Português", "até nos vermos de novo", None, None, False),
    ("Deutsch", "bis wir uns wiedersehen", None, None, False),
    ("Nederlands", "tot we elkaar weer zien", None, None, False),
    ("Русский", "до новой встречи", None, None, False),
    ("Українська", "до нової зустрічі", None, None, False),
    ("Ελληνικά", "μέχρι να ξανασυναντηθούμε", None, None, False),
    ("Polski", "do ponownego spotkania", None, None, False),
    ("Svenska", "tills vi ses igen", None, None, False),
    ("Norsk", "til vi ses igjen", None, None, False),
    ("Dansk", "indtil vi ses igen", None, None, False),
    ("Suomi", "kunnes tapaamme taas", None, None, False),
    ("Azərbaycan", "yenidən görüşənədək", None, None, False),
    ("فارسی", "تا دیدار دوباره", "times.ttf", "Arab", True),
    ("العربية", "حتى نلتقي مجددًا", "times.ttf", "Arab", True),
    ("עברית", "להתראות", "times.ttf", "Hebr", True),
    ("हिन्दी", "फिर मिलेंगे", "Nirmala.ttc", "Deva", False),
    ("বাংলা", "আবার দেখা হবে", "Nirmala.ttc", "Beng", False),
    ("Indonesia", "sampai jumpa lagi", None, None, False),
    ("Tiếng Việt", "hẹn gặp lại", None, None, False),
    ("ʻŌlelo Hawaiʻi", "a hui hou", None, None, False),
    ("Čeština", "na shledanou", None, None, False),
    ("Magyar", "viszontlátásra", None, None, False),
    ("Română", "până ne revedem", None, None, False),
    ("Esperanto", "ĝis revido", None, None, False),
    ("ქართული", "ნახვამდის", "sylfaen.ttf", None, False),
    ("Հայերեն", "ցտեսություն", "sylfaen.ttf", None, False),
    ("ไทย", "แล้วพบกันใหม่", "LEELAWAD.TTF", "Thai", False),
    ("Қазақ", "қайта көріскенше", None, None, False),
    ("Oʻzbek", "yana koʻrishguncha", None, None, False),
    ("Kiswahili", "tutaonana tena", None, None, False),
    ("Tagalog", "hanggang sa muli", None, None, False),
    ("Български", "до нова среща", None, None, False),
    ("Srpski / Hrvatski", "do ponovnog viđenja", None, None, False),
    ("Lietuvių", "iki pasimatymo", None, None, False),
    ("Latviešu", "uz redzēšanos", None, None, False),
    ("Eesti", "nägemiseni", None, None, False),
    ("Shqip", "mirupafshim", None, None, False),
    ("Íslenska", "sjáumst aftur", None, None, False),
    ("Cymraeg", "tan y tro nesaf", None, None, False),
]
QUOTE = ("Let's run away together.",)


def sm(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def lerp(a, b, t):
    return a + (b - a) * t


def spring(x, z=0.62, w=2.3):
    """Damped spring 0 -> 1 with ~8% overshoot (petals curl a bit past and settle)."""
    x = np.maximum(x, 0.0)
    wd = w * math.sqrt(1 - z * z)
    return 1 - np.exp(-z * w * x) * (np.cos(wd * x) + z * w / wd * np.sin(wd * x))


def nrm(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def unit_disk(rng, n):
    r = np.sqrt(rng.random(n))
    a = rng.random(n) * 2 * np.pi
    return np.stack([r * np.cos(a), r * np.sin(a)], 1).astype(F32)


# ---------------------------------------------------------------- fonts
class Fonts:
    AUTO = ("GARA.TTF", "pala.ttf", "cambria.ttc", "times.ttf")

    def __init__(self):
        self.cache = {}

    def font(self, file, size, script=None, rtl=False):
        key = (file, size, script, rtl)
        if key not in self.cache:
            f = pg.font.Font(os.path.join(FONT_DIR, file), size)
            if script:
                f.set_script(script)
            if rtl:
                f.set_direction(pg.DIRECTION_RTL)
            self.cache[key] = f
        return self.cache[key]

    def has_glyphs(self, file, text):
        """Missing glyphs still render as a .notdef box and metrics() still returns values,
        so each char is compared against the render of an unassigned code point (U+0378)."""
        f = self.font(file, 32)
        notdef = pg.image.tobytes(f.render("\u0378", True, (255, 255, 255)), "RGBA")
        for ch in set(text) - {" "}:
            if pg.image.tobytes(f.render(ch, True, (255, 255, 255)), "RGBA") == notdef:
                return False
        return True

    def pick(self, text, size):
        key = ("pick", text)
        if key not in self.cache:
            self.cache[key] = next((f for f in self.AUTO if self.has_glyphs(f, text)), None)
            if self.cache[key] is None:
                raise ValueError(f"no font has glyphs for: {text}")
        return self.cache[key]

    def mask(self, idx, size):
        """Alpha mask of PHRASES[idx], (h, w) float32."""
        key = ("mask", idx, size)
        if key not in self.cache:
            _, text, file, script, rtl = PHRASES[idx]
            file = file or self.pick(text, size)
            surf = self.font(file, size, script, rtl).render(text, True, (255, 255, 255))
            self.cache[key] = pg.surfarray.array_alpha(surf).T.astype(F32) / 255.0
        return self.cache[key]


# ---------------------------------------------------------------- flower
class Flower:
    """Spider lily: stem + umbel of florets (6 petals, 6 stamens, 1 pistil each)."""

    def __init__(self, seed, base, height, lod, yaw=0.0, n_florets=6, scale=1.0, tint=(1, 1, 1), stem_gain=1.0,
                 petal_gain=1.0, stamen_gain=1.0):
        rng = np.random.default_rng(seed)
        self.lod = LOD[lod]
        self.base = np.asarray(base, F32)
        self.h = float(height)
        self.sc = scale
        self.tint = np.asarray(tint, F32)
        self.stem_gain = stem_gain
        self.petal_gain = petal_gain
        self.stamen_gain = stamen_gain
        bend = rng.normal(0, 0.03 * height, 2)
        self.bend = np.array([bend[0], 0, bend[1]], F32)
        self.top = self.base + np.array([0, height, 0], F32) + self.bend
        nf = self.nf = n_florets
        self.phi = (yaw + 2 * np.pi * np.arange(nf) / nf + rng.normal(0, 0.18, nf)).astype(F32)
        self.el = rng.uniform(-0.05, 0.40, nf).astype(F32)
        self.delay = rng.uniform(0, 0.45, nf).astype(F32)
        prot = rng.uniform(0, 2 * np.pi, nf)
        P, Q = nf * 6, nf * 7
        self.beta = (2 * np.pi * np.tile(np.arange(6), nf) / 6 + np.repeat(prot, 6)
                     + rng.normal(0, 0.1, P)).astype(F32)
        self.curl_j = rng.uniform(0.85, 1.12, P).astype(F32)
        self.len_j = rng.uniform(0.9, 1.1, P).astype(F32)
        self.wph = rng.uniform(0, 2 * np.pi, P).astype(F32)
        self.twist = rng.normal(0, 0.5, P).astype(F32)
        self.sbeta = (2 * np.pi * np.tile(np.arange(7), nf) / 6 + np.repeat(prot, 7) + np.pi / 6
                      + rng.normal(0, 0.12, Q)).astype(F32)
        self.slen = rng.uniform(0.85, 1.1, Q).astype(F32)
        self.sbend = rng.uniform(0.7, 1.25, Q).astype(F32)
        self.pist = (np.tile(np.arange(7), nf) == 6)

        L = self.lod
        W, S, SS, NA, NPED = L["W"], L["S"], L["SS"], L["NA"], L["NPED"]
        self.s_p = np.linspace(0, 1, S, dtype=F32)
        self.s_s = np.linspace(0, 1, SS, dtype=F32)
        self.w = np.linspace(-1, 1, W, dtype=F32)
        prof = self.s_p ** 0.4 * (1 - self.s_p) ** 0.55
        self.hw_prof = (prof / prof.max()).astype(F32)
        self.jp = (rng.normal(0, 1, (P, W, S, 3)) * 0.010 * scale).astype(F32)
        self.js = (rng.normal(0, 1, (Q, SS, 3)) * 0.006 * scale).astype(F32)
        an = rng.normal(0, 1, (Q, NA, 3)).astype(F32)
        self.anth = an * np.array([0.10, 0.06, 0.10], F32) * scale
        self.n_head = P * W * S + Q * SS + Q * NA + nf * NPED
        self.disk_head = unit_disk(rng, self.n_head)
        self._key = None
        self.core_n = 0
        self._build_stem(rng)

    def enable_core(self, n=1100, seed=3):
        """Point cloud inside the bud for the light leaking between the petals."""
        rng = np.random.default_rng(seed)
        self.core_n = n
        self.core_u = rng.random((self.nf, n)).astype(F32)
        d = rng.normal(0, 1, (self.nf, n, 3))
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        self.core_dir = (d * np.sqrt(rng.random((self.nf, n, 1)))).astype(F32)
        self.core_disk = unit_disk(rng, self.nf * n)
        self._key = None

    def _build_stem(self, rng):
        L = self.lod
        nfib, nsp = L["NF"], L["NSP"]
        y = np.linspace(0, self.h, nsp, dtype=F32)
        yf = y / self.h
        th = 2 * np.pi * np.arange(nfib, dtype=F32)[:, None] / nfib + 0.35 * yf[None]
        r = (0.46 - 0.10 * yf)[None] * self.sc
        n = np.stack([np.cos(th), np.zeros_like(th), np.sin(th)], -1)
        c = self.base + y[:, None] * UP + (yf ** 2)[:, None] * self.bend
        X = c[None] + r[..., None] * n
        X += rng.normal(0, 0.006 * self.sc, X.shape).astype(F32)
        lam = np.maximum((n * LIGHT).sum(-1), 0)
        shade = (0.35 + 0.65 * lam)
        self.stem_X = X.reshape(-1, 3).astype(F32)
        self.stem_rgb = (C_STEM * (shade * self.stem_gain)[..., None]).reshape(-1, 3).astype(F32)
        area = np.broadcast_to((self.h / nsp) * (2 * np.pi * r / nfib), (nfib, nsp))
        self.stem_area = np.ascontiguousarray(area).reshape(-1).astype(F32)
        self.stem_yf = np.broadcast_to(yf, (nfib, nsp)).reshape(-1).astype(F32)
        self.disk_stem = unit_disk(rng, len(self.stem_X))

    def head(self, bf):
        """Head points for floret open amounts bf (nf,): X, rgb, area."""
        key = np.round(bf, 4).tobytes()
        if key == self._key:
            return self._cache
        nf, sc, L = self.nf, self.sc, self.lod
        W, S, SS, NPED = L["W"], L["S"], L["SS"], L["NPED"]

        # floret frame: a axis, t tangent (horizontal), v = a x t
        bsf = sm(np.clip(bf, 0, 1))
        el = lerp(1.40, self.el, sm(np.clip(bf * 1.25, 0, 1)))
        phi = self.phi
        r = np.stack([np.cos(phi), np.zeros_like(phi), np.sin(phi)], 1)
        tt = np.stack([-np.sin(phi), np.zeros_like(phi), np.cos(phi)], 1)
        a = np.cos(el)[:, None] * r + np.sin(el)[:, None] * UP
        v = np.cross(a, tt)
        ped = lerp(0.3, 1.9, bsf) * sc
        P0 = self.top + a * ped[:, None]

        # --- petals: open outward, then curl back more toward the tip
        fi = np.repeat(np.arange(nf), 6)
        b = bf[fi]
        bs = bsf[fi]
        A, T_, V = a[fi], tt[fi], v[fi]
        e = np.cos(self.beta)[:, None] * T_ + np.sin(self.beta)[:, None] * V
        B = np.cross(A, e)
        # closed bud: petal bulges out, tip curls in (negative curl)
        psi0 = lerp(0.30, 0.58, b)
        curl = lerp(-0.78, 3.0, b) * self.curl_j
        Lp = lerp(2.3, 4.7, bs) * self.len_j * sc
        hw0 = lerp(0.21, 0.30, bs) * sc
        s = self.s_p
        psi = psi0[:, None] + curl[:, None] * (s ** 1.7)[None]
        Tg = np.cos(psi)[..., None] * A[:, None] + np.sin(psi)[..., None] * e[:, None]
        ds = (Lp / (S - 1))[:, None, None]
        C = P0[fi][:, None] + (np.cumsum(Tg, 1) - Tg[:, :1]) * ds
        Nn = np.cross(Tg, B[:, None])
        tw = (self.twist * bs)[:, None] * s[None]
        ct, st = np.cos(tw)[..., None], np.sin(tw)[..., None]
        Bt = ct * B[:, None] + st * Nn
        Nt = ct * Nn - st * B[:, None]
        hw = hw0[:, None] * self.hw_prof[None]
        w = self.w
        amp = (lerp(0.01, 0.13, bs) * sc)[:, None, None]
        wave = amp * (np.abs(w) ** 1.5)[None, :, None] * np.sin(
            2 * np.pi * 4.5 * s[None, None] + self.wph[:, None, None] + 2.5 * w[None, :, None])
        X = (C[:, None] + (w[None, :, None] * hw[:, None])[..., None] * Bt[:, None]
             + wave[..., None] * Nt[:, None] + self.jp)
        lam = np.abs((Nt * LIGHT).sum(-1))
        occ = 0.40 + 0.60 * sm(s / 0.3)
        k = ((0.35 + 0.65 * lam) * occ[None])[:, None, :] * (1 + 0.7 * (np.abs(w) > 0.99))[None, :, None]
        tc = (s ** 1.5 * 0.75)[None, :, None]
        col = lerp(C_PETAL, C_PETAL_TIP, tc)
        col = lerp(C_PETAL_DEEP, col, (0.35 + 0.65 * bs)[:, None, None])
        col = lerp(C_PETAL_DEEP, col, sm(s / 0.35)[None, :, None])
        rgb_p = (col[:, None] * k[..., None]).reshape(-1, 3) * self.petal_gain
        if self.core_n:                              # dim petals a bit in bud so the inner glow shows
            rgb_p = rgb_p * float(lerp(0.85, 1.0, sm(bf.mean() / 0.3)))
        N_p = np.broadcast_to(Nt[:, None], X.shape).reshape(-1, 3)
        area_p = np.broadcast_to((ds[:, :, 0] * (2 * hw / (W - 1)))[:, None, :], (len(fi), W, S)).reshape(-1)
        X_p = X.reshape(-1, 3)

        # --- stamens and pistil: long arcs curving up at the tip
        fq = np.repeat(np.arange(nf), 7)
        bq = bf[fq]
        Aq, Tq, Vq = a[fq], tt[fq], v[fq]
        eq = np.cos(self.sbeta)[:, None] * Tq + np.sin(self.sbeta)[:, None] * Vq
        g0 = np.where(self.pist, 0.08, 0.32)[:, None]
        T0 = nrm(np.cos(g0) * Aq + np.sin(g0) * eq)
        T1 = nrm(UP[None] + 0.5 * Aq + (0.4 * self.sbend)[:, None] * eq)
        grow = sm(np.clip((bq - 0.15) / 0.85, 0, 1))
        Ls = lerp(1.3, 8.8, grow) * self.slen * np.where(self.pist, 1.08, 1.0) * sc
        kk = (self.s_s ** 1.25)[None] * np.clip(bq, 0, 1.1)[:, None]
        Tm = nrm((1 - kk)[..., None] * T0[:, None] + kk[..., None] * T1[:, None])
        dss = (Ls / (SS - 1))[:, None, None]
        Cs = P0[fq][:, None] + (np.cumsum(Tm, 1) - Tm[:, :1]) * dss + self.js
        vis = (0.25 + 0.75 * sm((bq - 0.1) / 0.5))[:, None]
        rgb_s = np.broadcast_to(C_STAMEN, (len(fq), SS, 3)) * (vis * (0.55 + 0.45 * self.s_s[None]))[..., None] * self.stamen_gain
        area_s = np.broadcast_to(dss[:, :, 0] * 0.16 * sc, (len(fq), SS))
        tip = Cs[:, -1]
        Xa = tip[:, None] + self.anth
        ca = np.where(self.pist[:, None], C_STIGMA, C_ANTHER)
        av = sm((bq - 0.3) / 0.4)
        rgb_a = np.broadcast_to(ca[:, None] * av[:, None, None], Xa.shape) * min(self.stamen_gain, 1.6)
        area_a = np.full(Xa.shape[:2], 0.012 * sc * sc, F32)

        # --- pedicels
        u = np.linspace(0, 1, NPED, dtype=F32)
        Xd = self.top + (a * ped[:, None])[:, None] * u[None, :, None]
        rgb_d = np.broadcast_to(C_STEM * 0.8, Xd.shape)
        area_d = np.broadcast_to((ped / NPED * 0.12 * sc)[:, None], Xd.shape[:2])

        X = np.concatenate([X_p, Cs.reshape(-1, 3), Xa.reshape(-1, 3), Xd.reshape(-1, 3)]).astype(F32)
        rgb = np.concatenate([rgb_p, rgb_s.reshape(-1, 3), rgb_a.reshape(-1, 3),
                              rgb_d.reshape(-1, 3)]).astype(F32) * self.tint
        area = np.concatenate([area_p, area_s.reshape(-1), area_a.reshape(-1), area_d.reshape(-1)]).astype(F32)
        Nall = np.zeros_like(X)                      # no normal -> zero (no fresnel)
        Nall[:len(N_p)] = N_p
        if self.core_n:
            nc = self.core_n
            u = self.core_u * 0.85 + 0.05
            rad = (0.9 * hw0[::6][:, None] * np.sin(np.pi * u) ** 0.8)[..., None]
            Lm = Lp.reshape(nf, 6).mean(1)[:, None, None]
            self.core_X = (P0[:, None] + a[:, None] * (u[..., None] * Lm)
                           + rad * self.core_dir).reshape(-1, 3).astype(F32)
        self._key, self._cache = key, (X, rgb, area, Nall)
        return self._cache

    def sway(self, X, vec):
        """Wind: offset grows with height squared, zero at the base."""
        y = np.clip((X[:, 1] - self.base[1]) / self.h, 0, 1.4)
        return X + (y * y)[:, None] * vec[None]


# ---------------------------------------------------------------- word sphere
class Words:
    R = 12.0
    EM_CM = 1.55
    SIZE = 96
    ROWS = 15

    def __init__(self, fonts, center, seed=3):
        rng = np.random.default_rng(seed)
        self.center = np.asarray(center, F32)
        cmpp = self.EM_CM / self.SIZE
        lats = (np.arange(self.ROWS) - (self.ROWS - 1) / 2) * (self.EM_CM * 1.12 / self.R)
        lon, lat, alpha, row, frac, lang = [], [], [], [], [], []
        self.phrase_rev = []                       # (row, position in row, language)
        k = 0
        n = len(PHRASES)
        for ri, lat0 in enumerate(lats):
            circ = 2 * np.pi * self.R * math.cos(lat0) / cmpp
            x = rng.uniform(0, 120)
            gap = 0.7 * self.SIZE
            while True:
                m = fonts.mask(k % n, self.SIZE)
                h, w = m.shape
                if x + w > circ - gap:
                    break
                ys, xs = np.nonzero(m > 0.3)
                lon.append((x + xs) * cmpp / (self.R * math.cos(lat0)))
                lat.append(lat0 - (ys - h / 2) * cmpp / self.R)
                alpha.append(m[ys, xs])
                row.append(np.full(len(xs), ri))
                frac.append((x + xs) / circ)
                lang.append(np.full(len(xs), k % n))
                self.phrase_rev.append((ri, x / circ, k % n))
                x += w + gap
                k += 1
        self.lon = np.concatenate(lon).astype(F32)
        self.lat = np.concatenate(lat).astype(F32)
        self.alpha = np.concatenate(alpha).astype(F32)
        self.row = np.concatenate(row)
        self.frac = np.concatenate(frac).astype(F32)
        self.area = (2.2 * cmpp * cmpp * self.alpha).astype(F32)
        N = len(self.lon)
        self.omega = np.where(np.arange(self.ROWS) % 2 == 0, 0.20, -0.16)[self.row].astype(F32)
        self.jit = rng.normal(0, 1, N).astype(F32)
        self.t_dis = (T_WORDS[1] + 0.3 * rng.random(N)).astype(F32)
        self.keep = rng.random(N) < 0.03
        self.vel = rng.uniform(3, 10, N).astype(F32)
        self.vup = rng.uniform(1, 4, N).astype(F32)
        self.vrand = rng.normal(0, 2.0, (N, 3)).astype(F32)
        self.disk = unit_disk(rng, N)
        self.n_lang = len({lang for _, _, lang in self.phrase_rev})   # languages actually placed

    def reveal_time(self, row, frac):
        return T_WORDS[0] + 0.06 * row + 0.9 * frac

    def langs(self, t):
        seen = {lang for r, f, lang in self.phrase_rev if self.reveal_time(r, f) + 0.15 <= t}
        return len(seen)

    def points(self, t, eye):
        if t < T_WORDS[0] - 0.05 or t > T_WORDS[1] + 6.5:
            return None
        rev = sm((t - self.reveal_time(self.row, self.frac)) / 0.25)
        # after ~10.9s the sphere swirls and collapses into the flower (c: 0 sphere -> 1 center)
        c = sm((t - self.t_dis) / 0.65)
        lon0 = self.lon + self.omega * (np.minimum(t, self.t_dis) - T_WORDS[0]) + (1 - rev) * 0.12 * self.jit
        lon = lon0 + 2.6 * c ** 1.5 * np.sign(self.omega)
        lat = self.lat * (1 - 0.35 * c)
        n = np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], 1)
        X = self.center + (self.R * (1 - c) ** 1.3 + 0.3)[:, None] * n
        face = np.where(((eye - X) * n).sum(1) > 0, 1.0, 0.14)
        # gets denser as it shrinks, so brightness is scaled down or the center blows out
        k = rev * lerp(face, 1.0, c) * (1 - c) ** 1.2 * (1 - sm((c - 0.75) / 0.2))
        col = lerp(C_TEXT, C_GOLD, c[:, None])
        # a few letters break off and drift as golden pollen
        kp = self.keep
        tau = np.maximum(t - self.t_dis[kp], 0)[:, None]
        n0 = np.stack([np.cos(self.lat[kp]) * np.sin(lon0[kp]), np.sin(self.lat[kp]),
                       np.cos(self.lat[kp]) * np.cos(lon0[kp])], 1)
        vel = (n0 * self.vel[kp, None] + self.vup[kp, None] * UP + self.vrand[kp]) * 0.35
        X[kp] = self.center + self.R * n0 + vel * (1 - np.exp(-1.5 * tau)) / 1.5 + 0.8 * UP * tau
        k[kp] = rev[kp] * np.exp(-0.5 * tau[:, 0]) * np.where(tau[:, 0] > 0, 1.0, face[kp])
        col[kp] = lerp(C_TEXT, C_GOLD, np.clip(1 - np.exp(-2.5 * tau), 0, 1))
        m = k > 0.01
        return X[m].astype(F32), (col * k[:, None])[m].astype(F32), self.area[m], self.disk[m]


# ---------------------------------------------------------------- ground light ring
class GroundRing:
    """Light ring spreading on the ground from the main stem at RING_V after the collapse.
    Field flowers bloom when it reaches them. The camera sits ~35 cm above the ground,
    so it reads as a widening ellipse."""

    def __init__(self, center, seed=17):
        rng = np.random.default_rng(seed)
        n = 26000
        self.a = rng.uniform(0, 2 * np.pi, n).astype(F32)
        self.jr = rng.normal(0, 1, n).astype(F32)
        self.jy = rng.normal(0, 1, n).astype(F32)
        self.lag = (rng.random(n) ** 2 * 0.5).astype(F32)          # trail
        self.gold = rng.random(n) < 0.6
        self.c = np.asarray(center, F32)
        self.disk = unit_disk(rng, n)

    def points(self, t):
        tr = t - T_RING - self.lag
        m = (tr > 0) & (tr * RING_V < 620)
        if not m.any():
            return None
        r = (tr * RING_V)[m]
        a = self.a[m]
        rr = r + 1.0 * self.jr[m] * (1 + r / 150)
        y = 3.0 + 0.7 * self.jy[m]
        X = np.stack([self.c[0] + np.cos(a) * rr, y, self.c[2] + np.sin(a) * rr], 1)
        g = 3.5 * (1 - self.lag[m] / 0.5) ** 1.5 * np.exp(-r / 420) * (1 + 1.5 * np.exp(-r / 30))
        g = g / (0.08 + 0.92 * sm((y - 1.0) / 24.0))                 # not affected by ground fog
        col = np.where(self.gold[m, None], C_GOLD, C_PINK) * g[:, None]
        area = np.full(len(r), 0.08, F32) * (1 + r / 120)
        return X.astype(F32), col.astype(F32), area.astype(F32), self.disk[m]


# ---------------------------------------------------------------- pollen
class Pollen:
    def __init__(self, center, fwd, seed=5):
        rng = np.random.default_rng(seed)
        n_far, n_near = 1300, 260
        r = np.sqrt(rng.random(n_far)) * 230
        a = rng.random(n_far) * 2 * np.pi
        far = np.stack([np.cos(a) * r, rng.uniform(4, 90, n_far), np.sin(a) * r], 1) + fwd * 120
        near = rng.normal(0, 7, (n_near, 3)) + np.array([0, 42, 0])
        self.p0 = (np.concatenate([far, near]) + center * np.array([1, 0, 1])).astype(F32)
        self.near = np.r_[np.zeros(n_far, bool), np.ones(n_near, bool)]
        n = len(self.p0)
        self.ph = rng.uniform(0, 2 * np.pi, (n, 3)).astype(F32)
        self.rise = rng.uniform(0.4, 1.4, n).astype(F32)
        self.gold = rng.random(n) < 0.78
        self.size = rng.uniform(0.02, 0.07, n).astype(F32)
        self.K = 6
        self.disk = unit_disk(rng, n * self.K)

    def points(self, t):
        on = np.where(self.near, sm((t - T_BLOOM - 1.6) / 1.2), sm((t - T_FIELD) / 1.5))
        if on.max() <= 0:
            return None
        ph = self.ph
        X = self.p0 + np.stack([1.2 * np.sin(0.6 * t + ph[:, 0]),
                                self.rise * (t - T_BLOOM) + 0.6 * np.sin(0.9 * t + ph[:, 1]),
                                1.2 * np.cos(0.5 * t + ph[:, 2])], 1)
        tw = (0.5 + 0.5 * np.sin(3.1 * t + ph[:, 0] * 3)) ** 2
        col = np.where(self.gold[:, None], C_GOLD, C_PINK) * (on * (0.35 + 0.65 * tw))[:, None]
        K = self.K
        X = np.repeat(X, K, 0).astype(F32)
        col = (np.repeat(col, K, 0) / K).astype(F32)
        area = np.repeat(self.size, K) * 2.5
        return X, col, area.astype(F32), self.disk


# ---------------------------------------------------------------- intro words (3D)
class WordSwarm:
    """Words flowing in around the flower at the start, as 3D point clouds. Each word is a
    camera-facing card so it stays readable. They spiral into the bud (pink) or the stem
    (mint), some just drift past, and give parallax while the camera orbits.
    Trail = delayed copies along the same path."""

    SIZE = 40
    LAGS = ((0.0, 1.0), (0.007, 0.6), (0.014, 0.45), (0.022, 0.33), (0.031, 0.23), (0.041, 0.15), (0.052, 0.09))

    def __init__(self, fonts, seed=9):
        rng = np.random.default_rng(seed)
        n = 430
        r = rng.random(n)
        self.kind = np.where(r < 0.58, 0, np.where(r < 0.78, 1, 2))      # 0 bud, 1 stem, 2 passing
        px, py, al, wid = [], [], [], []
        em = rng.uniform(0.20, 0.42, n)
        for i in range(n):
            m = fonts.mask(int(rng.integers(len(PHRASES))), self.SIZE)
            h, w = m.shape
            ys, xs = np.nonzero(m > 0.3)
            c = em[i] / self.SIZE
            px.append(((xs - w / 2) * c).astype(F32))
            py.append((-(ys - h / 2) * c).astype(F32))
            al.append((m[ys, xs] * c * c).astype(F32))
            wid.append(np.full(len(xs), i))
        self.px, self.py = np.concatenate(px), np.concatenate(py)
        self.area = np.concatenate(al) * 3.0
        self.wid = np.concatenate(wid)
        self.t0 = rng.uniform(-1.3, 2.9, n).astype(F32)
        self.d = np.where(self.kind == 2, rng.uniform(1.6, 2.6, n), rng.uniform(0.8, 1.5, n)).astype(F32)
        self.r0 = rng.uniform(9, 20, n).astype(F32)
        self.a0 = rng.uniform(0, 2 * np.pi, n).astype(F32)
        self.h0 = rng.normal(0, 5, n).astype(F32)
        self.spin = (rng.choice([-1, 1], n) * rng.uniform(0.9, 2.2, n)).astype(F32)
        tdir = nrm(rng.normal(0, 1, (n, 3)))
        self.tgt = (tdir * np.array([0.8, 1.4, 0.8])).astype(F32)       # landing point on the bud
        self.sv = rng.uniform(0.12, 0.85, n).astype(F32)                 # landing height on the stem (fraction)
        self.col = np.where((self.kind == 1)[:, None] | ((self.kind == 2) & (rng.random(n) < 0.3))[:, None],
                            C_WORD_MINT, C_WORD_PINK).astype(F32)
        self.gain = np.where(self.kind == 2, 0.55, 1.0).astype(F32)
        self.disk = unit_disk(rng, len(self.px))
        self.sub = rng.random(len(self.px)) < 0.45          # trail copies use a subset of points

    def points(self, t, cam, head, bsc, stem_top):
        level = 1 - sm((t - T_BLOOM - 0.2) / 0.6)
        if level <= 0:
            return None
        R, U = cam["right"], cam["up"]
        xs, cs, ar, dk = [], [], [], []
        for lag, g in self.LAGS:
            u = (t - lag - self.t0) / self.d
            act = (u >= 0) & (u < 1)
            if not act.any():
                continue
            ui = np.clip(u, 0, 1)
            e = np.where(self.kind == 2, ui, 1 - (1 - ui) ** 2.2)
            ang = self.a0 + self.spin * e
            rad = np.where(self.kind == 2, self.r0, self.r0 * (1 - e))
            T = np.where((self.kind == 1)[:, None],
                         np.stack([np.zeros_like(e), self.sv * stem_top, np.zeros_like(e)], 1),
                         head[None] + self.tgt * bsc)
            hh = np.where(self.kind == 2, self.h0, self.h0 * (1 - e))
            P = T + np.stack([np.cos(ang) * rad, hh, np.sin(ang) * rad], 1)
            a = sm(ui / 0.1) * (1 - sm((ui - 0.82) / 0.18)) * act * self.gain * g * level
            near = sm((np.linalg.norm(P - cam["eye"], axis=1) - 5.0) / 5.0)   # fade out when passing under the camera
            pa = (a * near)[self.wid]
            m = pa > 0.004
            if lag > 0:
                m &= self.sub
                pa = pa / 0.45
            if not m.any():
                continue
            w = self.wid[m]
            xs.append(P[w] + self.px[m, None] * R + self.py[m, None] * U)
            cs.append(self.col[w] * pa[m, None])
            ar.append(self.area[m])
            dk.append(self.disk[m])
        if not xs:
            return None
        return (np.concatenate(xs).astype(F32), np.concatenate(cs).astype(F32),
                np.concatenate(ar).astype(F32), np.concatenate(dk))


# ---------------------------------------------------------------- film
class Film:
    def __init__(self, height=1920, seed=11):
        self.H = height
        self.W = int(round(height * 9 / 16 / 2)) * 2
        self.s = height / 1920
        self.f = (self.H / 2) / math.tan(math.radians(FOV / 2))
        self.fonts = Fonts()
        self.main = Flower(seed, (0, 0, 0), 42.0, "main", yaw=0.3)
        self.main.enable_core()
        sp = np.random.default_rng(seed + 3)
        self.spark_dir = nrm(sp.normal(0, 1, (1200, 3)) + np.array([0, 1.4, 0])).astype(F32)
        self.spark_ph = sp.random(1200).astype(F32)
        self.spark_v = sp.uniform(2.5, 8, 1200).astype(F32)
        self.spark_disk = unit_disk(sp, 1200)
        self.head_c = self.main.top + np.array([0, 0.8, 0], F32)
        self._make_field(seed + 1)
        cam = self.camera(13.7)
        fwd_h = np.array([cam["fwd"][0], 0, cam["fwd"][2]], F32)
        fwd_h /= np.linalg.norm(fwd_h)
        self.words = Words(self.fonts, self.head_c + np.array([0, 0.5, 0], F32))
        self.pollen = Pollen(self.main.base, fwd_h)
        self.swarm = WordSwarm(self.fonts)
        tr = np.random.default_rng(seed + 5)
        self.thr_head = tr.random(self.main.n_head).astype(F32)       # visibility threshold, fills as words arrive
        self.thr_core = tr.random(len(self.main.core_disk)).astype(F32)
        self.thr_stem = tr.random(len(self.main.stem_X)).astype(F32)
        self.ui = Overlay(self.fonts, self.W, self.H, self.s)
        self.ring = GroundRing(self.main.base)
        self.n_points = 0
        y, x = np.mgrid[0:self.H, 0:self.W].astype(F32)
        rr = np.hypot((x - self.W / 2) / (self.W * 0.62), (y - self.H * 0.45) / (self.H * 0.62))
        self.vignette = np.clip(1 - 0.42 * rr ** 2.4, 0.35, 1)[..., None].astype(F32)
        self.grain = np.random.default_rng(seed + 7).normal(0, 0.011, (256, 256)).astype(F32)

    # --- rise: stem grows, bud is carried up (fast, then eases)
    def rise(self, t):
        k = (1 - min(max(t / T_RISE, 0.0), 1.0)) ** 2
        return -RISE * k, 0.72 + 0.28 * (1 - k)

    def head_pos(self, t):
        return self.head_c + np.array([0, self.rise(t)[0], 0], F32)

    def reveal(self, t):
        """Fill amount as words arrive: bud, stem."""
        return 0.22 + 0.78 * sm(t / 2.7), 0.15 + 0.85 * sm(t / 2.9)

    # --- camera: hermite between keys (C1), no stops
    def cam_params(self, t):
        ts, P = CAM_KEYS[:, 0], CAM_KEYS[:, 1:]
        n = len(ts)
        i = int(np.clip(np.searchsorted(ts, t) - 1, 0, n - 2))
        t0, t1 = ts[i], ts[i + 1]
        u = float(np.clip((t - t0) / (t1 - t0), 0, 1))

        def tan(j):
            if j == 0:
                return (P[1] - P[0]) / (ts[1] - ts[0])
            if j == n - 1:
                return (P[-1] - P[-2]) / (ts[-1] - ts[-2])
            return (P[j + 1] - P[j - 1]) / (ts[j + 1] - ts[j - 1])

        m0, m1 = tan(i) * (t1 - t0), tan(i + 1) * (t1 - t0)
        h00, h10 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u
        h01, h11 = -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
        return h00 * P[i] + h10 * m0 + h01 * P[i + 1] + h11 * m1

    def camera(self, t):
        az, el, dist, ty, oy = self.cam_params(t)
        ty = ty + 0.9 * self.rise(t)[0]            # trails the bud so it rises into frame
        target = np.array([self.main.bend[0] * (ty / 42) ** 2, ty, self.main.bend[2] * (ty / 42) ** 2], F32)
        off = np.array([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)], F32)
        eye = target + dist * off
        fwd = -off
        right = np.cross(fwd, UP)
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        focus = float(np.linalg.norm(self.head_pos(t) - eye))
        return dict(eye=eye.astype(F32), fwd=fwd.astype(F32), right=right.astype(F32), up=up.astype(F32),
                    focus=focus, oy=oy * self.s)

    def _make_field(self, seed):
        rng = np.random.default_rng(seed)
        cam = self.camera(13.7)
        fwd = np.array([cam["fwd"][0], 0, cam["fwd"][2]], F32)
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, UP)
        right /= np.linalg.norm(right)
        d_main = float(np.linalg.norm((self.main.base - cam["eye"]) * np.array([1, 0, 1])))
        tan_h = math.tan(math.radians(FOV / 2)) * 9 / 16
        self.field, pos = [], []
        while len(self.field) < 62:
            depth = -70 + 480 * rng.random() ** 1.5
            dc = d_main + depth
            if dc < 50:
                continue
            half = dc * tan_h * 1.7
            lat = rng.uniform(-half, half)
            if math.hypot(depth, lat) < 15:
                continue
            if depth < -5 and abs(lat) < 0.5 * dc * tan_h:   # keep clear of the main flower
                continue
            p = self.main.base + fwd * depth + right * lat
            if any(np.linalg.norm(p - q) < 10 for q in pos):
                continue
            pos.append(p)
            g = rng.uniform(0.62, 0.85)
            fl = Flower(int(rng.integers(1 << 30)), p, rng.uniform(26, 48),
                        "near" if dc < 135 else "far", yaw=rng.uniform(0, 2 * np.pi),
                        n_florets=int(rng.integers(5, 8)), scale=rng.uniform(0.9, 1.1),
                        tint=(g, 0.62 * g, 0.62 * g), stem_gain=0.45, petal_gain=0.6, stamen_gain=2.2)
            fl.t0 = T_RING + math.hypot(depth, lat) / RING_V + rng.uniform(0, 0.2)
            fl.gph = rng.uniform(0, 2 * np.pi)
            self.field.append(fl)

    # --- all points in the scene
    def gather(self, t, eye):
        out = []
        main = self.main
        wind = np.array([0.35 * math.sin(0.7 * t) + 0.15 * math.sin(1.9 * t + 1), 0,
                         0.25 * math.sin(0.55 * t + 2)], F32)
        # main flower head
        bf = spring(t - T_BLOOM - main.delay)
        X, rgb, area, Nn = main.head(bf.astype(F32))
        beat = heartbeat(t)
        dy, bsc = self.rise(t)
        rb, rs = self.reveal(t)
        lift = np.array([0, dy, 0], F32)

        def place(P):                                   # bud: scale around the top + rise
            return main.top + (P - main.top) * bsc + lift if dy < 0 else P

        lvl = (1 + 0.5 * beat) * (1 + 0.6 * math.exp(-((t - T_RING) / 0.2) ** 2))
        X = main.sway(place(X), wind)
        k = lvl * fresnel(X, Nn, eye)
        if rb < 1.2:
            k = k * sm((rb - self.thr_head) / 0.06)
        vol = 1 - sm((t - T_BLOOM - 0.4) / 1.2)
        if vol > 0:                                     # shading: side facing the camera bright, back side dim
            c = self.head_pos(t)
            vd = eye - c
            vd /= np.linalg.norm(vd)
            R0 = 1.3 * bsc + 5.0 * float(sm(np.clip(bf, 0, 1)).mean())
            d = ((X - c) @ vd) / R0
            k = k * (1 - vol * (1 - (0.22 + 0.78 * sm(d * 0.9 + 0.5))))
        out.append((X, rgb * k[:, None], area, main.disk_head, 1.0))
        # light leaking from inside the bud: pulses, fades as it opens
        ci = (0.6 + 3.0 * beat) * (1 - sm(float(bf.mean()) / 0.3))
        if ci > 0.01:
            Xc = main.sway(place(main.core_X), wind)
            out.append((Xc, (C_CORE * ci * sm((rb - self.thr_core) / 0.06)[:, None]).astype(F32),
                        np.full(len(Xc), 0.004, F32), main.core_disk, 0.0, 22.0))   # soft glow
        # sparks escaping through the gaps
        sv = 1 - sm((t - T_BLOOM - 0.4) / 0.8)
        if sv > 0:
            age = (t * 0.75 + self.spark_ph) % 1.0
            c0 = main.top + np.array([0, 1.4, 0], F32) + wind + lift
            Xs = c0 + self.spark_dir * (1.2 + age * self.spark_v)[:, None] + (2.5 * age ** 2)[:, None] * UP
            gs = 2.4 * sv * (1 - age) ** 1.5 * (0.6 + 0.8 * beat)
            out.append((Xs.astype(F32), (C_GOLD * gs[:, None]).astype(F32),
                        np.full(len(Xs), 0.03, F32), self.spark_disk, 0.0, 2.5))
        # main stem: grows (y scaled), fills as mint words arrive
        Xst = main.stem_X
        if dy < 0:
            Xst = Xst * np.array([1, (main.h + dy) / main.h, 1], F32)
        vis = sm((rs - self.thr_stem) / 0.06) if rs < 1.2 else np.ones(len(Xst), F32)
        m = vis > 0.005
        out.append((main.sway(Xst[m], wind), main.stem_rgb[m] * vis[m, None],
                    main.stem_area[m], main.disk_stem[m], 1.0))
        # field
        for fl in self.field:
            if t < fl.t0 - 1.0:
                continue
            gust = 0.5 + 0.5 * math.sin(0.9 * t - 0.012 * fl.base[0] + fl.gph)
            wv = np.array([0.5 + 0.6 * gust, 0, 0.3 * math.sin(0.6 * t + fl.gph)], F32) * (fl.h / 40)
            ps = sm((t - fl.t0 + 1.0) / 0.8) * 1.04
            vis = (fl.stem_yf < ps) * (1 + 2.0 * np.exp(-((ps - fl.stem_yf) / 0.05) ** 2))
            m = vis > 0
            if m.any():
                out.append((fl.sway(fl.stem_X[m], wv), fl.stem_rgb[m] * vis[m, None],
                            fl.stem_area[m], fl.disk_stem[m], 0.0))
            hv = sm((t - fl.t0 + 0.2) / 0.35)
            if hv > 0:
                X, rgb, area, Nn = fl.head(spring(t - fl.t0 - 0.3 - 0.6 * fl.delay).astype(F32))
                X = fl.sway(X, wv)
                flash = 1 + 1.3 * math.exp(-((t - fl.t0 - 0.1) / 0.22) ** 2)   # lights up when the stream arrives
                out.append((X, rgb * (hv * flash * fresnel(X, Nn, eye))[:, None], area, fl.disk_head, 0.0))
        return out

    def render(self, t, frame):
        cam = self.camera(t)
        W, H, f = self.W, self.H, self.f
        items = self.gather(t, cam["eye"])
        w = self.words.points(t, cam["eye"])
        if w is not None:
            items.append(w + (0.0,))
        rg = self.ring.points(t)
        if rg is not None:
            items.append(rg + (0.0,))
        dy, bsc = self.rise(t)
        ws = self.swarm.points(t, cam, self.head_pos(t), bsc, self.main.h + dy)
        if ws is not None:
            items.append(ws + (0.0,))
        pl = self.pollen.points(t)
        if pl is not None:
            items.append(pl + (0.0,))
        X = np.concatenate([i[0] for i in items])
        rgb = np.concatenate([i[1] for i in items])
        area = np.concatenate([i[2] for i in items])
        disk = np.concatenate([i[3] for i in items])
        glf = np.concatenate([np.full(len(i[0]), i[4], F32) for i in items])
        blur = np.concatenate([np.full(len(i[0]), i[5] if len(i) > 5 else 0.0, F32) for i in items])

        rel = X - cam["eye"]
        zc = rel @ cam["fwd"]
        ok = zc > 1.0
        rel, zc, rgb, area, disk, glf, blur = rel[ok], zc[ok], rgb[ok], area[ok], disk[ok], glf[ok], blur[ok]
        Yw = X[ok, 1]
        inv = f / zc
        sx = W / 2 + (rel @ cam["right"]) * inv
        sy = H / 2 + cam["oy"] - (rel @ cam["up"]) * inv
        coc = np.minimum(6 * self.s * np.abs(1 - cam["focus"] / zc), 14 * self.s) + blur * self.s
        sx += disk[:, 0] * coc
        sy += disk[:, 1] * coc
        # bud starts scattered in horizontal strips and gathers
        spread = 0.0
        if spread > 0.001:
            rng = np.random.default_rng(frame // 2)
            band = rng.normal(0, 1, 64).astype(F32)
            bi = np.clip((sy / H * 64).astype(np.int32), 0, 63)
            sx += glf * spread * (band[bi] * 160 + rng.normal(0, 1, len(sx)).astype(F32) * 35) * self.s
        e = np.minimum(area * inv * inv, E_CAP) * np.exp(-np.maximum(zc - 160, 0) / 400)
        e *= 0.08 + 0.92 * sm((Yw - 1.0) / 24.0)          # ground fog: stems fade into the dark
        self.n_points = len(sx)
        acc = self.splat(sx, sy, rgb * e[:, None])

        img = 1 - np.exp(-acc * EXPOSURE)
        bl = self.bloom(img)
        img = np.transpose(img, (1, 2, 0)) + bl * 0.6
        img = self.atmosphere(img, t, cam, frame)
        qa = sm((t - T_QUOTE + 0.2) / 0.8)
        if qa > 0:
            y = np.arange(H, dtype=F32)
            yc, hh = 1395 * self.s, 150 * self.s
            img = img * (1 - 0.88 * qa * np.exp(-((y - yc) / hh) ** 4))[:, None, None]
        out = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        out = np.ascontiguousarray(out)
        self.ui.draw(out, t)
        fade = 1 - sm((t - (T_END - 0.35)) / 0.35)   # first frame isn't black
        if fade < 1:
            out = (out * fade).astype(np.uint8)
        return out

    def splat(self, sx, sy, rgb):
        W, H = self.W, self.H
        m = (sx >= 0) & (sx < W - 1) & (sy >= 0) & (sy < H - 1)
        sx, sy, rgb = sx[m], sy[m], rgb[m]
        x0 = sx.astype(np.int32)
        y0 = sy.astype(np.int32)
        fx = (sx - x0).astype(F32)
        fy = (sy - y0).astype(F32)
        i = y0 * W + x0
        idx = np.concatenate((i, i + 1, i + W, i + W + 1))
        wt = np.concatenate(((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy))
        acc = np.empty((3, H * W), F32)
        for c in range(3):
            acc[c] = np.bincount(idx, wt * np.tile(rgb[:, c], 4), minlength=H * W)
        return acc.reshape(3, H, W)

    def bloom(self, img):
        """Bright parts blurred at 1/4 res and upscaled bilinearly, (H, W, 3)."""
        _, H, W = img.shape
        h4, w4 = H // 4, W // 4
        small = np.maximum(img[:, :h4 * 4, :w4 * 4] - 0.28, 0).reshape(3, h4, 4, w4, 4).mean((2, 4))
        for r in (3, 7):
            small = box_blur(box_blur(small, r, 1), r, 2)
        u8 = (np.clip(small * 3, 0, 1) * 255).astype(np.uint8).transpose(2, 1, 0)
        big = pg.transform.smoothscale(pg.surfarray.make_surface(np.ascontiguousarray(u8)), (W, H))
        return pg.surfarray.array3d(big).transpose(1, 0, 2).astype(F32) / (255 * 3)

    def atmosphere(self, img, t, cam, frame):
        H, W, f, s = self.H, self.W, self.f, self.s
        y = np.arange(H, dtype=F32)
        x = np.arange(W, dtype=F32)
        # horizon haze (field)
        lv = sm((t - T_FIELD) / 2.0)
        if lv > 0:
            fh = np.array([cam["fwd"][0], 0, cam["fwd"][2]], F32)
            fh /= np.linalg.norm(fh)
            yh = H / 2 + cam["oy"] - f * float(fh @ cam["up"]) / float(fh @ cam["fwd"])
            img = img + (C_HAZE * 0.10 * lv) * np.exp(-((y - yh) / (330 * s)) ** 2)[:, None, None]
        # red glow behind the flower
        lv = max(sm((t - T_BLOOM) / 1.8), 0.35 + 0.5 * heartbeat(t) if t < T_BLOOM + 0.5 else 0.0) \
            * (1 + 1.5 * math.exp(-((t - T_RING) / 0.25) ** 2))
        rel = self.head_pos(t) - cam["eye"]
        z = float(rel @ cam["fwd"])
        if lv > 0 and z > 1:
            hx = W / 2 + f * float(rel @ cam["right"]) / z
            hy = H / 2 + cam["oy"] - f * float(rel @ cam["up"]) / z
            R0 = float(np.clip(f * 11 / z, 160 * s, 620 * s))
            g = np.exp(-((y - hy) / R0) ** 2)[:, None] * np.exp(-((x - hx) / R0) ** 2)[None, :]
            img = img + (C_GLOW * 0.11 * lv) * g[..., None]
            # short light wave from the flower's heart at the collapse
            r3 = RING_V * (t - T_RING)
            if 0 < r3 < 700:
                rp = f * r3 / z
                d = np.sqrt(((y - hy) ** 2)[:, None] + ((x - hx) ** 2)[None, :])
                wpx = 5 * s + 0.07 * rp
                amp = 0.55 * math.exp(-r3 / 260) * sm(r3 / 8)
                ring = amp * (np.exp(-((d - rp) / wpx) ** 2) + 0.35 * np.exp(-((d - rp * 0.93) / (wpx * 3)) ** 2))
                img = img + ring[..., None] * (0.6 * C_GOLD + 0.4 * C_PINK)
        img = img * self.vignette
        rng = np.random.default_rng(frame)
        oy_, ox_ = rng.integers(0, 256, 2)
        gr = np.roll(np.roll(self.grain, oy_, 0), ox_, 1)
        gr = np.tile(gr, (H // 256 + 1, W // 256 + 1))[:H, :W]
        return img + gr[..., None] * (0.4 + 0.6 * np.clip(img.mean(-1, keepdims=True) * 4, 0, 1))


def fresnel(X, N, eye):
    """Edges glow at grazing angles; 1 where there is no normal."""
    v = eye - X
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-6
    c = np.abs((v * N).sum(1))
    has = (N * N).sum(1) > 0.5
    return np.where(has, 0.62 + 1.0 * (1 - c) ** 2, 1.0).astype(F32)


def box_blur(a, r, axis):
    c = np.cumsum(a, axis=axis, dtype=F32)
    n = a.shape[axis]
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r + 1, r)
    c = np.pad(c, pad, mode="edge")
    idx_hi = np.arange(n) + 2 * r + 1
    idx_lo = np.arange(n)
    hi = np.take(c, idx_hi, axis=axis)
    lo = np.take(c, idx_lo, axis=axis)
    # pad mode is 'edge', so zero the bottom
    return (hi - lo) / (2 * r + 1)


def heartbeat(t):
    """Double-beat heartbeat of the bud, speeds up until it opens (1 -> ~3 beats/s)."""
    if t >= T_BLOOM + 0.3:
        return 0.0
    x = (1.0 * t + 0.30 * t * t) % 1.0
    b = math.exp(-(x / 0.07) ** 2) + math.exp(-((x - 1) / 0.07) ** 2) + 0.55 * math.exp(-((x - 0.2) / 0.07) ** 2)
    return b * (1 - sm((t - T_BLOOM) / 0.3))


# ---------------------------------------------------------------- overlay
class Overlay:
    def __init__(self, fonts, W, H, s):
        self.W, self.H, self.s = W, H, s
        self.quote = fonts.font("GARAIT.TTF", max(12, int(62 * s)))

    def draw(self, arr, t):
        """Only the closing quote is drawn on screen."""
        s = self.s
        surf = pg.image.frombuffer(arr, (self.W, self.H), "RGB")
        # quote
        for j, line in enumerate(QUOTE):
            a = sm((t - T_QUOTE - 0.45 * j) / 0.7) * (1 - sm((t - (T_END - 0.5)) / 0.4))
            if a <= 0.01:
                continue
            img = self.quote.render(line, True, (238, 228, 232))
            img.set_alpha(int(255 * a))
            yy = int((1360 + 66 * j) * s + (1 - a) * 10 * s)
            surf.blit(img, ((self.W - img.get_width()) // 2, yy))


# ---------------------------------------------------------------- run
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--height", type=int, default=None, help="render height in px (9:16); default 1920 for video/snap, 960 live")
    ap.add_argument("--snap", help="save PNGs at these seconds and exit, e.g. 2,6,9,13,16")
    ap.add_argument("--out", default="snaps", help="output folder for --snap")
    ap.add_argument("--video", help="save as mp4 (needs ffmpeg)")
    ap.add_argument("--fps", type=int, default=FPS)
    args = ap.parse_args()

    offscreen = bool(args.snap or args.video)
    if offscreen:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pg.init()
    pg.display.set_mode((1, 1))
    t0 = time.perf_counter()
    film = Film(args.height or (1920 if offscreen else 960))
    print(f"ready in {time.perf_counter() - t0:.2f}s · {film.W}x{film.H} · {len(film.field)} field flowers · "
          f"{len(film.words.lon):,} text points")
    fps = args.fps

    if args.snap:
        os.makedirs(args.out, exist_ok=True)
        for ts in sorted(float(v) for v in args.snap.split(",")):
            t1 = time.perf_counter()
            arr = film.render(ts, int(round(ts * fps)))
            p = os.path.join(args.out, f"higanbana_{ts:05.2f}.png")
            pg.image.save(pg.image.frombuffer(arr, (film.W, film.H), "RGB"), p)
            print(f"saved {p} · {film.n_points:,} points · {1000 * (time.perf_counter() - t1):.0f} ms")
        return

    if args.video:
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{film.W}x{film.H}", "-r", str(fps), "-i", "-",
               "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", args.video]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        n = int(T_END * fps)
        t1 = time.perf_counter()
        for i in range(n):
            proc.stdin.write(film.render(i / fps, i).tobytes())
            if i % fps == 0:
                print(f"\r{i / fps:5.1f}/{T_END}s · {time.perf_counter() - t1:5.0f}s elapsed", end="", flush=True)
        proc.stdin.close()
        proc.wait()
        print(f"\nwrote {args.video} ({time.perf_counter() - t1:.1f}s)")
        return

    desk_h = pg.display.get_desktop_sizes()[0][1]   # Info() reports the 1x1 window after set_mode
    scale = min(1.0, (desk_h - 120) / film.H)
    win = pg.display.set_mode((int(film.W * scale), int(film.H * scale)))
    pg.display.set_caption("Higanbana")
    start = time.perf_counter()
    while True:
        for e in pg.event.get():
            if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE):
                return
            if e.type == pg.KEYDOWN and e.key == pg.K_SPACE:
                start = time.perf_counter()
        t = time.perf_counter() - start
        if t > T_END:
            start = time.perf_counter()
            continue
        arr = film.render(t, int(t * fps))
        img = pg.image.frombuffer(arr, (film.W, film.H), "RGB")
        win.blit(pg.transform.smoothscale(img, win.get_size()) if scale != 1 else img, (0, 0))
        pg.display.flip()


if __name__ == "__main__":
    main()
