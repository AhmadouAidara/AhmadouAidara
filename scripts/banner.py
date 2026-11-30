"""Animated profile banner: blue particles from one shore are carried across the sea by an optimal transport
plan (squared Euclidean cost, McCann displacement interpolation) and settle into a golden eight-pointed star,
then travel back.

Usage: python scripts/banner.py assets
"""
import math, sys
import numpy as np
from scipy.optimize import linear_sum_assignment

rng = np.random.default_rng(11)
W, H, T, NF, N = 880, 240, 14.0, 70, 520

# ---------- target: eight-pointed star (two squares at 45 degrees), inner octagon and rosette ----------
def polyline_samples(V, n, closed=True):
    V = np.asarray(V, float)
    if closed: V = np.vstack([V, V[:1]])
    seg = np.linalg.norm(np.diff(V, axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(seg)])
    s = np.sort(rng.uniform(0, cum[-1], n)); out = []
    for v in s:
        k = min(np.searchsorted(cum, v, side="right") - 1, len(seg) - 1); u = (v - cum[k]) / seg[k]
        out.append(V[k] * (1 - u) + V[k + 1] * u)
    return np.array(out)
cx, cy, R = 740.0, 104.0, 68.0
def star(r_out, r_in, k=8, phase=math.pi / 8):
    pts = []
    for i in range(2 * k):
        r = r_out if i % 2 == 0 else r_in; a = phase + i * math.pi / k
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts
oct_ = [(cx + 0.58 * R * math.cos(math.pi / 8 + i * math.pi / 4), cy + 0.58 * R * math.sin(math.pi / 8 + i * math.pi / 4)) for i in range(8)]
inner = star(0.42 * R, 0.25 * R)
circ = [(cx + 0.22 * R * math.cos(a), cy + 0.12 * R * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)]
Y = np.vstack([polyline_samples(star(R, 0.74 * R), 300), polyline_samples(oct_, 150),
               polyline_samples(circ, N - 450)])
Y += rng.normal(scale=0.4, size=Y.shape)

# ---------- source: a breaking wave of blue particles on the other shore ----------
u = rng.uniform(0, 1, N); v = rng.normal(size=N)
X = np.stack([480 + 120 * u + 6 * v, 150 - 38 * np.sin(math.pi * u) ** 2 * (1 - 0.6 * u) + 7 * np.abs(v) + 14 * u * u], 1)
crest = u > 0.72; X[crest, 1] -= 18 * np.sin((u[crest] - 0.72) / 0.28 * math.pi)
X[crest, 0] -= 10 * np.sin((u[crest] - 0.72) / 0.28 * math.pi)

# ---------- OT plan between the two empirical measures ----------
C = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1)
r, c = linear_sum_assignment(C); TY = Y[c[np.argsort(r)]]

def ease(x): x = min(max(x, 0), 1); return x * x * (3 - 2 * x)
def s_of(t):
    p = t / T
    if p < .10: return 0.0
    if p < .42: return ease((p - .10) / .32)
    if p < .78: return 1.0
    if p < .97: return 1 - ease((p - .78) / .19)
    return 0.0
times = [T * k / NF for k in range(NF + 1)]
# small arc so the particles cross like spray above the sea, not in straight lines
lift = np.sin(math.pi * 1.0) * 0
def pos(s, t):
    P = (1 - s) * X + s * TY
    P[:, 1] -= 26 * math.sin(math.pi * s) * (0.6 + 0.4 * np.cos(X[:, 0] / 17))
    sw = 1.5 * (1 - s) * np.sin(2 * math.pi * t / 3.5 + X[:, 0] / 22)   # the wave breathes while it waits
    P[:, 1] += sw
    return P

def lerp_col(a, b, s):
    a = [int(a[i:i + 2], 16) for i in (1, 3, 5)]; b = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * s):02x}" for x, y in zip(a, b))
def fi(v): return str(int(round(v)))
def anim(attr, vals): return f'<animate attributeName="{attr}" dur="{T:.0f}s" repeatCount="indefinite" values="{";".join(vals)}"/>'
grp = (np.argsort(np.argsort(X[:, 0])) * 3) // N   # three shades, by position along the wave

def build(theme):
    if theme == "dark":
        bg, fg, mut, sea, blues, golds, acc = "#0d1117", "#e6edf3", "#8b949e", "#30363d", ["#1f6feb", "#388bfd", "#79c0ff"], ["#bb8009", "#d29922", "#e3b341"], "#58a6ff"
    else:
        bg, fg, mut, sea, blues, golds, acc = "#ffffff", "#1f2328", "#59636e", "#d0d7de", ["#0550ae", "#0969da", "#54aeff"], ["#7d4e00", "#9a6700", "#bf8700"], "#0969da"
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t"><title id="t">Ahmadou Aidara. Generative models and 3D/4D vision. Blue particles cross the sea by optimal transport and become a golden star.</title>']
    o.append(f'<defs><linearGradient id="fl" x1="0" x2="1"><stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset=".47" stop-color="#fff" stop-opacity="0"/><stop offset=".54" stop-color="#fff"/><stop offset=".96" stop-color="#fff"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient><mask id="mk" maskUnits="userSpaceOnUse" x="0" y="0" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="url(#fl)"/></mask><clipPath id="cl"><rect width="{W}" height="{H}" rx="12"/></clipPath></defs>')
    o.append(f'<rect width="{W}" height="{H}" rx="12" fill="{bg}"/><g clip-path="url(#cl)"><g mask="url(#mk)">')
    # the sea between the two shores
    for k, yb in enumerate([196, 208, 220]):
        vals = []
        for t in times:
            ph = 2 * math.pi * t / T * 2 + k
            vals.append("M440 " + fi(yb) + "".join(f"L{x} {fi(yb + 3 * math.sin(x / 26 + ph))}" for x in range(450, 881, 10)))
        o.append(f'<path d="{vals[0]}" fill="none" stroke="{sea}" stroke-width="1.2" opacity="{.9 - .25 * k:.2f}">{anim("d", vals)}</path>')
    frames = [(s_of(t), pos(s_of(t), t)) for t in times]
    lines = rng.choice(N, 40, replace=False)
    lv = ["".join(f"M{fi(X[i,0])} {fi(X[i,1])}L{fi(P[i,0])} {fi(P[i,1])}" for i in lines) for _, P in frames]
    lo = [f"{0.45 * math.sin(math.pi * s):.2f}" for s, _ in frames]
    o.append(f'<path d="{lv[0]}" stroke="{mut}" stroke-width=".6" opacity="0">{anim("d", lv)}{anim("opacity", lo)}</path>')
    for g in range(3):
        idx = np.where(grp == g)[0]
        vals = ["".join(f"M{fi(P[i,0])} {fi(P[i,1])}h0" for i in idx) for _, P in frames]
        cols = [lerp_col(blues[g], golds[g], s) for s, _ in frames]
        o.append(f'<path d="{vals[0]}" stroke="{cols[0]}" stroke-width="2.3" stroke-linecap="round">{anim("d", vals)}{anim("stroke", cols)}</path>')
    o.append('</g></g>')
    font = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"
    o.append(f'<g font-family="{font}"><text x="44" y="104" fill="{fg}" font-size="34" font-weight="600" letter-spacing="-.5">Ahmadou Aidara</text>')
    o.append(f'<text x="46" y="136" fill="{mut}" font-size="15">École des Ponts · MVA, ENS Paris-Saclay</text>')
    o.append(f'<text x="46" y="160" fill="{acc}" font-size="15">Generative models · 3D/4D vision</text></g>')
    o.append('</svg>')
    return "".join(o)

for th in ("dark", "light"):
    open(f"{sys.argv[1]}/banner-{th}.svg", "w").write(build(th))
