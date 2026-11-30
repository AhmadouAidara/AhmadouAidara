"""Animated profile banner: a desert sandstorm is carried by an optimal transport plan (squared Euclidean cost,
McCann displacement interpolation) into a vehicle racing down a desert road, then blown back into dust.

Usage: python scripts/banner.py assets
"""
import math, sys
import numpy as np
from scipy.optimize import linear_sum_assignment

rng = np.random.default_rng(5)
W, H, T, NF, N = 880, 240, 14.0, 70, 520
GROUND = 186

def polyline_samples(V, n, closed=True):
    V = np.asarray(V, float)
    if closed: V = np.vstack([V, V[:1]])
    seg = np.linalg.norm(np.diff(V, axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(seg)])
    s = np.sort(rng.uniform(0, cum[-1], n)); out = []
    for v in s:
        k = min(np.searchsorted(cum, v, side="right") - 1, len(seg) - 1); u = (v - cum[k]) / seg[k]
        out.append(V[k] * (1 - u) + V[k + 1] * u)
    return np.array(out)
def circle(x, y, r, n): return [(x + r * math.cos(a), y + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]

# ---------- target: a generic long-nosed desert racer, side view ----------
body = [(624, 168), (628, 150), (662, 146), (700, 143), (716, 122), (764, 118), (784, 140), (826, 146), (836, 156), (834, 170)]
pipe1 = [(700, 143), (697, 104)]; pipe2 = [(708, 142), (705, 100)]
win = [(724, 140), (731, 127), (760, 125), (772, 140)]
Y = np.vstack([polyline_samples(body, 230), polyline_samples(win, 50),
               polyline_samples(pipe1, 20, False), polyline_samples(pipe2, 20, False),
               polyline_samples(circle(670, 170, 17, 40), 70), polyline_samples(circle(670, 170, 7, 20), 25),
               polyline_samples(circle(796, 170, 17, 40), 70), polyline_samples(circle(796, 170, 7, 20), N - 485)])
Y += rng.normal(scale=0.4, size=Y.shape)

# ---------- source: a sandstorm, a turbulent spiral of dust ----------
th = rng.uniform(0, 5 * math.pi, N); rad = 8 + 6 * th + rng.normal(scale=9, size=N)
X = np.stack([560 + 1.05 * rad * np.cos(th), 118 + 0.62 * rad * np.sin(th)], 1)
X[:, 1] = np.clip(X[:, 1], 40, GROUND - 2)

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
def pos(s, t):
    P = (1 - s) * X + s * TY
    a = 2 * math.pi * t / 3.0                      # the storm keeps swirling while it waits
    sw = (1 - s) * 3
    P[:, 0] += sw * np.cos(a + X[:, 1] / 12); P[:, 1] += sw * np.sin(a + X[:, 0] / 15)
    if s > .98:                                    # engine rumble once the racer is built
        P[:, 1] += 0.8 * math.sin(2 * math.pi * t * 3)
    return P

def lerp_col(a, b, s):
    a = [int(a[i:i + 2], 16) for i in (1, 3, 5)]; b = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * s):02x}" for x, y in zip(a, b))
def fi(v): return str(int(round(v)))
def anim(attr, vals): return f'<animate attributeName="{attr}" dur="{T:.0f}s" repeatCount="indefinite" values="{";".join(vals)}"/>'
grp = (np.argsort(np.argsort(np.hypot(X[:, 0] - 560, X[:, 1] - 118))) * 3) // N

def build(theme):
    if theme == "dark":
        bg, fg, mut, road, sands, metal, acc, sun = "#0d1117", "#e6edf3", "#8b949e", "#30363d", ["#9e4a0a", "#db6d28", "#f0883e"], ["#ffa657", "#f0883e", "#ffa657"], "#f0883e", "#db6d28"
    else:
        bg, fg, mut, road, sands, metal, acc, sun = "#ffffff", "#1f2328", "#59636e", "#d0d7de", ["#953800", "#bc4c00", "#e16f24"], ["#bc4c00", "#953800", "#bc4c00"], "#bc4c00", "#fb8f44"
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t"><title id="t">Ahmadou Aidara. Generative models and 3D/4D vision. A sandstorm becomes a racer on a desert road by optimal transport.</title>']
    o.append(f'<defs><linearGradient id="fl" x1="0" x2="1"><stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset=".47" stop-color="#fff" stop-opacity="0"/><stop offset=".54" stop-color="#fff"/><stop offset=".97" stop-color="#fff"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient><mask id="mk" maskUnits="userSpaceOnUse" x="0" y="0" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="url(#fl)"/></mask><clipPath id="cl"><rect width="{W}" height="{H}" rx="12"/></clipPath></defs>')
    o.append(f'<rect width="{W}" height="{H}" rx="12" fill="{bg}"/><g clip-path="url(#cl)"><g mask="url(#mk)">')
    o.append(f'<circle cx="812" cy="58" r="20" fill="none" stroke="{sun}" stroke-width="1.2" opacity=".5"/><circle cx="812" cy="58" r="14" fill="{sun}" opacity=".18"/>')
    o.append(f'<path d="M430 {GROUND}H880" stroke="{road}" stroke-width="1.4"/>')
    # road dashes rushing past
    dv = []
    for t in times:
        off = (t * 140) % 60
        dv.append("".join(f"M{fi(x - off)} {GROUND + 14}h24" for x in range(470, 950, 60)))
    o.append(f'<path d="{dv[0]}" stroke="{road}" stroke-width="2" stroke-linecap="round">{anim("d", dv)}</path>')
    o.append(f'<path d="M430 {GROUND + 30}H880" stroke="{road}" stroke-width="1" opacity=".6"/>')
    frames = [(s_of(t), pos(s_of(t), t)) for t in times]
    lines = rng.choice(N, 40, replace=False)
    lv = ["".join(f"M{fi(X[i,0])} {fi(X[i,1])}L{fi(P[i,0])} {fi(P[i,1])}" for i in lines) for _, P in frames]
    lo = [f"{0.4 * math.sin(math.pi * s):.2f}" for s, _ in frames]
    o.append(f'<path d="{lv[0]}" stroke="{mut}" stroke-width=".6" opacity="0">{anim("d", lv)}{anim("opacity", lo)}</path>')
    for g in range(3):
        idx = np.where(grp == g)[0]
        vals = ["".join(f"M{fi(P[i,0])} {fi(P[i,1])}h0" for i in idx) for _, P in frames]
        cols = [lerp_col(sands[g], metal[g], s) for s, _ in frames]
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
