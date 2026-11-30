"""Animated profile banner: Gaussian noise carried onto a reconstructed 3D scene by an optimal transport map
(McCann displacement interpolation), seen by a slowly orbiting camera.

Usage: python scripts/banner.py assets
"""
import math, random, sys
import numpy as np
from scipy.optimize import linear_sum_assignment

random.seed(7); rng = np.random.default_rng(3)
W, H, T, NF = 880, 240, 14.0, 56

# ---------- target: a small reconstructed scene ----------
def box(c, sz, n):
    out = []
    for _ in range(n):
        f = random.randrange(5); u, v = random.random(), random.random(); sx, sy, sz_ = sz
        p = [(u*sx, sy, v*sz_), (0, u*sy, v*sz_), (sx, u*sy, v*sz_), (u*sx, v*sy, 0), (u*sx, v*sy, sz_)][f]
        out.append((c[0]+p[0], c[1]+p[1], c[2]+p[2]))
    return out
scene = []
scene += [(random.uniform(-2.8, 2.8), 0.0, random.uniform(-2.2, 1.8)) for _ in range(190)]
scene += box((-2.5, 0, -1.9), (1.1, 1.0, 0.8), 150)
scene += box((-2.1, 1.0, -1.75), (0.5, 0.45, 0.5), 50)
scene += box((1.1, 0, 0.7), (0.6, 0.5, 0.6), 70)
for _ in range(100):
    a = random.uniform(0, 2*math.pi); scene.append((2.2+0.28*math.cos(a), random.uniform(0, 1.9), -1.3+0.28*math.sin(a)))
scene += [(random.uniform(-2.8, 2.8), random.uniform(0, 2.0), -2.2) for _ in range(90)]
Y = np.array(scene); N = len(Y)
# ---------- source: Gaussian noise ----------
X = rng.normal(size=(N, 3)) * np.array([0.8, 0.45, 0.7]) + np.array([0.0, 1.0, -0.2])
# ---------- OT map between the two empirical measures (squared Euclidean cost) ----------
C = ((X[:, None, :] - Y[None, :, :])**2).sum(-1)
r, c = linear_sum_assignment(C); TY = Y[c[np.argsort(r)]]

# ---------- camera ----------
TARGET = np.array([0.0, 0.75, -0.2]); DIST, ELEV, CX, CY, F = 9.0, math.radians(26), 655, 112, 470
def proj(P, t):
    a = math.radians(28) * math.sin(2*math.pi*t/T)
    q = P - TARGET
    x = math.cos(-a)*q[:, 0] + math.sin(-a)*q[:, 2]; z = -math.sin(-a)*q[:, 0] + math.cos(-a)*q[:, 2]; y = q[:, 1]
    y, z = math.cos(-ELEV)*y - math.sin(-ELEV)*z, math.sin(-ELEV)*y + math.cos(-ELEV)*z
    d = DIST - z
    return np.stack([CX + F*x/d, CY - F*y/d], 1)

# ---------- timeline: noise, transport, scene, transport back ----------
def ease(u): u = min(max(u, 0), 1); return u*u*(3-2*u)
def s_of(t):
    p = t / T
    if p < .10: return 0.0
    if p < .40: return ease((p-.10)/.30)
    if p < .78: return 1.0
    if p < .96: return 1 - ease((p-.78)/.18)
    return 0.0
times = [T*k/NF for k in range(NF+1)]

# colour by position along the first principal axis of the noise, so the map is visible
order = np.argsort(np.argsort(X[:, 0])); grp = (order * 3) // N
lines = rng.choice(N, 46, replace=False)

def fi(v): return str(int(round(v)))
def anim(attr, vals): return f'<animate attributeName="{attr}" dur="{T:.0f}s" repeatCount="indefinite" values="{";".join(vals)}"/>'

def build(theme):
    if theme == "dark":
        bg, fg, mut, cols, acc = "#0d1117", "#e6edf3", "#8b949e", ["#388bfd", "#79c0ff", "#d2a8ff"], "#58a6ff"
    else:
        bg, fg, mut, cols, acc = "#ffffff", "#1f2328", "#59636e", ["#0969da", "#54aeff", "#8250df"], "#0969da"
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t"><title id="t">Ahmadou Aidara. Generative models and 3D/4D vision. As far back as I can remember, I always wanted to transport mass optimally.</title>']
    o.append(f'<defs><linearGradient id="fl" x1="0" x2="1"><stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset=".45" stop-color="#fff" stop-opacity="0"/><stop offset=".56" stop-color="#fff"/><stop offset=".94" stop-color="#fff"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient><mask id="mk" maskUnits="userSpaceOnUse" x="0" y="0" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="url(#fl)"/></mask><clipPath id="cl"><rect width="{W}" height="{H}" rx="12"/></clipPath></defs>')
    o.append(f'<rect width="{W}" height="{H}" rx="12" fill="{bg}"/><g clip-path="url(#cl)"><g mask="url(#mk)">')
    frames = []
    for t in times:
        s = s_of(t); P = (1-s)*X + s*TY
        frames.append((s, proj(P, t), proj(X, t)))
    # coupling segments: from the source sample to its current position, visible while moving
    lv, lo = [], []
    for s, P2, X2 in frames:
        lv.append("".join(f"M{fi(X2[i,0])} {fi(X2[i,1])}L{fi(P2[i,0])} {fi(P2[i,1])}" for i in lines))
        lo.append(f"{0.55*math.sin(math.pi*s):.2f}")
    o.append(f'<path d="{lv[0]}" stroke="{mut}" stroke-width=".7" opacity="0">{anim("d", lv)}{anim("opacity", lo)}</path>')
    for g in range(3):
        idx = np.where(grp == g)[0]
        vals = ["".join(f"M{fi(P2[i,0])} {fi(P2[i,1])}h0" for i in idx) for _, P2, _ in frames]
        o.append(f'<path d="{vals[0]}" stroke="{cols[g]}" stroke-width="2" stroke-linecap="round" opacity=".85">{anim("d", vals)}</path>')
    o.append('</g></g>')
    font = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"
    serif = "'Iowan Old Style',Charter,Georgia,serif"
    o.append(f'<g font-family="{font}"><text x="44" y="82" fill="{fg}" font-size="34" font-weight="600" letter-spacing="-.5">Ahmadou Aidara</text>')
    o.append(f'<text x="46" y="112" fill="{mut}" font-size="15">École des Ponts · MVA, ENS Paris-Saclay</text>')
    o.append(f'<text x="46" y="135" fill="{acc}" font-size="15">Generative models · 3D/4D vision</text></g>')
    o.append(f'<g font-family="{serif}" font-style="italic" font-size="13.5" fill="{mut}"><text x="46" y="174">“As far back as I can remember,</text><text x="46" y="192">I always wanted to transport mass optimally.”</text></g>')
    o.append('</svg>')
    return "".join(o)

for th in ("dark", "light"):
    open(f"{sys.argv[1]}/banner-{th}.svg", "w").write(build(th))
