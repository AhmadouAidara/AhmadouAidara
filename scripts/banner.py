"""Animated profile banner: the blue eye of Azur is carried across the sea by an optimal transport plan
(squared Euclidean cost, McCann displacement interpolation) and becomes the dark eye of Asmar, then travels back.

Usage: python scripts/banner.py assets
"""
import math, sys
import numpy as np
from scipy.optimize import linear_sum_assignment

rng = np.random.default_rng(11)
W, H, T, NF, N = 880, 240, 14.0, 70, 520

# ---------- two eyes looking at each other across the sea: a blue one (Azur) and a dark amber one (Asmar) ----------
def eye(cx, cy, w, h, look, n_lid=200, n_lash=40, n_iris=200, n_pupil=N - 440):
    u = rng.uniform(-1, 1, n_lid); up = rng.random(n_lid) < .55
    lid = np.stack([cx + w * u, cy + np.where(up, -1, 1) * h * (1 - u ** 2) * np.where(up, 1.0, 0.8)], 1)
    # lashes: short strokes leaving the upper lid
    k = rng.integers(0, 7, n_lash); l = rng.uniform(0, 1, n_lash); ux = -0.75 + 0.25 * k
    bx, by = cx + w * ux, cy - h * (1 - ux ** 2)
    lash = np.stack([bx + 9 * l * ux, by - 11 * l * (0.6 + 0.4 * (1 - ux ** 2))], 1)
    ri = 0.78 * h; ix = cx + look * w * 0.28
    rr = ri * np.sqrt(rng.uniform(0.30, 1.0, n_iris)); aa = rng.uniform(0, 2 * np.pi, n_iris)
    iris = np.stack([ix + rr * np.cos(aa), cy + rr * np.sin(aa)], 1)
    keep = np.abs(iris[:, 1] - cy) <= h * (1 - ((iris[:, 0] - cx) / w) ** 2) * 0.95   # the lids hide the top and bottom
    iris[~keep, 1] = cy + np.clip(iris[~keep, 1] - cy, -0.6 * h, 0.6 * h)
    ap = rng.uniform(0, 2 * np.pi, n_pupil); rp = 0.36 * ri * np.sqrt(rng.uniform(0, 1, n_pupil))
    pupil = np.stack([ix + rp * np.cos(ap), cy + rp * np.sin(ap)], 1)
    return np.vstack([lid, lash, iris, pupil])
AZ = (520.0, 112.0, 62.0, 30.0); AS = (770.0, 112.0, 66.0, 27.0)
X = eye(*AZ, look=+1); Y = eye(*AS, look=-1)
def lid_path(cx, cy, w, h, lo=0.8):
    up = "".join(f"L{cx + w * x:.0f} {cy - h * (1 - x * x):.0f}" for x in np.linspace(-1, 1, 21))
    dn = "".join(f"L{cx + w * x:.0f} {cy + lo * h * (1 - x * x):.0f}" for x in np.linspace(1, -1, 21))
    return "M" + up[1:] + dn + "Z"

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
    P[:, 1] -= 34 * math.sin(math.pi * s) * (0.6 + 0.4 * np.cos(X[:, 0] / 17))   # an arc over the sea
    return P

def lerp_col(a, b, s):
    a = [int(a[i:i + 2], 16) for i in (1, 3, 5)]; b = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * s):02x}" for x, y in zip(a, b))
def fi(v): return str(int(round(v)))
def anim(attr, vals): return f'<animate attributeName="{attr}" dur="{T:.0f}s" repeatCount="indefinite" values="{";".join(vals)}"/>'
grp = (np.argsort(np.argsort(X[:, 0])) * 3) // N

def build(theme):
    if theme == "dark":
        bg, fg, mut, sea, blues, golds, acc = "#0d1117", "#e6edf3", "#8b949e", "#30363d", ["#1f6feb", "#388bfd", "#79c0ff"], ["#9e6a03", "#bb8009", "#d29922"], "#58a6ff"
    else:
        bg, fg, mut, sea, blues, golds, acc = "#ffffff", "#1f2328", "#59636e", "#d0d7de", ["#0550ae", "#0969da", "#54aeff"], ["#6b3d00", "#7d4e00", "#9a6700"], "#0969da"
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t"><title id="t">Ahmadou Aidara. Generative models and 3D/4D vision. The blue eye of Azur crosses the sea by optimal transport and becomes the dark eye of Asmar.</title>']
    o.append(f'<defs><linearGradient id="fl" x1="0" x2="1"><stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset=".43" stop-color="#fff" stop-opacity="0"/><stop offset=".5" stop-color="#fff"/><stop offset=".96" stop-color="#fff"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient><mask id="mk" maskUnits="userSpaceOnUse" x="0" y="0" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="url(#fl)"/></mask><clipPath id="cl"><rect width="{W}" height="{H}" rx="12"/></clipPath></defs>')
    o.append(f'<rect width="{W}" height="{H}" rx="12" fill="{bg}"/><g clip-path="url(#cl)"><g mask="url(#mk)">')
    # the sea between the two shores
    for k, yb in enumerate([200, 211, 222]):
        vals = []
        for t in times:
            ph = 2 * math.pi * t / T * 2 + k
            vals.append("M440 " + fi(yb) + "".join(f"L{x} {fi(yb + 3 * math.sin(x / 26 + ph))}" for x in range(450, 881, 10)))
        o.append(f'<path d="{vals[0]}" fill="none" stroke="{sea}" stroke-width="1.2" opacity="{.9 - .25 * k:.2f}">{anim("d", vals)}</path>')
    serif = "'Iowan Old Style',Charter,Georgia,serif"
    for (cx_, cy_, w_, h_), nm in ((AZ, "Azur"), (AS, "Asmar")):
        o.append(f'<path d="{lid_path(cx_, cy_, w_, h_)}" fill="none" stroke="{mut}" stroke-width=".8" opacity=".35"/>')
        o.append(f'<text x="{cx_:.0f}" y="{cy_ + h_ + 30:.0f}" text-anchor="middle" font-family="{serif}" font-style="italic" font-size="13" fill="{mut}">{nm}</text>')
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
