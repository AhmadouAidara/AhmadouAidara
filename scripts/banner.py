"""Animated profile banner: Azur, in blue, is carried across the sea by an optimal transport plan
(squared Euclidean cost, McCann displacement interpolation) and becomes Asmar, in amber, then travels back.

Usage: python scripts/banner.py assets
"""
import math, sys
import numpy as np
from scipy.optimize import linear_sum_assignment

rng = np.random.default_rng(11)
W, H, T, NF, N = 880, 240, 14.0, 70, 520

# ---------- two full bodies facing each other across the sea, each reaching out to the other ----------
def seg_dist(P, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); d = b - a
    if d @ d == 0: return np.linalg.norm(P - a, axis=1)
    u = np.clip(((P - a) @ d) / (d @ d), 0, 1)
    return np.linalg.norm(P - (a + u[:, None] * d), axis=1)
def body(cx, f, cape, n):
    """Filled silhouette standing on y=196, facing right if f=+1, built from capsules and a tunic."""
    def p(x, y): return (cx + f * x, y)
    caps = [(p(0, 66), p(0, 66), 11), (p(0, 78), p(0, 88), 5), (p(0, 92), p(0, 126), 13),
            (p(4, 94), p(32, 104), 4.5), (p(32, 104), p(50, 100), 4),          # arm reaching out
            (p(-4, 94), p(-12, 118), 4.5), (p(-12, 118), p(-8, 138), 4),       # other arm
            (p(4, 134), p(12, 164), 6), (p(12, 164), p(16, 192), 5),           # legs, one step forward
            (p(-4, 134), p(-9, 164), 6), (p(-9, 164), p(-12, 192), 5),
            (p(16, 194), p(26, 194), 2.5), (p(-12, 194), p(-2, 194), 2.5)]
    if cape: caps += [(p(-9, 90), p(-28, 140), 6), (p(-28, 140), p(-40, 170), 5)]
    tunic = np.array([p(-13, 116), p(13, 116), p(21, 150), p(-21, 150)])
    out, total = [], 0
    while total < n:
        P = rng.uniform((cx - 60, 50), (cx + 60, 200), size=(4000, 2)); m = np.zeros(len(P), bool)
        for a, b, r in caps: m |= seg_dist(P, a, b) <= r
        inside = np.ones(len(P), bool)
        for i in range(4):
            e0, e1 = tunic[i], tunic[(i + 1) % 4]
            cr = (e1[0] - e0[0]) * (P[:, 1] - e0[1]) - (e1[1] - e0[1]) * (P[:, 0] - e0[0])
            inside &= cr * f >= 0
        m |= inside; out.append(P[m]); total += m.sum()
    return np.vstack(out)[:n]
AZ, AS = 545.0, 770.0
X = body(AZ, +1, False, N); Y = body(AS, -1, True, N)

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
    P[:, 1] -= 30 * math.sin(math.pi * s) * (0.6 + 0.4 * np.cos(X[:, 0] / 17))   # an arc over the sea
    return P

def lerp_col(a, b, s):
    a = [int(a[i:i + 2], 16) for i in (1, 3, 5)]; b = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * s):02x}" for x, y in zip(a, b))
def fi(v): return str(int(round(v)))
def anim(attr, vals): return f'<animate attributeName="{attr}" dur="{T:.0f}s" repeatCount="indefinite" values="{";".join(vals)}"/>'
grp = (np.argsort(np.argsort(X[:, 1])) * 3) // N

def build(theme):
    if theme == "dark":
        bg, fg, mut, sea, blues, golds, acc = "#0d1117", "#e6edf3", "#8b949e", "#30363d", ["#1f6feb", "#388bfd", "#79c0ff"], ["#9e6a03", "#bb8009", "#d29922"], "#58a6ff"
    else:
        bg, fg, mut, sea, blues, golds, acc = "#ffffff", "#1f2328", "#59636e", "#d0d7de", ["#0550ae", "#0969da", "#54aeff"], ["#6b3d00", "#7d4e00", "#9a6700"], "#0969da"
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t"><title id="t">Ahmadou Aidara. Generative models and 3D/4D vision. Azur crosses the sea by optimal transport and becomes Asmar.</title>']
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
    for P0, cx_, nm in ((X, AZ, "Azur"), (Y, AS, "Asmar")):
        ghost = "".join(f"M{fi(x)} {fi(y)}h0" for x, y in P0[::3])
        o.append(f'<path d="{ghost}" stroke="{mut}" stroke-width="1.6" stroke-linecap="round" opacity=".18"/>')
        o.append(f'<text x="{cx_:.0f}" y="38" text-anchor="middle" font-family="{serif}" font-style="italic" font-size="17" font-weight="600" fill="{blues[1] if nm == "Azur" else golds[2]}">{nm}</text>')
    frames = [(s_of(t), pos(s_of(t), t)) for t in times]
    lines = rng.choice(N, 40, replace=False)
    lv = ["".join(f"M{fi(X[i,0])} {fi(X[i,1])}L{fi(P[i,0])} {fi(P[i,1])}" for i in lines) for _, P in frames]
    lo = [f"{0.45 * math.sin(math.pi * s):.2f}" for s, _ in frames]
    o.append(f'<path d="{lv[0]}" stroke="{mut}" stroke-width=".6" opacity="0">{anim("d", lv)}{anim("opacity", lo)}</path>')
    for g in range(3):
        idx = np.where(grp == g)[0]
        vals = ["".join(f"M{fi(P[i,0])} {fi(P[i,1])}h0" for i in idx) for _, P in frames]
        cols = [lerp_col(blues[g], golds[g], s) for s, _ in frames]
        o.append(f'<path d="{vals[0]}" stroke="{cols[0]}" stroke-width="2" stroke-linecap="round">{anim("d", vals)}{anim("stroke", cols)}</path>')
    o.append('</g></g>')
    font = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"
    o.append(f'<g font-family="{font}"><text x="44" y="104" fill="{fg}" font-size="34" font-weight="600" letter-spacing="-.5">Ahmadou Aidara</text>')
    o.append(f'<text x="46" y="136" fill="{mut}" font-size="15">École des Ponts · MVA, ENS Paris-Saclay</text>')
    o.append(f'<text x="46" y="160" fill="{acc}" font-size="15">Generative models · 3D/4D vision</text></g>')
    o.append('</svg>')
    return "".join(o)

for th in ("dark", "light"):
    open(f"{sys.argv[1]}/banner-{th}.svg", "w").write(build(th))
