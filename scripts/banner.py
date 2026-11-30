"""Animated profile banner: a penalty-area scene in perspective, three takes in a loop. Before each kick,
several possible shots are sampled and drawn, as a generative model would. Take 1: the planted foot
slips and the player lands on his back. Take 2: he dribbles past a defender, who slides the wrong way,
then blazes the shot over the bar. Take 3: off the post. Take 4: top corner.

Usage: python scripts/banner.py assets
"""
import math, sys
import numpy as np

W, H, NF = 880, 240, 240
rng = np.random.default_rng(4)

# ---------- camera ----------
EYE = np.array([-27.0, 7.0, 27.0]); LOOK = np.array([-1.0, 0.8, 9.5]); F, CX, CY = 740, 625, 110
fw = LOOK - EYE; fw /= np.linalg.norm(fw)
rt = np.cross(fw, [0, 1, 0]); rt /= np.linalg.norm(rt); up = np.cross(rt, fw)
def proj(P):
    P = np.atleast_2d(np.asarray(P, float)) - EYE
    x, y, z = P @ rt, P @ up, P @ fw
    return np.stack([CX + F * x / z, CY - F * y / z], 1)
def path(P, close=False):
    Q = proj(P); s = f"M{Q[0,0]:.1f} {Q[0,1]:.1f}" + "".join(f"L{q[0]:.1f} {q[1]:.1f}" for q in Q[1:])
    return s + ("Z" if close else "")

# ---------- pitch markings (metres; goal line z = 0, goal centred on x = 0) ----------
def rect(x0, x1, z0, z1): return [(x0, 0, z0), (x1, 0, z0), (x1, 0, z1), (x0, 0, z1)]
arc = [(9.15 * math.sin(a), 0, 11 + 9.15 * math.cos(a)) for a in np.linspace(-0.927, 0.927, 24)]
lines = [path([(-30, 0, 0), (30, 0, 0)]), path(rect(-20.16, 20.16, 0, 16.5)), path(rect(-9.16, 9.16, 0, 5.5)), path(arc)]
spot = proj([(0, 0, 11)])[0]
GW, GH, GD = 3.66, 2.44, 1.8
goal_front = path([(-GW, 0, 0), (-GW, GH, 0), (GW, GH, 0), (GW, 0, 0)])
def net(bulge=0.0, at=(2.6, 2.0)):
    """Back and side netting; `bulge` pushes the back net out around the point where the ball hits."""
    segs = []
    def back(x, y):
        d = math.exp(-((x - at[0]) ** 2 + (y - at[1]) ** 2) / 1.2)
        return (x, y, -GD - bulge * d)
    for x in np.linspace(-GW, GW, 13): segs.append(path([back(x, y) for y in np.linspace(0, GH, 7)]))
    for y in np.linspace(0, GH, 7): segs.append(path([back(x, y) for x in np.linspace(-GW, GW, 13)]))
    for sx in (-GW, GW):
        segs.append(path([(sx, GH, 0), back(sx, GH), back(sx, 0), (sx, 0, 0)]))
    segs.append(path([(-GW, GH, 0), back(-GW, GH)])); segs.append(path([(GW, GH, 0), back(GW, GH)]))
    return "".join(segs)

# ---------- four takes: a slip, a shot over the bar, the post, then the real goal ----------
NT = 4; TAKE = 6.0; T = NT * TAKE
BALL0 = np.array([-3.0, 0.11, 17.5])
TARGET = np.array([2.9, 2.05, -0.2])
R_RUN0, R_KICK = 0.5, 3.0            # times inside a take
def bezier(a, c, b, u): return ((1 - u) ** 2)[:, None] * a + (2 * u * (1 - u))[:, None] * c + (u ** 2)[:, None] * b
def shot(target, curl, lift):
    c = (BALL0 + target) / 2 + np.array([curl, lift, 0])
    return lambda u: bezier(BALL0, c, target, np.atleast_1d(u))
SAMPLES = [((-2.6, 0.5, -0.2), -2.5, 1.0), ((4.6, 1.4, -0.2), 2.0, 1.6), ((0.4, 3.3, -0.2), 0.5, 2.6),
           ((-3.1, 2.0, -0.2), -1.5, 2.0), (tuple(TARGET), 3.2, 2.2)]
shots = [shot(np.array(t), c, l) for t, c, l in SAMPLES]
REAL = shots[-1]
BALL1 = None   # set below, once FWD and SIDE exist
POST_HIT = np.array([GW - 0.12, 1.25, 0.1])
POST_SHOT = shot(POST_HIT, 1.8, 1.0)

START = BALL0 + np.array([-3.2, 0, 7.0])
FWD = BALL0 - START; FWD[1] = 0; FWD /= np.linalg.norm(FWD)
SIDE = np.cross([0, 1, 0], FWD)
UP = np.array([0.0, 1.0, 0.0])
BALL1 = BALL0 + SIDE * 1.7 + FWD * 0.6          # where the dribble takes the ball
DEF0 = BALL0 + FWD * 0.9                        # the defender
OVER = lambda u: bezier(BALL1, (BALL1 + np.array([-0.4, 3.6, -7.0])) / 2 + np.array([0, 1.9, 0]), np.array([-0.4, 3.6, -7.0]), np.atleast_1d(u))
POST_BACK = lambda u: bezier(POST_HIT, POST_HIT + np.array([1.2, 1.4, 3.0]), POST_HIT + np.array([2.6, -1.14, 7.5]), np.atleast_1d(u))

def local_pose(run_ph, running, kick, arms_up=0.0, legs_up=0.0, sit=0.0):
    """Joints in the body frame (side, up, forward), feet near y = 0."""
    sw = 0.55 * math.sin(run_ph) if running else 0.0
    hip = np.array([0, 0.95 + (0.05 * abs(math.sin(run_ph)) if running else 0) - 0.5 * sit, 0])
    def leg(sg, ang, bend):
        h = hip + np.array([0.11 * sg, 0, 0])
        k = h + 0.47 * np.array([0, -math.cos(ang), math.sin(ang)])
        a2 = ang - bend; an = k + 0.47 * np.array([0, -math.cos(a2), math.sin(a2)])
        return h, k, an, an + np.array([0, 0, 0.16])
    lang = -sw - 0.15 * (kick != 0) + legs_up * 1.3 + sit * 1.4
    rang = sw + kick + legs_up * 1.5 + sit * 1.4
    L = leg(+1, lang, (0.5 * max(0, -math.sin(run_ph)) if running else 0.2) + sit * 1.6)
    Rg = leg(-1, rang, (0.6 * max(0, math.sin(run_ph)) if running else 0.9 * max(0, -kick) + 0.1) + sit * 1.6)
    neck = hip + np.array([0, 0.55, 0.12 * (1 - sit)]); head = neck + np.array([0, 0.22, 0.04])
    def arm(sg, ang, raise_):
        sh = neck + np.array([0.19 * sg, -0.05, 0])
        a = ang * (1 - raise_) + math.pi * 0.95 * raise_
        e = sh + 0.3 * np.array([0.12 * sg + 0.2 * raise_ * sg, -math.cos(a), math.sin(a) * (1 - raise_)])
        w = e + 0.28 * np.array([0.1 * sg, -math.cos(a + 0.5 * (1 - raise_)), math.sin(a + 0.6) * (1 - raise_)])
        return sh, e, w
    out_ = 0.0 if running else 0.9
    AL = arm(+1, (sw if running else -0.3) , arms_up); AR = arm(-1, (-sw if running else out_), arms_up)
    bones = [(hip, neck), (neck, head)] + [(L[i], L[i + 1]) for i in range(3)] + [(Rg[i], Rg[i + 1]) for i in range(3)] + \
            [(L[0], Rg[0])] + [(AL[i], AL[i + 1]) for i in range(2)] + [(AR[i], AR[i + 1]) for i in range(2)] + [(AL[0], AR[0])]
    joints = [neck, hip, L[1], L[2], Rg[1], Rg[2], AL[1], AL[2], AR[1], AR[2]]
    return bones, joints, head

def to_world(p, root, yaw=0.0, tilt=0.0, pivot_y=0.0):
    """Tilt backwards about the side axis (around a pivot at height pivot_y), then yaw, then place."""
    x, y, z = p; y -= pivot_y
    y, z = y * math.cos(tilt) + z * math.sin(tilt), -y * math.sin(tilt) + z * math.cos(tilt)
    y += pivot_y
    c, s_ = math.cos(yaw), math.sin(yaw)
    x, z = c * x + s_ * z, -s_ * x + c * z
    return root + x * SIDE + y * UP + z * FWD

def ease(u): u = min(max(u, 0), 1); return u * u * (3 - 2 * u)
def runup_root(t, ball=None):
    plant = (BALL0 if ball is None else ball) - FWD * 0.55 - SIDE * 0.35
    u = ease((t - R_RUN0) / (R_KICK - R_RUN0)) * 0.3 + min(max((t - R_RUN0) / (R_KICK - R_RUN0), 0), 1) * 0.7
    return START + (plant - START) * u

def state(t):
    """Skeleton (bones, joints, head) and ball position at global time t."""
    take, tl = int(t // TAKE) % NT, t % TAKE
    ph = 2 * math.pi * 1.7 * (tl - R_RUN0)
    running = R_RUN0 < tl < R_KICK - 0.25
    root = runup_root(tl); ball = BALL0.copy()
    kick = 0.0; yaw = tilt = 0.0; arms = legs = sit = 0.0; pivot = 0.0
    if tl > R_KICK - 0.35 and tl <= R_KICK: kick = -1.0 * (tl - (R_KICK - 0.35)) / 0.35
    if take == 0:   # the planted foot slips: he falls on his back, legs up; the ball trickles away
        if tl > R_KICK - 0.15:
            u = ease((tl - (R_KICK - 0.15)) / 0.45)
            tilt = 1.4 * u; legs = 0.55 * u; arms = 0.6 * u; pivot = 0.0
            root = runup_root(R_KICK - 0.15) + FWD * 0.5 * u
            kick = -0.2
            ball = BALL0 + FWD * 1.4 * ease((tl - R_KICK) / 2.0) + SIDE * 0.3 * ease((tl - R_KICK) / 2.0)
            if tl > R_KICK + 1.2:   # little kick of the legs on the ground
                legs += 0.15 * math.sin(2 * math.pi * 3 * (tl - R_KICK))
    elif take == 1:  # runs with the ball, pushes it past the defender, then blazes it over the bar
        root = runup_root(tl, BALL1)
        T_CUT = 2.0
        if tl < T_CUT:                                   # ball at his feet
            ball = START + (BALL0 - FWD * 0.9 - START) * ease((tl - R_RUN0) / (T_CUT - R_RUN0)) + FWD * 0.45
            ball[1] = 0.11
        elif tl < R_KICK:                                # the touch past the defender
            a = BALL0 - FWD * 0.9 + FWD * 0.45; a[1] = 0.11
            ball = a + (BALL1 - a) * ease((tl - T_CUT) / 0.7)
        else:
            ball = BALL1.copy()
        if tl > R_KICK:
            u = min(1, (tl - R_KICK) / 0.18); kick = -1.0 + 2.6 * u
            kick = kick * max(0, 1 - (tl - R_KICK - 0.5) / 0.8) if tl > R_KICK + 0.5 else kick
            tilt = -0.35 * ease((tl - R_KICK) / 0.3) * (1 - ease((tl - R_KICK - 0.8) / 0.5))   # leaning back: that is why
            root = runup_root(R_KICK, BALL1) + FWD * 0.4 * ease((tl - R_KICK) / 0.6)
            ball = OVER(min(1, (tl - R_KICK) / 1.4))[0]
            arms = 0.55 * ease((tl - R_KICK - 1.1) / 0.3)                                     # hands on the head
    elif take == 2:  # a clean strike, off the post, back into play; he drops to his knees
        if tl > R_KICK:
            T_HIT = R_KICK + 0.9
            u = min(1, (tl - R_KICK) / 0.18); kick = -1.0 + 2.4 * u
            kick = kick * max(0, 1 - (tl - R_KICK - 0.5) / 0.8) if tl > R_KICK + 0.5 else kick
            root = runup_root(R_KICK) + FWD * 0.4 * ease((tl - R_KICK) / 0.6)
            ball = POST_SHOT((tl - R_KICK) / 0.9)[0] if tl < T_HIT else POST_BACK(min(1, (tl - T_HIT) / 1.3))[0]
            arms = 0.55 * ease((tl - T_HIT - 0.1) / 0.3)
            sit = 0.55 * ease((tl - T_HIT - 0.7) / 0.5)
    else:            # the real shot, top corner, then a celebration
        T_GOAL = R_KICK + 1.3
        if tl > R_KICK:
            u = min(1, (tl - R_KICK) / 0.18); kick = -1.0 + 2.4 * u
            kick = kick * max(0, 1 - (tl - R_KICK - 0.5) / 0.8) if tl > R_KICK + 0.5 else kick
            root = runup_root(R_KICK) + FWD * 0.4 * ease((tl - R_KICK) / 0.6)
            if tl < T_GOAL: ball = REAL((tl - R_KICK) / (T_GOAL - R_KICK))[0]
            else:
                dr = min(1, (tl - T_GOAL) / 0.9); ball = TARGET + np.array([0, -1.9 * dr * dr, -0.7 * min(1, (tl - T_GOAL) / 0.3)])
            if tl > T_GOAL:
                arms = ease((tl - T_GOAL) / 0.3); hop = 0.18 * abs(math.sin(2 * math.pi * 1.6 * (tl - T_GOAL)))
                root = root + UP * hop
    bones, joints, head = local_pose(ph, running, kick, arms, legs, sit)
    W_ = lambda p: to_world(p, root, yaw, tilt, pivot)
    # defender: faces the player, then slides the wrong way and stays down
    v = ease((tl - 2.0) / 0.5) if take == 1 else 0.0
    dyaw = math.pi + 0.5 * math.pi * v
    droot = DEF0 - SIDE * 1.6 * ease((tl - 2.0) / 0.8) if take == 1 else DEF0
    db, dj, dh = local_pose(0.0, False, 0.0, 0.0, 0.5 * v, 0.0)
    D_ = lambda p: to_world(p, droot, dyaw, 1.25 * v, 0.0)
    return ([(W_(a), W_(b)) for a, b in bones], [W_(j) for j in joints], W_(head), ball, take,
            [(D_(a), D_(b)) for a, b in db], D_(dh))

def fmt(v): return f"{v:.1f}"
def anim(attr, vals, extra=""): return f'<animate attributeName="{attr}" dur="{T:.0f}s" repeatCount="indefinite" values="{";".join(vals)}"{extra}/>'
def kt(pairs, attr):
    return (f'<animate attributeName="{attr}" dur="{T:.0f}s" repeatCount="indefinite" keyTimes="{";".join(f"{a / T:.4f}" for a, _ in pairs)}" '
            f'values="{";".join(str(v) for _, v in pairs)}"/>')

def build(theme):
    if theme == "dark":
        bg, fg, mut, pitch, body, joint, acc, samples, real = "#0d1117", "#e6edf3", "#8b949e", "#8b949e", "#58a6ff", "#e6edf3", "#58a6ff", ["#79c0ff", "#d2a8ff", "#56d4dd", "#a5d6ff", "#bc8cff"], "#ffd33d"
    else:
        bg, fg, mut, pitch, body, joint, acc, samples, real = "#ffffff", "#1f2328", "#59636e", "#59636e", "#0969da", "#1f2328", "#0969da", ["#218bff", "#8250df", "#1b7c83", "#54aeff", "#a475f9"], "#bf8700"
    times = [T * i / NF for i in range(NF + 1)]
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t"><title id="t">Ahmadou Aidara. Generative models and 3D/4D vision.</title>',
         f'<defs><linearGradient id="fl" x1="0" x2="1"><stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset=".42" stop-color="#fff" stop-opacity="0"/><stop offset=".52" stop-color="#fff"/><stop offset=".97" stop-color="#fff"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient>'
         f'<mask id="mk" maskUnits="userSpaceOnUse" x="0" y="0" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="url(#fl)"/></mask><clipPath id="cl"><rect width="{W}" height="{H}" rx="12"/></clipPath>'
         f'<filter id="glow" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="2" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>',
         f'<rect width="{W}" height="{H}" rx="12" fill="{bg}"/><g clip-path="url(#cl)"><g mask="url(#mk)">']
    o.append(f'<path d="{"".join(lines)}" fill="none" stroke="{pitch}" stroke-width="1.1" opacity=".55" stroke-linejoin="round"/>')
    o.append(f'<circle cx="{spot[0]:.1f}" cy="{spot[1]:.1f}" r="1.6" fill="{pitch}" opacity=".6"/>')
    # net, bulging when the ball arrives
    nets = [net(0.0), net(0.0), net(0.9), net(0.25), net(0.0), net(0.0)]
    TG = 3 * TAKE + R_KICK + 1.3; tk = [0, TG - 0.05, TG + 0.15, TG + 0.5, TG + 0.9, T]
    o.append(f'<path d="{nets[0]}" fill="none" stroke="{pitch}" stroke-width=".6" opacity=".45">'
             f'<animate attributeName="d" dur="{T:.0f}s" repeatCount="indefinite" keyTimes="{";".join(f"{a / T:.4f}" for a in tk)}" values="{";".join(nets)}"/></path>')
    o.append(f'<path d="{goal_front}" fill="none" stroke="{fg}" stroke-width="2.2" stroke-linejoin="round" opacity=".9"/>')
    # sampled futures, drawn before each kick; only in the third take does the real shot follow one of them
    u = np.linspace(0, 1, 40)
    for i, sh_ in enumerate(shots):
        d = path(sh_(u)); last = i == len(shots) - 1; col = samples[i % len(samples)]
        pairs = [(0, 0)]
        for k in range(NT):
            t0 = k * TAKE + 1.3 + 0.28 * i; kk = k * TAKE + R_KICK
            keep = .9 if (k == NT - 1 and last) else .15
            pairs += [(t0, 0), (t0 + .2, .8), (kk, .8), (kk + .4, keep), (k * TAKE + 5.4, 0)]
        pairs.append((T, 0))
        o.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="1.2" stroke-dasharray="1 4" stroke-linecap="round" opacity="0">' + kt(pairs, "opacity") + "</path>")
        e = proj(sh_(np.array([1.0])))[0]
        o.append(f'<circle cx="{e[0]:.1f}" cy="{e[1]:.1f}" r="2.4" fill="{col}" opacity="0">' + kt(pairs, "opacity") + "</circle>")
    # the actual path of the ball in take 3, in gold
    o.append(f'<path d="{path(REAL(u))}" fill="none" stroke="{real}" stroke-width="1.8" stroke-dasharray="1 4" stroke-linecap="round" opacity="0">'
             + kt([(0, 0), (3 * TAKE + R_KICK, 0), (3 * TAKE + R_KICK + .3, .95), (3 * TAKE + 5.3, .6), (3 * TAKE + 5.7, 0), (T, 0)], "opacity") + "</path>")
    # player and ball
    bv, jv, hx, hy, bx, by, br, sx, sy, dv, dx, dy = [], [], [], [], [], [], [], [], [], [], [], []
    for t in times:
        bones, joints, head, ball, _, dbones, dhead = state(t)
        dv.append("".join("M{:.1f} {:.1f}L{:.1f} {:.1f}".format(*proj(a)[0], *proj(b)[0]) for a, b in dbones))
        d_ = proj(dhead)[0]; dx.append(fmt(d_[0])); dy.append(fmt(d_[1]))
        bv.append("".join("M{:.1f} {:.1f}L{:.1f} {:.1f}".format(*proj(a)[0], *proj(b)[0]) for a, b in bones))
        jv.append("".join("M{:.1f} {:.1f}h0".format(*proj(j)[0]) for j in joints))
        h = proj(head)[0]; hx.append(fmt(h[0])); hy.append(fmt(h[1]))
        q = proj(ball)[0]; g = proj(ball * np.array([1, 0, 1]))[0]; z = (ball - EYE) @ fw
        bx.append(fmt(q[0])); by.append(fmt(q[1])); br.append(fmt(max(1.6, 0.11 * F / z))); sx.append(fmt(g[0])); sy.append(fmt(g[1]))
    op = []
    for k in range(NT):
        op += [(k * TAKE, 0), (k * TAKE + .3, 1), (k * TAKE + 5.6, 1), (k * TAKE + 5.95, 0)]
    op.append((T, 0))
    dop = [(0, 0), (TAKE, 0), (TAKE + .3, 1), (TAKE + 5.6, 1), (TAKE + 5.95, 0), (T, 0)]
    o.append(f'<g opacity="0">{kt(dop, "opacity")}<path d="{dv[0]}" stroke="{mut}" stroke-width="2.4" stroke-linecap="round" fill="none">{anim("d", dv)}</path>'
             f'<circle r="4.6" fill="none" stroke="{mut}" stroke-width="2" cx="{dx[0]}" cy="{dy[0]}">{anim("cx", dx)}{anim("cy", dy)}</circle></g>')
    # the post rings
    ph_ = proj(POST_HIT)[0]; th_ = 2 * TAKE + R_KICK + 0.9
    rays = "".join(f'M{ph_[0] + 6 * math.cos(a):.1f} {ph_[1] + 6 * math.sin(a):.1f}l{7 * math.cos(a):.1f} {7 * math.sin(a):.1f}' for a in np.linspace(-2.4, 0.9, 5))
    ring = [(0, 0), (th_, 0), (th_ + .05, 1), (th_ + .6, 1), (th_ + .9, 0), (T, 0)]
    o.append(f'<path d="{rays}" stroke="{real}" stroke-width="1.6" stroke-linecap="round" opacity="0">{kt(ring, "opacity")}</path>')
    o.append(f'<g filter="url(#glow)">{kt(op, "opacity")}<path d="{bv[0]}" stroke="{body}" stroke-width="2.6" stroke-linecap="round" fill="none">{anim("d", bv)}</path>'
             f'<circle r="5" fill="none" stroke="{body}" stroke-width="2.2" cx="{hx[0]}" cy="{hy[0]}">{anim("cx", hx)}{anim("cy", hy)}</circle></g>')
    o.append(f'<path d="{jv[0]}" stroke="{joint}" stroke-width="3" stroke-linecap="round">{anim("d", jv)}{kt(op, "opacity")}</path>')
    o.append(f'<ellipse rx="4" ry="1.3" fill="{mut}" opacity=".4" cx="{sx[0]}" cy="{sy[0]}">{anim("cx", sx)}{anim("cy", sy)}{kt(op, "opacity")}</ellipse>')
    o.append(f'<circle fill="{fg}" stroke="{bg}" stroke-width=".8" cx="{bx[0]}" cy="{by[0]}" r="{br[0]}">{anim("cx", bx)}{anim("cy", by)}{anim("r", br)}{kt(op, "opacity")}</circle>')
    o.append('</g></g>')
    font = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"
    o.append(f'<g font-family="{font}"><text x="44" y="104" fill="{fg}" font-size="34" font-weight="600" letter-spacing="-.5">Ahmadou Aidara</text>'
             f'<text x="46" y="136" fill="{mut}" font-size="15">École des Ponts · MVA, ENS Paris-Saclay</text>'
             f'<text x="46" y="160" fill="{acc}" font-size="15">Generative models · 3D/4D vision</text></g></svg>')
    return "".join(o)

for th in ("dark", "light"):
    open(f"{sys.argv[1]}/banner-foot2-{th}.svg", "w").write(build(th))
