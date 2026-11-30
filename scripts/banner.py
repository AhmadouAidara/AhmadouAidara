"""Animated profile banner: a reconstructed point cloud, input cameras and a moving object with point tracks.

Usage: python scripts/banner.py assets
"""
import math, random, sys
random.seed(7)
W,H=880,240; T=12.0; NF=40
def rot_y(p,a):
    x,y,z=p; c,s=math.cos(a),math.sin(a); return (c*x+s*z,y,-s*x+c*z)
def rot_x(p,a):
    x,y,z=p; c,s=math.cos(a),math.sin(a); return (x,c*y-s*z,s*y+c*z)
def rot_axis(p,k,a):
    # Rodrigues
    kx,ky,kz=k; x,y,z=p; c,s=math.cos(a),math.sin(a); d=kx*x+ky*y+kz*z
    cx,cy,cz=ky*z-kz*y,kz*x-kx*z,kx*y-ky*x
    return (x*c+cx*s+kx*d*(1-c), y*c+cy*s+ky*d*(1-c), z*c+cz*s+kz*d*(1-c))
TARGET=(0.0,0.7,-0.2); DIST=9.0; ELEV=math.radians(27); CX,CY=655,112; F=470
def cam(t):
    return math.radians(28)*math.sin(2*math.pi*t/T)
def proj(p,t):
    q=(p[0]-TARGET[0],p[1]-TARGET[1],p[2]-TARGET[2])
    q=rot_y(q,-cam(t)); q=rot_x(q,-ELEV)
    z=DIST-q[2]
    return (CX+F*q[0]/z, CY-F*q[1]/z, z)
# --- static scene
static=[]
for _ in range(200):  # floor
    static.append((random.uniform(-2.8,2.8),random.gauss(0,0.008),random.uniform(-2.2,1.8)))
def box(c,sz,n):
    out=[]
    for _ in range(n):
        f=random.randrange(5); u,v=random.random(),random.random()
        sx,sy,sz_=sz
        if f==0: p=(u*sx,sy,v*sz_)
        elif f==1: p=(0,u*sy,v*sz_)
        elif f==2: p=(sx,u*sy,v*sz_)
        elif f==3: p=(u*sx,v*sy,0)
        else: p=(u*sx,v*sy,sz_)
        out.append((c[0]+p[0],c[1]+p[1],c[2]+p[2]))
    return out
static+=box((-2.5,0,-1.9),(1.1,1.0,0.8),260)
static+=box((-2.1,1.0,-1.75),(0.5,0.45,0.5),90)
static+=box((1.3,0,0.9),(0.6,0.5,0.6),110)
for _ in range(170):  # pillar
    a=random.uniform(0,2*math.pi); y=random.uniform(0,1.9)
    static.append((2.2+0.28*math.cos(a),y,-1.3+0.28*math.sin(a)))
for _ in range(120):  # back wall, sparse
    static.append((random.uniform(-2.8,2.8),random.uniform(0,2.0),-2.2+random.gauss(0,0.01)))
# camera frustums (input views), static in world
frust=[]
for i,a in enumerate([-1.1,-0.55,0.0,0.55,1.1]):
    c=(2.6*math.sin(a),0.95,2.3*math.cos(a)+0.4)
    # look at origin
    fw=(-c[0],0.45-c[1],-c[2]); n=math.sqrt(sum(v*v for v in fw)); fw=tuple(v/n for v in fw)
    up=(0,1,0); rt=(fw[1]*up[2]-fw[2]*up[1],fw[2]*up[0]-fw[0]*up[2],fw[0]*up[1]-fw[1]*up[0]); n=math.sqrt(sum(v*v for v in rt)); rt=tuple(v/n for v in rt)
    u2=(rt[1]*fw[2]-rt[2]*fw[1],rt[2]*fw[0]-rt[0]*fw[2],rt[0]*fw[1]-rt[1]*fw[0])
    d=0.26; w=0.18; h=0.12
    corners=[tuple(c[j]+d*fw[j]+sx*w*rt[j]+sy*h*u2[j] for j in range(3)) for sx,sy in [(-1,-1),(1,-1),(1,1),(-1,1)]]
    frust.append((c,corners))
# dynamic ball
R=0.42; sphere=[]
ga=math.pi*(3-math.sqrt(5))
for i in range(90):
    y=1-2*(i+0.5)/90; r=math.sqrt(1-y*y); th=ga*i
    sphere.append((R*r*math.cos(th),R*y,R*r*math.sin(th)))
AX=(0.35,0.8,0.48); n=math.sqrt(sum(v*v for v in AX)); AX=tuple(v/n for v in AX)
def ball_center(t):
    s=2*math.pi*t/T
    return (-0.1+1.25*math.cos(s), R+0.35*abs(math.sin(2*s)), 0.2+0.75*math.sin(s))
def ball_pts(t):
    c=ball_center(t); a=-2*math.pi*3*t/T
    return [tuple(c[j]+q[j] for j in range(3)) for q in (rot_axis(p,AX,a) for p in sphere)]
tracked=list(range(5,90,15))
times=[T*k/NF for k in range(NF+1)]
def fmt(v): return f"{v:.1f}"
def fi(v): return f"{round(v)}"
def pts_path(P,t):
    return "".join(f"M{fi(x)} {fi(y)}h0" for x,y,_ in (proj(p,t) for p in P))
def anim(attr,vals,extra=""):
    return f'<animate attributeName="{attr}" dur="{T:.0f}s" repeatCount="indefinite"{extra} values="{";".join(vals)}"/>'
def build(theme):
    if theme=="dark":
        bg,fg,mut,pt,acc,acc2="#0d1117","#e6edf3","#8b949e","#8b949e","#58a6ff","#79c0ff"
    else:
        bg,fg,mut,pt,acc,acc2="#ffffff","#1f2328","#59636e","#59636e","#0969da","#218bff"
    o=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t"><title id="t">Ahmadou Aidara. Generative models and 3D/4D vision.</title>']
    o.append(f'<defs><linearGradient id="fl" x1="0" x2="1"><stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset=".44" stop-color="#fff" stop-opacity="0"/><stop offset=".54" stop-color="#fff"/><stop offset=".93" stop-color="#fff"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient><linearGradient id="fv" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset=".15" stop-color="#fff"/><stop offset=".85" stop-color="#fff"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient><mask id="mk" maskUnits="userSpaceOnUse" x="0" y="0" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="url(#fl)"/></mask><clipPath id="cl"><rect width="{W}" height="{H}" rx="12"/></clipPath></defs>')
    o.append(f'<rect width="{W}" height="{H}" rx="12" fill="{bg}"/><g clip-path="url(#cl)"><g mask="url(#mk)">')
    # static points in depth buckets (by world z)
    buckets=[[],[],[]]
    for p in static:
        b=0 if p[2]<-1.0 else (1 if p[2]<0.6 else 2)
        buckets[b].append(p)
    for b,op,sw in zip(buckets,[.35,.55,.8],[1.6,1.9,2.2]):
        vals=[pts_path(b,t) for t in times]
        o.append(f'<path d="{vals[0]}" stroke="{pt}" stroke-width="{sw}" stroke-linecap="round" opacity="{op}">{anim("d",vals)}</path>')
    # frustums
    for c,cs in frust:
        vals=[]
        for t in times:
            P=[proj(c,t)]+[proj(q,t) for q in cs]
            s="".join(f"M{fmt(P[0][0])} {fmt(P[0][1])}L{fmt(P[i][0])} {fmt(P[i][1])}" for i in range(1,5))
            s+=f"M{fmt(P[1][0])} {fmt(P[1][1])}"+"".join(f"L{fmt(P[i][0])} {fmt(P[i][1])}" for i in (2,3,4))+"Z"
            vals.append(s)
        o.append(f'<path d="{vals[0]}" fill="none" stroke="{mut}" stroke-width="1" stroke-linejoin="round" opacity=".7">{anim("d",vals)}</path>')
    # shadow of ball
    sh=[]
    for t in times:
        c=ball_center(t); x,y,_=proj((c[0],0,c[2]),t); sh.append((x,y,c[1]))
    o.append(f'<ellipse cx="{fmt(sh[0][0])}" cy="{fmt(sh[0][1])}" rx="22" ry="5" fill="{mut}" opacity=".25">{anim("cx",[fmt(s[0]) for s in sh])}{anim("cy",[fmt(s[1]) for s in sh])}{anim("rx",[fmt(26-14*(s[2]-R)) for s in sh])}</ellipse>')
    # trails of tracked points: last 7 frames
    K=5; dt=T/NF
    tv=[]
    for t in times:
        s=""
        for i in tracked:
            P=[proj(ball_pts(t-k*dt)[i],t) for k in range(K)]
            s+=f"M{fmt(P[0][0])} {fmt(P[0][1])}"+"".join(f"L{fmt(x)} {fmt(y)}" for x,y,_ in P[1:])
        tv.append(s)
    o.append(f'<path d="{tv[0]}" fill="none" stroke="{acc}" stroke-width="1.1" stroke-linejoin="round" stroke-linecap="round" opacity=".55">{anim("d",tv)}</path>')
    # dynamic points: split front/back hemisphere relative to camera for depth
    fv,bv=[],[]
    for t in times:
        P=[proj(p,t) for p in ball_pts(t)]; zc=proj(ball_center(t),t)[2]
        fv.append("".join(f"M{fmt(x)} {fmt(y)}h0" for x,y,z in P if z<=zc))
        bv.append("".join(f"M{fmt(x)} {fmt(y)}h0" for x,y,z in P if z>zc))
    o.append(f'<path d="{bv[0]}" stroke="{acc}" stroke-width="2.2" stroke-linecap="round" opacity=".45">{anim("d",bv)}</path>')
    o.append(f'<path d="{fv[0]}" stroke="{acc2}" stroke-width="2.8" stroke-linecap="round">{anim("d",fv)}</path>')
    o.append('</g></g>')
    # text
    font="-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"
    o.append(f'<g font-family="{font}"><text x="44" y="104" fill="{fg}" font-size="34" font-weight="600" letter-spacing="-.5">Ahmadou Aidara</text>')
    o.append(f'<text x="46" y="136" fill="{mut}" font-size="15">École des Ponts · MVA, ENS Paris-Saclay</text>')
    o.append(f'<text x="46" y="160" fill="{acc}" font-size="15">Generative models · 3D/4D vision</text></g>')
    o.append('</svg>')
    return "".join(o)
out=sys.argv[1]
for th in ("dark","light"):
    open(f"{out}/banner-{th}.svg","w").write(build(th))
