# -*- coding: utf-8 -*-
"""Fig. 2: window roles, same-day replay and paired sensing comparisons.

Reuses the icon set, colours and helpers of draw_fig1.py.
"""
import math, os
import draw_fig1 as f1

f1.out.clear()
A, text, use, arrow = f1.A, f1.text, f1.use, f1.arrow
OL, GRAY, GREEN, DRED, GOLD = f1.OL, f1.GRAY, f1.GREEN, f1.DRED, f1.GOLD
SKY = "#22B2E8"       # scoring windows (Fig. 2 only)
LGREEN = "#BFE5CC"    # setting selection
LGRAY = "#E3E8EF"     # deployment
W, H = 516, 240


def box(x, y, w, h, fill, stroke=OL, sw=0.9, extra=""):
    A('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" fill="%s" stroke="%s" stroke-width="%.2f"%s/>'
      % (x, y, w, h, fill, stroke, sw, extra))


def frame(x0, y0, x1, y1):
    box(x0, y0, x1 - x0, y1 - y0, "#fff", OL, 1.1)


A('<svg xmlns="http://www.w3.org/2000/svg" width="%dpt" height="%dpt" viewBox="0 0 %d %d">' % (W, H, W, H))
A('<defs>%s</defs>' % f1.DEFS)
A('<rect width="%d" height="%d" fill="#fff"/>' % (W, H))

# ================================================================ (a) window roles
frame(4, 8, 252, 116)
text(11, 21, "(a) Window roles in one 4-h block", 9, anchor="start")
use("watch", 24, 46, 26)
arrow(39, 46, 54, 46, GRAY)
BX, BW, BY, BH = 56, 188, 33, 26
segs = [("Adaptation", "35%", 0.35, GREEN, "#fff"),
        ("Selection", "25%", 0.25, LGREEN, "#111"),
        ("Deployment", "40%", 0.40, LGRAY, "#111")]
x = BX
dep_x0 = None
for name, pct, frac, fill, fg in segs:
    w = BW * frac
    box(x, BY, w, BH, fill)
    text(x + w / 2, BY + 11, name, 8.5, fill=fg)
    text(x + w / 2, BY + 21, pct, 8.5, fill=fg)
    if name == "Deployment":
        dep_x0 = x
    x += w
# zoom into the deployment windows
ZX, ZY, ZH, ZW = 62, 80, 15, 39
A('<path d="M%.1f %.1f L%.1f %.1f M%.1f %.1f L%.1f %.1f" stroke="#6B778C" stroke-width="0.8" stroke-dasharray="3 2.5" fill="none"/>'
  % (dep_x0, BY + BH, ZX, ZY, BX + BW, BY + BH, ZX + 4 * ZW, ZY))
for k in range(4):
    sc = k % 2 == 1
    box(ZX + k * ZW, ZY, ZW, ZH, SKY if sc else "#fff")
    text(ZX + k * ZW + ZW / 2, ZY + 10.5, "Scoring" if sc else "Visible", 8.5, fill="#fff" if sc else "#111")
for k in range(3):
    A('<circle cx="%.1f" cy="%.1f" r="1.2" fill="%s"/>' % (ZX + 4 * ZW + 8 + 5 * k, ZY + ZH / 2, OL))
text(ZX + 2 * ZW, 108, "Alternating blocks of 30 windows", 8.5)

# ================================================================ (b) same-day replay
frame(260, 8, 512, 116)
text(267, 21, "(b) Same-day replay on later windows", 9, anchor="start")
TX0, TL = 320, 184.0
hr = TL / 24.0
X11, X12 = TX0 + 11 * hr, TX0 + 12 * hr
rows = [("Early-only", 37, False), ("All-period", 61, True)]
RH = 14
for lab, y, allp in rows:
    text(266, y + 10, lab, 8.5, anchor="start")
    box(TX0, y, TL, RH, "#fff", "#9AA5B5", 0.7)
    box(TX0, y, X11 - TX0, RH, GREEN)
    text((TX0 + X11) / 2, y + 10, "Fitting / selection", 8.5, fill="#fff")
    for b in range(3):
        b0 = TX0 + (12 + 4 * b) * hr
        if allp:
            box(b0, y, 0.6 * 4 * hr, RH, GREEN)
        box(b0 + 0.6 * 4 * hr, y, 0.4 * 4 * hr, RH, SKY)
A('<g color="%s">' % GOLD); use("bolt", 311, 44, 10); A('</g>')
for xx in (X11, X12):
    A('<line x1="%.2f" y1="31" x2="%.2f" y2="84" stroke="%s" stroke-width="0.8" stroke-dasharray="3 2"/>' % (xx, xx, OL))
text(X11 - 2, 31, "11 h", 8, anchor="end", weight="normal")
text(X12 + 2, 31, "12 h", 8, anchor="start", weight="normal")
arrow(TX0, 84, TX0 + TL + 6, 84, OL, width=0.9)
text(TX0, 94, "0 h", 8, anchor="start", weight="normal")
text(TX0 + TL / 2 + 10, 94, "Hours from first retained-class window", 8, weight="normal")
box(288, 101.5, 9, 7.5, SKY)
text(301, 108.5, "Same scoring pool: 149 users, 80,004 windows", 8.5, anchor="start")

# ================================================================ (c) paired sensing
frame(4, 124, 512, 214)
text(11, 137, "(c) Paired sensing comparisons", 9, anchor="start")
A('<g color="%s">' % DRED); use("bolt", 91, 184.5, 10); A('</g>')
A('<g color="%s">' % DRED); use("bolt", 377, 156.5, 10); A('</g>')


def trace(x0, x1, yc, amp, sign, color):
    pts = []
    n = 110
    for i in range(n + 1):
        t = i / n
        v = (math.sin(t * 31 + 0.4) * 0.55 + math.sin(t * 73 + 1.3) * 0.3
             + math.sin(t * 131 + 2.1) * 0.22 + math.sin(t * 11) * 0.35)
        pts.append("%.1f,%.2f" % (x0 + (x1 - x0) * t, yc - sign * amp * v))
    A('<polyline points="%s" fill="none" stroke="%s" stroke-width="1.15" stroke-linejoin="round"/>'
      % (" ".join(pts), color))


# simultaneous wrists
WX0, WX1 = 98, 262
box(160, 146, 40, 52, SKY, SKY, 0.9, ' fill-opacity="0.22"')
use("watch", 24, 159, 22); text(38, 162, "Left wrist", 8.5, anchor="start")
use("watch", 24, 185, 22); text(38, 188, "Right wrist", 8.5, anchor="start")
trace(WX0, WX1, 159, 5.5, 1, GRAY)
trace(WX0, WX1, 185, 5.5, -1, DRED)
text(180, 208, "Same user, label and time window", 8.5)
A('<line x1="276" y1="130" x2="276" y2="208" stroke="#9AA5B5" stroke-width="0.8" stroke-dasharray="3 2.5"/>')

# simulated rotation about the forearm axis
CX, CY, R = 322, 172, 21
A('<circle cx="%d" cy="%d" r="%d" fill="#F4F6F9" stroke="%s" stroke-width="1.6"/>' % (CX, CY, R, OL))
A('<circle cx="%d" cy="%d" r="3.6" fill="#fff" stroke="%s" stroke-width="1.1"/>' % (CX, CY, OL))
A('<circle cx="%d" cy="%d" r="1.2" fill="%s"/>' % (CX, CY, OL))
text(CX, CY + 13, '<tspan font-style="italic">x</tspan>', 8.5)


def body(angle, fill, dash=""):
    A('<g transform="rotate(%.1f %d %d)"><rect x="%.1f" y="%.1f" width="22" height="8.5" rx="2.5" fill="%s" stroke="%s" stroke-width="1.5"%s/>'
      '<rect x="%.1f" y="%.1f" width="12" height="3.2" rx="1" fill="#22B2E8" stroke="%s" stroke-width="0.7"/></g>'
      % (angle, CX, CY, CX - 11, CY - R - 9.2, fill, OL, dash, CX - 6, CY - R - 6.6, OL))


body(0, "#C9D1DC", ' stroke-dasharray="2.5 2"')
body(60, "#4A5568")
RA = R + 15
a0, a1 = math.radians(-82), math.radians(-38)
A('<path d="M%.2f %.2f A%d %d 0 0 1 %.2f %.2f" fill="none" stroke="%s" stroke-width="1.4"/>'
  % (CX + RA * math.cos(a0), CY + RA * math.sin(a0), RA, RA,
     CX + RA * math.cos(a1), CY + RA * math.sin(a1), DRED))
ta = a1 + math.pi / 2
ex, ey = CX + RA * math.cos(a1), CY + RA * math.sin(a1)
tx, ty = ex + 5.5 * math.cos(ta), ey + 5.5 * math.sin(ta)
nx, ny = math.cos(a1) * 2.5, math.sin(a1) * 2.5
A('<polygon points="%.2f,%.2f %.2f,%.2f %.2f,%.2f" fill="%s"/>' % (tx, ty, ex + nx, ey + ny, ex - nx, ey - ny, DRED))
text(CX + (RA + 8) * math.cos(math.radians(-58)), CY + (RA + 8) * math.sin(math.radians(-58)) + 3,
     '<tspan font-style="italic">&#952;</tspan>', 9.5, fill=DRED)
text(CX, 209, "Wrist cross-section", 8, weight="normal")
RX = 385
text(RX, 160, "Rotate recorded sensor axes", 8.5, anchor="start")
text(RX, 172, "Windows and labels stay fixed", 8.5, anchor="start", weight="normal")
text(RX, 184, '<tspan font-style="italic">x</tspan>: forearm axis (dose rotation)', 8.5, anchor="start", weight="normal")

# ================================================================ legend
LY = 229
items = [(GREEN, "Adaptation / fitting"), (LGREEN, "Setting selection"), (LGRAY, "Deployment"),
         (SKY, "Scoring"), ("#fff", "Visible")]
xs = [8, 106, 192, 259, 309]
for (c, s), x0 in zip(items, xs):
    box(x0, LY - 7.5, 10, 8, c)
    text(x0 + 14, LY, s, 8.5, anchor="start")
A('<g color="%s">' % GOLD); use("bolt", 361, LY - 3.5, 10); A('</g>')
text(367, LY, "Time mismatch", 8.5, anchor="start")
A('<g color="%s">' % DRED); use("bolt", 436, LY - 3.5, 10); A('</g>')
text(442, LY, "Sensing change", 8.5, anchor="start")
A('</svg>')

# sensing-change bolt is explained in Fig. 1's legend and in the panel title
here = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "figures", "editable")
os.makedirs(here, exist_ok=True)
with open(os.path.join(here, "figure2-protocol.svg"), "w", encoding="utf-8") as f:
    f.write("\n".join(f1.out))
print("fig2 svg written")
