# -*- coding: utf-8 -*-
"""Fig. 1 sample: IEEE-style system figure with self-drawn flat icons.

All icons are drawn here as vector shapes (no downloaded or generated art),
so there is no third-party licence to clear. Output: SVG, then PDF/PNG via
headless Chrome (see build.py).
"""
import math, os

W, H = 516, 256           # pt; 516 pt = IEEE double-column text width
OL = "#1F2A44"            # icon outline
GRAY = "#4A5568"          # S / global model
BLUE = "#1F6FD0"          # habit / G / activity generation
ORANGE = "#E8731A"        # appearance / S+h / signal generation
PURPLE = "#7B4FB8"        # P
MAGENTA = "#D6247A"       # upload (Fig. 1 only)
GREEN = "#2E9E5B"         # local adaptation
DRED = "#B3261E"          # sensing change
GOLD = "#D99A00"          # time mismatch
FONT = "Times New Roman, Times, serif"

out = []
A = out.append


def text(x, y, s, size=8.5, weight="bold", style="normal", anchor="middle", fill="#111"):
    A('<text x="%.1f" y="%.1f" font-family="%s" font-size="%.1f" font-weight="%s" '
      'font-style="%s" text-anchor="%s" fill="%s">%s</text>'
      % (x, y, FONT, size, weight, style, anchor, fill, s))


def use(name, cx, cy, size):
    A('<use href="#%s" x="%.1f" y="%.1f" width="%.1f" height="%.1f"/>'
      % (name, cx - size / 2, cy - size / 2, size, size))


def arrow(x1, y1, x2, y2, color, dash=None, width=1.3):
    """Line with a filled triangular head drawn explicitly (no markers)."""
    ang = math.atan2(y2 - y1, x2 - x1)
    hl, hw = 5.2, 2.3
    bx, by = x2 - hl * math.cos(ang), y2 - hl * math.sin(ang)
    d = ' stroke-dasharray="%s"' % dash if dash else ""
    A('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="%.2f"%s/>'
      % (x1, y1, bx, by, color, width, d))
    px, py = -math.sin(ang) * hw, math.cos(ang) * hw
    A('<polygon points="%.1f,%.1f %.1f,%.1f %.1f,%.1f" fill="%s"/>'
      % (x2, y2, bx + px, by + py, bx - px, by - py, color))


def pair(x1, y1, x2, y2, off=3.2):
    """Broadcast (down, gray solid) and upload (up, magenta dashed) side by side."""
    ang = math.atan2(y2 - y1, x2 - x1)
    px, py = -math.sin(ang) * off, math.cos(ang) * off
    arrow(x1 + px, y1 + py, x2 + px, y2 + py, GRAY)
    arrow(x2 - px, y2 - py, x1 - px, y1 - py, MAGENTA, dash="4 2.5")


# ---------------------------------------------------------------- icons
def nn_symbol(name, c1, c2, c3, line3=None):
    L1 = [(10, 12), (10, 24), (10, 36)]
    L2 = [(24, 9), (24, 19), (24, 29), (24, 39)]
    L3 = [(38, 17), (38, 31)]
    s = ['<symbol id="%s" viewBox="0 0 48 48">' % name]
    for a in L1:
        for b in L2:
            s.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#7C8798" stroke-width="0.9"/>' % (a + b))
    for a in L2:
        for b in L3:
            s.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="%s" stroke-width="0.9"/>'
                     % (a + b + (line3 or "#7C8798",)))
    for pts, c in ((L1, c1), (L2, c2), (L3, c3)):
        for (x, y) in pts:
            s.append('<circle cx="%d" cy="%d" r="4.2" fill="%s" stroke="%s" stroke-width="1.5"/>' % (x, y, c, OL))
    s.append('</symbol>')
    return "".join(s)


DEFS = """
<symbol id="watch" viewBox="0 0 48 48">
  <path d="M17 2.5h14l2.2 10h-18.4z" fill="#4A5568" stroke="{OL}" stroke-width="2" stroke-linejoin="round"/>
  <path d="M14.8 35.5h18.4l-2.2 10h-14z" fill="#4A5568" stroke="{OL}" stroke-width="2" stroke-linejoin="round"/>
  <rect x="38" y="20.5" width="3.6" height="7" rx="1.2" fill="#4A5568" stroke="{OL}" stroke-width="1.4"/>
  <rect x="9.5" y="10.5" width="29" height="27" rx="7.5" fill="#EAF0F7" stroke="{OL}" stroke-width="2"/>
  <rect x="13.5" y="14.5" width="21" height="19" rx="4.5" fill="#22B2E8" stroke="{OL}" stroke-width="1.4"/>
  <polyline points="15.5,24 19.5,24 21.5,18.5 24.5,29.5 27,21.5 28.8,24 32.5,24" fill="none" stroke="#fff" stroke-width="1.9" stroke-linejoin="round" stroke-linecap="round"/>
</symbol>
<symbol id="server" viewBox="0 0 48 48">
  <g stroke="{OL}" stroke-width="2" stroke-linejoin="round">
    <rect x="6" y="4" width="36" height="12" rx="2.5" fill="#2F86A6"/>
    <rect x="6" y="18" width="36" height="12" rx="2.5" fill="#3E9FBF"/>
    <rect x="6" y="32" width="36" height="12" rx="2.5" fill="#2F86A6"/>
  </g>
  <g fill="#FFD23F" stroke="{OL}" stroke-width="0.9">
    <circle cx="12.5" cy="10" r="2"/><circle cx="12.5" cy="24" r="2"/><circle cx="12.5" cy="38" r="2"/>
  </g>
  <g fill="#8BE28B" stroke="{OL}" stroke-width="0.9">
    <circle cx="18.5" cy="10" r="2"/><circle cx="18.5" cy="24" r="2"/><circle cx="18.5" cy="38" r="2"/>
  </g>
  <g stroke="#D7EEF6" stroke-width="2.2" stroke-linecap="round">
    <line x1="25" y1="10" x2="37" y2="10"/><line x1="25" y1="24" x2="37" y2="24"/><line x1="25" y1="38" x2="37" y2="38"/>
  </g>
</symbol>
<symbol id="db" viewBox="0 0 48 48">
  <path d="M8 11v24c0 3.6 6.3 6.5 14 6.5s14-2.9 14-6.5V11" fill="#58B97A" stroke="{OL}" stroke-width="2"/>
  <path d="M8 19c0 3.6 6.3 6.5 14 6.5s14-2.9 14-6.5M8 27c0 3.6 6.3 6.5 14 6.5s14-2.9 14-6.5" fill="none" stroke="{OL}" stroke-width="1.5"/>
  <ellipse cx="22" cy="11" rx="14" ry="6" fill="#8FDBA8" stroke="{OL}" stroke-width="2"/>
  <path d="M33.5 32v-3.2a4.2 4.2 0 0 1 8.4 0V32" fill="none" stroke="{OL}" stroke-width="2"/>
  <rect x="30.5" y="31.5" width="14.4" height="11.5" rx="2" fill="#FFD23F" stroke="{OL}" stroke-width="1.8"/>
  <circle cx="37.7" cy="37.2" r="1.5" fill="{OL}"/>
</symbol>
<symbol id="bars" viewBox="0 0 48 48">
  <g stroke="{OL}" stroke-width="1.6" stroke-linejoin="round">
    <rect x="7" y="24" width="7.5" height="16" fill="#8DB8F2"/>
    <rect x="16.8" y="10" width="7.5" height="30" fill="{BLUE}"/>
    <rect x="26.6" y="29" width="7.5" height="11" fill="#8DB8F2"/>
    <rect x="36.4" y="18" width="7.5" height="22" fill="{BLUE}"/>
  </g>
  <line x1="3.5" y1="41" x2="46" y2="41" stroke="{OL}" stroke-width="2.2" stroke-linecap="round"/>
</symbol>
<symbol id="sliders" viewBox="0 0 48 48">
  <g stroke="{OL}" stroke-width="2.4" stroke-linecap="round">
    <line x1="5" y1="11" x2="43" y2="11"/><line x1="5" y1="24" x2="43" y2="24"/><line x1="5" y1="37" x2="43" y2="37"/>
  </g>
  <g fill="{ORANGE}" stroke="{OL}" stroke-width="1.8">
    <circle cx="15" cy="11" r="5.2"/><circle cx="32" cy="24" r="5.2"/><circle cx="21" cy="37" r="5.2"/>
  </g>
</symbol>
<symbol id="clock" viewBox="0 0 48 48">
  <circle cx="24" cy="24" r="19.5" fill="#FFF4D2" stroke="{OL}" stroke-width="2.2"/>
  <circle cx="24" cy="24" r="15" fill="#fff" stroke="{OL}" stroke-width="1.1"/>
  <g stroke="{OL}" stroke-width="1.6" stroke-linecap="round">
    <line x1="24" y1="10.5" x2="24" y2="13.5"/><line x1="24" y1="34.5" x2="24" y2="37.5"/>
    <line x1="10.5" y1="24" x2="13.5" y2="24"/><line x1="34.5" y1="24" x2="37.5" y2="24"/>
  </g>
  <polyline points="24,14.5 24,24 31.5,28.5" fill="none" stroke="{OL}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="24" cy="24" r="1.9" fill="{GOLD}" stroke="{OL}" stroke-width="0.8"/>
</symbol>
<symbol id="badge" viewBox="0 0 48 48">
  <path d="M17 2.5l7 8.5 7-8.5" fill="none" stroke="#2F86A6" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round"/>
  <rect x="9.5" y="11" width="29" height="33.5" rx="4" fill="#EAF0F7" stroke="{OL}" stroke-width="2"/>
  <rect x="20" y="8" width="8" height="6" rx="1.5" fill="#4A5568" stroke="{OL}" stroke-width="1.4"/>
  <circle cx="24" cy="23" r="4.3" fill="#6EA8FE" stroke="{OL}" stroke-width="1.5"/>
  <path d="M15.5 34.5c1-5 4.3-6.6 8.5-6.6s7.5 1.6 8.5 6.6z" fill="#6EA8FE" stroke="{OL}" stroke-width="1.5" stroke-linejoin="round"/>
  <line x1="15" y1="39.5" x2="33" y2="39.5" stroke="{OL}" stroke-width="1.7" stroke-linecap="round"/>
</symbol>
<symbol id="chip" viewBox="0 0 48 48">
  <g stroke="{OL}" stroke-width="1.6" stroke-linecap="round">
    <line x1="12" y1="42" x2="12" y2="46"/><line x1="19" y1="42" x2="19" y2="46"/><line x1="26" y1="42" x2="26" y2="46"/>
    <line x1="2" y1="25" x2="6" y2="25"/><line x1="2" y1="32" x2="6" y2="32"/><line x1="2" y1="39" x2="6" y2="39"/>
  </g>
  <rect x="5.5" y="19.5" width="27" height="23" rx="3" fill="#56657F" stroke="{OL}" stroke-width="2"/>
  <rect x="11" y="25" width="16" height="12" rx="1.5" fill="#B9C4D6" stroke="{OL}" stroke-width="1.2"/>
  <g stroke-width="2.3" stroke-linecap="round" fill="none">
    <path d="M19 31H42" stroke="#D83A34"/><path d="M19 31V6" stroke="#2E9E5B"/><path d="M19 31L37 14" stroke="#1F6FD0"/>
  </g>
  <path d="M46 31l-5.5-3v6z" fill="#D83A34"/><path d="M19 2l-3 5.5h6z" fill="#2E9E5B"/><path d="M40.3 10.8l-6 1.6 4.3 4.5z" fill="#1F6FD0"/>
</symbol>
<symbol id="labels" viewBox="0 0 48 48">
  <rect x="5" y="5" width="38" height="38" rx="5.5" fill="#fff" stroke="{OL}" stroke-width="2"/>
  <g stroke="{OL}" stroke-width="1.2">
    <rect x="10" y="10.5" width="28" height="7.4" rx="3.7" fill="#7C8FE0"/>
    <rect x="10" y="20.3" width="28" height="7.4" rx="3.7" fill="#4DB6AC"/>
    <rect x="10" y="30.1" width="28" height="7.4" rx="3.7" fill="#F4B942"/>
  </g>
  <g fill="#fff"><circle cx="14.6" cy="14.2" r="1.7"/><circle cx="14.6" cy="24" r="1.7"/><circle cx="14.6" cy="33.8" r="1.7"/></g>
</symbol>
<symbol id="signal" viewBox="0 0 48 48">
  <rect x="3.5" y="7" width="41" height="34" rx="4.5" fill="#fff" stroke="{OL}" stroke-width="2"/>
  <g fill="none" stroke-width="1.9" stroke-linejoin="round" stroke-linecap="round">
    <polyline points="7,15 11,13 14,18 17,11 20,17 24,14 27,19 30,12 34,16 37,13 41,15" stroke="#D83A34"/>
    <polyline points="7,24 10,26 13,21 17,27 20,22 23,25 27,21 31,27 34,23 38,26 41,24" stroke="#2E9E5B"/>
    <polyline points="7,33 11,35 14,30 18,34 21,31 25,36 28,31 32,34 35,30 38,34 41,33" stroke="#1F6FD0"/>
  </g>
</symbol>
<symbol id="tag" viewBox="0 0 48 48">
  <path d="M5 11.5h23.5L44 24 28.5 36.5H5z" fill="#DCE6F2" stroke="{OL}" stroke-width="2" stroke-linejoin="round"/>
  <polyline points="11.5,24.5 16.5,29.5 25.5,18.5" fill="none" stroke="#2E9E5B" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="34.5" cy="24" r="2.2" fill="#fff" stroke="{OL}" stroke-width="1.3"/>
</symbol>
<symbol id="lock" viewBox="0 0 48 48">
  <path d="M14.5 22v-6.5a9.5 9.5 0 0 1 19 0V22" fill="none" stroke="{OL}" stroke-width="3.4"/>
  <rect x="8.5" y="21" width="31" height="23" rx="4" fill="#FFD23F" stroke="{OL}" stroke-width="2.6"/>
  <circle cx="24" cy="32.5" r="3" fill="{OL}"/>
</symbol>
<symbol id="bolt" viewBox="0 0 48 48">
  <path d="M28 3L9 27h11l-3 18 21-26H26z" fill="currentColor" stroke="{OL}" stroke-width="2.2" stroke-linejoin="round"/>
</symbol>
""".replace("{OL}", OL).replace("{BLUE}", BLUE).replace("{ORANGE}", ORANGE).replace("{GOLD}", GOLD)

DEFS += nn_symbol("nnS", "#C9D1DC", "#8E9AAD", "#5E6B80")
DEFS += nn_symbol("nnP", "#C9D1DC", "#8E9AAD", "#A77BE0", line3=PURPLE)

A('<svg xmlns="http://www.w3.org/2000/svg" width="%dpt" height="%dpt" viewBox="0 0 %d %d">' % (W, H, W, H))
A('<defs>%s</defs>' % DEFS)
A('<rect width="%d" height="%d" fill="#fff"/>' % (W, H))

# ================================================================ panel (a)
FX0, FY0, FX1, FY1 = 4, 10, 328, 196
A('<rect x="%d" y="%d" width="%d" height="%d" fill="#fff" stroke="%s" stroke-width="1.1"/>'
  % (FX0, FY0, FX1 - FX0, FY1 - FY0, OL))

# --- federation
SX = 88
text(SX, 23, "Federated Server", 9)
use("server", SX, 49, 42)
use("nnS", 46, 49, 26)

devs = [(26, "Device 1"), (64, "Device 2"), (112, "Device <tspan font-style=\"italic\">N</tspan>")]
DY = 121
for (dx, lab), sx in zip(devs, (74, 85, 97)):
    pair(sx, 73, dx + (4 if dx < SX else -2), DY - 16)
    use("watch", dx, DY, 30)
    text(dx, DY + 26, lab, 8.5)
for k in (-5, 0, 5):
    A('<circle cx="%.1f" cy="%d" r="1.2" fill="%s"/>' % (88 + k, DY, OL))
# new user: broadcast only
NX = 150
arrow(106, 68, NX - 4, DY - 16, GRAY)
use("watch", NX, DY, 30)
text(NX, DY + 26, "New user", 8.5)
text(NX, DY + 36, "(held out)", 8, weight="normal")
# bracket for training clients
A('<path d="M10 %d v4 H128 v-4" fill="none" stroke="%s" stroke-width="0.9"/>' % (DY + 31, OL))
text(69, DY + 45, "Training clients", 8.5)
# privacy note
use("lock", 30, 183, 11)
text(39, 186, "Raw recordings stay on device", 8, weight="normal", style="italic", anchor="start", fill="#333")

# --- local candidates
BX0, BY0, BX1, BY1 = 172, 18, 323, 190
A('<rect x="%d" y="%d" width="%d" height="%d" rx="6" fill="#FAFBFD" stroke="%s" stroke-width="1" stroke-dasharray="4 3"/>'
  % (BX0, BY0, BX1 - BX0, BY1 - BY0, "#6B778C"))
text((BX0 + BX1) / 2 + 8, 31, "Local candidates", 9)

rows = [(52, "S", GRAY, "Global"),
        (90, "G", BLUE, "Prior-corrected"),
        (128, "S+h", ORANGE, "Linear correction"),
        (166, "P", PURPLE, "Personal head")]
NNX, BDX, TX = 247, 221, 264
for y, lab, col, desc in rows:
    use("nnP" if lab == "P" else "nnS", NNX, y, 24)
    text(TX, y - 1, lab, 10.5, style="italic", anchor="start", fill=col)
    text(TX, y + 9, desc, 8, weight="normal", anchor="start")
use("bars", BDX, 90, 15)
use("sliders", BDX, 128, 15)
for y in (90, 128):
    text(232.5, y + 3, "+", 9.5, fill=OL)
# global model enters from the server
arrow(111, 52, NNX - 14, 52, GRAY)
# local data feeds G, S+h, P
DBX, DBY = 188, 128
use("db", DBX, DBY, 20)
text(DBX, 106, "Local", 8.5)
text(DBX, 115, "data", 8.5)
arrow(DBX + 9, DBY - 8, BDX - 9, 95, GREEN)
arrow(DBX + 11, DBY, BDX - 9, 128, GREEN)
arrow(DBX + 9, DBY + 8, NNX - 13, 164, GREEN)

# --- legend (a)
LY = (210, 222, 234)
leg_l = [(GRAY, None, "Global model broadcast"),
         (MAGENTA, "4 2.5", "Updates + statistics upload"),
         (GREEN, None, "Local adaptation")]
for y, (c, d, s) in zip(LY, leg_l):
    arrow(8, y - 3, 36, y - 3, c, dash=d)
    text(42, y, s, 8.5, anchor="start")
leg_r = [("nnS", "Global model <tspan font-style=\"italic\">S</tspan>"),
         ("bars", "Class-count offset <tspan font-style=\"italic\">a</tspan>"),
         ("sliders", "Linear correction <tspan font-style=\"italic\">h</tspan>")]
for y, (ic, s) in zip(LY, leg_r):
    use(ic, 180, y - 3, 12)
    text(192, y, s, 8.5, anchor="start")
text((FX0 + FX1) / 2, 251, "(a)", 9, weight="normal")

# ================================================================ panel (b)
GX0, GX1 = 338, 512
A('<rect x="%d" y="%d" width="%d" height="%d" fill="#fff" stroke="%s" stroke-width="1.1"/>'
  % (GX0, FY0, GX1 - GX0, FY1 - FY0, OL))
IS = 30
U, D = (392, 47), (462, 47)
Y, X, P = (372, 106), (430, 106), (485, 106)
Hn = (404, 163)


def node_label(x, y, name, sym, size=8.5):
    text(x, y, '%s <tspan font-style="italic">%s</tspan>' % (name, sym), size)


use("badge", U[0], U[1], IS); node_label(U[0], 25, "User", "U")
use("chip", D[0], D[1], IS); node_label(D[0], 25, "Sensing setup", "D")
use("labels", Y[0], Y[1], IS)
text(GX0 + 5, Y[1] + 26, 'Activity <tspan font-style="italic">Y</tspan>', 8.5, anchor="start")
use("signal", X[0], X[1], IS)
text(X[0] - 11, X[1] + 26, 'Signal <tspan font-style="italic">X</tspan>', 8.5, anchor="start")
use("tag", P[0], P[1], IS)
text(P[0], P[1] + 26, 'Prediction <tspan font-style="italic">&#374;</tspan>', 8.5)
use("clock", Hn[0], Hn[1], IS); node_label(Hn[0], Hn[1] + 26, "Hour", "H")

# activity generation (blue)
arrow(U[0] - 6, U[1] + 17, Y[0] + 5, Y[1] - 17, BLUE, width=1.5)
arrow(Hn[0] - 6, Hn[1] - 17, Y[0] + 18, Y[1] + 8, BLUE, width=1.5)
# signal generation (orange)
arrow(Y[0] + 17, Y[1] - 2, X[0] - 17, X[1] - 2, ORANGE, width=1.5)
arrow(U[0] + 8, U[1] + 17, X[0] - 9, X[1] - 17, ORANGE, width=1.5)
arrow(D[0] - 7, D[1] + 17, X[0] + 8, X[1] - 17, ORANGE, width=1.5)
arrow(Hn[0] + 4, Hn[1] - 17, X[0] - 18, X[1] + 8, ORANGE, dash="4 2.5", width=1.5)
# frozen model
arrow(X[0] + 17, X[1], P[0] - 17, P[1], GRAY, width=1.5)

# where the deployment comparisons act
A('<g color="%s">' % DRED); use("bolt", D[0] + 21, D[1] - 3, 13); A('</g>')
A('<g color="%s">' % GOLD); use("bolt", Hn[0] + 21, Hn[1] - 3, 13); A('</g>')

# --- legend (b)
arrow(GX0, LY[0] - 3, GX0 + 26, LY[0] - 3, BLUE, width=1.5)
text(GX0 + 32, LY[0], "Activity generation (habit)", 8.5, anchor="start")
arrow(GX0, LY[1] - 3, GX0 + 26, LY[1] - 3, ORANGE, width=1.5)
text(GX0 + 32, LY[1], "Signal generation (appearance)", 8.5, anchor="start")
A('<g color="%s">' % DRED); use("bolt", GX0 + 6, LY[2] - 3, 11); A('</g>')
text(GX0 + 14, LY[2], "Sensing change", 8.5, anchor="start")
A('<g color="%s">' % GOLD); use("bolt", GX0 + 88, LY[2] - 3, 11); A('</g>')
text(GX0 + 96, LY[2], "Time mismatch", 8.5, anchor="start")
text((GX0 + GX1) / 2, 251, "(b)", 9, weight="normal")

A('</svg>')

here = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "figures", "editable")
os.makedirs(here, exist_ok=True)
with open(os.path.join(here, "figure1-system.svg"), "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("svg written")
