import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from pathlib import Path

R, O, G, K, B, P, T, M = "#d62828", "#e8590c", "#2b9348", "#1d2433", "#1d64d8", "#8e2bbf", "#0b8a80", "#c2410c"
fig, ax = plt.subplots(figsize=(17, 11), dpi=130)
ax.set_xlim(0, 170); ax.set_ylim(0, 112); ax.axis("off")

def txt(x, y, s, ha="center", c="k", fs=11):
    ax.text(x, y, s, ha=ha, va="center", color=c, fontsize=fs, weight="bold", zorder=6)
def box(x, y, w, h, fc):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec="k", lw=1.5, zorder=3))
def dot(x, y, c):
    ax.add_patch(Circle((x, y), 0.9, fc=c, ec="k", zorder=5))
def wire(pts, c, lw=2.8):
    ax.plot(*zip(*pts), color=c, lw=lw, zorder=2); dot(*pts[0], c); dot(*pts[-1], c)
def tag(x, y, s):
    c = {"5V": O, "3V3": G, "GND": K}[s]
    ax.text(x, y, s, ha="center", va="center", color="w", fontsize=9, weight="bold", zorder=7,
            bbox=dict(boxstyle="round,pad=0.3", fc=c, ec=c))

txt(85, 108, "XE DÒ LINE + TRÁNH VẬT CẢN: ESP32 + L298N", fs=19)

# ESP32
box(60, 14, 28, 70, "#15181f"); txt(74, 80, "ESP32", c="w", fs=14)
esp_r = {"VIN": 72, "GND": 66, "D25": 58, "D26": 52, "D27": 46, "D33": 40, "D32": 34, "D14": 28}
for n, y in esp_r.items():
    txt(86, y, n, "right", "w")
esp_l = {"3V3": 72, "GND": 66, "D4": 56, "D13": 40, "RX2 (16)": 28, "VN (39)": 20}
for n, y in esp_l.items():
    txt(62, y, n, "left", "w")

# L298N
box(118, 20, 30, 62, "#f4a6a6"); txt(133, 78, "L298N", fs=14)
pins = [("ENA", "D25", 58), ("IN1", "D26", 52), ("IN2", "D27", 46), ("IN3", "D33", 40), ("IN4", "D32", 34), ("ENB", "D14", 28)]
for name, e, y in pins:
    txt(120, y, name, "left")
    wire([(88, y), (118, y)], B)
# power on L298N
txt(120, 72, "5V", "left"); wire([(88, 72), (118, 72)], O)
txt(120, 66, "GND", "left"); wire([(88, 66), (118, 66)], K)
txt(103, 74, "5V → VIN", c=O)
# battery
box(96, 92, 26, 10, "#fff3b0"); txt(109, 97, "PIN 2×18650", fs=11)
box(130, 92, 18, 10, "#d9d9d9"); txt(139, 97, "CÔNG TẮC", fs=10)
wire([(122, 99), (130, 99)], R, 3.5)
wire([(148, 99), (154, 99), (154, 86), (137, 86), (137, 82)], R, 3.5); txt(156, 92, "đỏ → 12V", "left", R)
txt(141, 80.5, "12V", "left", R, 9)
wire([(96, 94), (92, 94), (92, 66), (100, 66)], K, 3.5); txt(91, 90, "đen → GND", "right", K)
# motors
for name, y1, y2, o1, o2 in (("MOTOR\nTRÁI", 66, 56, "OUT1", "OUT2"), ("MOTOR\nPHẢI", 44, 34, "OUT3", "OUT4")):
    box(158, y2 - 2, 11, 14, "#ffd43b"); txt(163.5, (y1 + y2) / 2, name, fs=10)
    for y, o in ((y1, o1), (y2, o2)):
        txt(146, y, o, "right"); wire([(148, y), (158, y)], M)

# KY-033
for y, name, pin_y in ((50, "KY-033 TRÁI", 56), (34, "KY-033 PHẢI", 40)):
    box(14, y, 24, 11, "#b2f2e5"); txt(26, y + 5.5, name)
    wire([(38, pin_y), (60, pin_y)], T); txt(40, pin_y + 2, "OUT", "left", fs=9)
    tag(8, y + 8, "3V3"); tag(8, y + 3, "GND")
tag(52, 72, "3V3"); wire([(55, 72), (60, 72)], G); tag(52, 66, "GND"); wire([(55, 66), (60, 66)], K)
# HC-SR04 + divider
box(8, 6, 28, 18, "#d0ebff"); txt(22, 9, "HC-SR04 (trước)")
txt(34, 21, "TRIG", "right", fs=9); txt(34, 14, "ECHO", "right", fs=9)
wire([(36, 21), (46, 21), (46, 28), (60, 28)], "#5b3fd1")
wire([(36, 14), (52, 14), (52, 20), (60, 20)], P)
box(40, 12.4, 7, 3.2, "#ffe066"); txt(43.5, 14, "1k", fs=9)
box(50.3, 6, 3.4, 5.5, "#ffe066"); txt(52, 8.8, "2k", fs=8)
wire([(52, 14), (52, 11.5)], P); wire([(52, 6), (52, 3.5)], K); tag(52, 2, "GND")
tag(8, 27, "5V"); tag(17, 27, "GND")

notes = ["Ô cùng tên nối chung nhau.", "5V lấy từ cọc 5V của L298N (giữ jumper 5V-EN).",
         "THÁO 2 jumper ở ENA và ENB.", "Cắm USB nạp code: rút dây 5V → VIN."]
for i, n in enumerate(notes):
    txt(96, 14 - i * 4, "• " + n, "left", fs=10.5)
fig.savefig(Path(__file__).with_name("so_do_L298N.png"), bbox_inches="tight", facecolor="white")
