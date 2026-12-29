# -*- coding: utf-8 -*-
"""
Stage 2 dataset builder for the ControlNet-Canny course project.
Draws 12 original industrial-part line sketches with OpenCV, then builds
Canny edge maps, Metadata.csv, preview sheets and a stats file.

Run:
    python make_dataset.py
"""
import csv
import hashlib
import json
import math
import os
from datetime import datetime

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

ROOT = os.path.dirname(os.path.abspath(__file__))
DS = os.path.join(ROOT, "Industrial_Sketch_Dataset")
S = 512
SS = 2
CANNY_LOW, CANNY_HIGH = 50, 150

NEG_PROMPT = "blurry, low quality, deformed, extra parts, text, watermark"


class Canvas:
    def __init__(self):
        self.size = S * SS
        self.img = np.full((self.size, self.size), 255, np.uint8)

    def _p(self, p):
        return (int(round(p[0] * SS)), int(round(p[1] * SS)))

    def _t(self, t):
        return max(1, int(round(t * SS)))

    def line(self, p1, p2, val=0, t=1.8):
        cv2.line(self.img, self._p(p1), self._p(p2), val, self._t(t), cv2.LINE_AA)

    def poly(self, pts, fill=None, outline=0, t=2.4, closed=True):
        arr = np.array([self._p(p) for p in pts], np.int32)
        if fill is not None:
            cv2.fillPoly(self.img, [arr], fill, lineType=cv2.LINE_AA)
        if outline is not None:
            cv2.polylines(self.img, [arr], closed, outline, self._t(t), cv2.LINE_AA)

    def rect_fill(self, x0, y0, x1, y1, val=255):
        cv2.rectangle(self.img, self._p((x0, y0)), self._p((x1, y1)), val, -1, cv2.LINE_AA)

    def rect(self, x0, y0, x1, y1, fill=None, outline=0, t=2.0):
        if fill is not None:
            self.rect_fill(x0, y0, x1, y1, fill)
        if outline is not None:
            self.poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], fill=None, outline=outline, t=t)

    def circle(self, c, r, fill=None, outline=0, t=2.2):
        if fill is not None:
            cv2.circle(self.img, self._p(c), int(round(r * SS)), fill, -1, cv2.LINE_AA)
        if outline is not None:
            cv2.circle(self.img, self._p(c), int(round(r * SS)), outline, self._t(t), cv2.LINE_AA)

    def ellipse(self, c, rx, ry, start=0, end=360, fill=None, outline=0, t=2.2):
        if fill is not None:
            cv2.ellipse(self.img, self._p(c), (int(round(rx * SS)), int(round(ry * SS))),
                        0, 0, 360, fill, -1, cv2.LINE_AA)
        if outline is not None:
            cv2.ellipse(self.img, self._p(c), (int(round(rx * SS)), int(round(ry * SS))),
                        0, start, end, outline, self._t(t), cv2.LINE_AA)

    def round_rect(self, x0, y0, x1, y1, r, fill=None, outline=0, t=2.0, n=14):
        pts = []
        corners = [(x1 - r, y0 + r, -90, 0), (x1 - r, y1 - r, 0, 90),
                   (x0 + r, y1 - r, 90, 180), (x0 + r, y0 + r, 180, 270)]
        for cx, cy, a0, a1 in corners:
            for i in range(n + 1):
                a = math.radians(a0 + (a1 - a0) * i / n)
                pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        if fill is not None:
            cv2.fillPoly(self.img, [np.array([self._p(p) for p in pts], np.int32)], fill,
                         lineType=cv2.LINE_AA)
        if outline is not None:
            cv2.polylines(self.img, [np.array([self._p(p) for p in pts], np.int32)],
                          True, outline, self._t(t), cv2.LINE_AA)

    def gear(self, cx, cy, r_out, r_root, n, phase=0.0, t=2.4):
        pts = []
        step = 2 * math.pi / n
        for i in range(n):
            a = phase + i * step
            for frac, r in ((0.0, r_root), (0.14, r_out), (0.36, r_out), (0.50, r_root)):
                ang = a + frac * step
                pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
        self.poly(pts, fill=None, outline=0, t=t)


def mirror(pts):
    return [(S - x, y) for x, y in pts]


# ---------------------------------------------------------------------------
# Simple category
# ---------------------------------------------------------------------------

def draw_001():
    """Hollow cylinder, isometric-like view."""
    c = Canvas()
    cx, cy_top, cy_bot = 256, 160, 392
    rx, ry = 100, 38
    c.ellipse((cx, cy_top), rx, ry, outline=0, t=2.8)
    c.ellipse((cx, cy_top), 58, 22, outline=0, t=1.5)
    c.ellipse((cx, cy_top), 52, 19, outline=0, t=2.4)
    c.line((cx - rx, cy_top), (cx - rx, cy_bot), t=2.8)
    c.line((cx + rx, cy_top), (cx + rx, cy_bot), t=2.8)
    c.ellipse((cx, cy_bot), rx, ry, start=0, end=180, outline=0, t=2.8)
    return c


def draw_002():
    """Spur gear, front view."""
    c = Canvas()
    cx, cy = 256, 256
    c.gear(cx, cy, 176, 148, 20, phase=math.radians(9), t=2.8)
    c.circle((cx, cy), 80, outline=0, t=2.4)
    c.circle((cx, cy), 40, outline=0, t=1.4)
    c.circle((cx, cy), 34, outline=0, t=2.2)
    for k in range(6):
        a = math.radians(60 * k + 30)
        c.circle((cx + 112 * math.cos(a), cy + 112 * math.sin(a)), 18, outline=0, t=2.0)
    return c


def draw_003():
    """Hex-head bolt with threaded shank."""
    c = Canvas()
    head = [(198, 48), (314, 48), (330, 64), (330, 118), (314, 134), (198, 134),
            (182, 118), (182, 64)]
    c.poly(head, fill=255, outline=0, t=2.8)
    c.line((218, 48), (218, 134), t=1.6)
    c.line((294, 48), (294, 134), t=1.6)
    c.line((218, 134), (218, 398), t=2.8)
    c.line((294, 134), (294, 398), t=2.8)
    c.line((218, 238), (294, 238), t=1.8)
    y = 246
    while y <= 388:
        c.line((218, y), (294, y + 7), t=1.4)
        y += 10
    c.line((218, 398), (232, 416), t=2.6)
    c.line((294, 398), (280, 416), t=2.6)
    c.line((232, 416), (280, 416), t=2.6)
    return c


def draw_004():
    """Deep-groove ball bearing, front view."""
    c = Canvas()
    cx, cy = 256, 256
    for r, t in ((196, 2.8), (188, 2.2), (128, 2.8), (80, 2.8), (52, 1.4), (44, 2.2)):
        c.circle((cx, cy), r, outline=0, t=t)
    for k in range(10):
        a = math.radians(36 * k + 18)
        c.circle((cx + 104 * math.cos(a), cy + 104 * math.sin(a)), 21, outline=0, t=2.2)
    return c


# ---------------------------------------------------------------------------
# Medium category
# ---------------------------------------------------------------------------

def draw_005():
    """L-shaped mounting bracket with gusset, holes and a slot."""
    c = Canvas()
    outer = [(96, 70), (200, 70), (200, 220), (330, 340), (438, 340),
             (438, 400), (96, 400)]
    c.poly(outer, fill=255, outline=0, t=3.0)
    c.circle((148, 120), 16, outline=0, t=2.2)
    c.circle((148, 180), 16, outline=0, t=2.2)
    c.round_rect(228, 358, 312, 382, 12, fill=255, outline=0, t=2.2)
    c.circle((360, 370), 13, outline=0, t=2.2)
    c.circle((404, 370), 13, outline=0, t=2.2)
    c.circle((240, 310), 16, outline=0, t=2.2)
    return c


def draw_006():
    """Flange shaft coupling with spacer and through bolts, side view."""
    c = Canvas()
    # shafts
    c.poly([(20, 226), (105, 226), (105, 286), (20, 286)], fill=255, outline=0, t=2.8)
    c.poly([(407, 226), (492, 226), (492, 286), (407, 286)], fill=255, outline=0, t=2.8)
    # flanges
    c.poly([(105, 148), (150, 140), (150, 372), (105, 364)], fill=255, outline=0, t=2.8)
    c.poly([(362, 140), (407, 148), (407, 364), (362, 372)], fill=255, outline=0, t=2.8)
    # spacer
    c.poly([(150, 196), (362, 196), (362, 316), (150, 316)], fill=255, outline=0, t=2.6)
    c.line((150, 196), (150, 316), t=2.6)
    c.line((362, 196), (362, 316), t=2.6)
    # central plug
    c.circle((256, 256), 22, outline=0, t=2.0)
    c.circle((256, 256), 10, outline=0, t=1.8)
    # top and bottom through bolts
    for yc in (169, 343):
        c.line((150, yc - 9), (362, yc - 9), t=2.2)
        c.line((150, yc + 9), (362, yc + 9), t=2.2)
        c.line((150, yc - 9), (150, yc + 9), t=2.2)
        c.line((362, yc - 9), (362, yc + 9), t=2.2)
        c.poly([(85, yc - 14), (95, yc - 18), (105, yc - 14),
                (105, yc + 14), (95, yc + 18), (85, yc + 14)], fill=255, outline=0, t=2.2)
        c.poly([(407, yc - 14), (417, yc - 18), (427, yc - 14),
                (427, yc + 14), (417, yc + 18), (407, yc + 14)], fill=255, outline=0, t=2.2)
    return c


def draw_007():
    """Ball valve with lever handle and flanged pipe ends."""
    c = Canvas()
    # pipes and flanges
    c.poly([(20, 275), (70, 275), (70, 325), (20, 325)], fill=255, outline=0, t=2.8)
    c.poly([(442, 275), (492, 275), (492, 325), (442, 325)], fill=255, outline=0, t=2.8)
    c.rect(70, 235, 95, 365, fill=255, outline=0, t=2.8)
    c.rect(417, 235, 442, 365, fill=255, outline=0, t=2.8)
    for yc in (251, 349):
        c.rect(58, yc - 7, 70, yc + 7, fill=255, outline=0, t=1.8)
        c.rect(442, yc - 7, 454, yc + 7, fill=255, outline=0, t=1.8)
    # body
    cx, cy, r = 256, 300, 80
    c.circle((cx, cy), r, fill=255, outline=0, t=3.0)
    # erase body arcs under the necks, then draw neck lines
    c.rect_fill(95, 270, 182, 330, 255)
    c.rect_fill(330, 270, 417, 330, 255)
    yl = math.degrees(math.asin(30 / r))  # not used directly
    dx = math.sqrt(r * r - 30 * 30)
    xl, xr = cx - dx, cx + dx
    c.line((95, 270), (xl, 270), t=2.8)
    c.line((95, 330), (xl, 330), t=2.8)
    c.line((xr, 270), (417, 270), t=2.8)
    c.line((xr, 330), (417, 330), t=2.8)
    # body split seam
    c.line((256, 222), (256, 366), t=1.6)
    # bonnet (white fill erases the top arc)
    c.rect_fill(236, 140, 276, 224, 255)
    c.line((236, 140), (236, 222.5), t=2.6)
    c.line((276, 140), (276, 222.5), t=2.6)
    c.line((236, 140), (276, 140), t=2.6)
    # bonnet collar
    c.rect(224, 128, 288, 148, fill=255, outline=0, t=2.2)
    # stem (white fill erases collar top where it passes)
    c.rect(250, 108, 262, 136, fill=255, outline=0, t=1.8)
    c.line((250, 118), (250, 136), t=1.8)
    c.line((262, 118), (262, 136), t=1.8)
    # lever handle
    c.round_rect(256, 94, 440, 116, 11, fill=255, outline=0, t=2.6)
    c.circle((256, 105), 18, fill=255, outline=0, t=2.4)
    c.circle((256, 105), 7, outline=0, t=1.6)
    c.circle((420, 105), 6, fill=255, outline=0, t=1.6)
    return c


def draw_008():
    """Electric motor housing with cooling fins, terminal box, feet and shaft."""
    c = Canvas()
    # feet (behind body)
    c.poly([(160, 340), (140, 402), (236, 402), (220, 340)], fill=255, outline=0, t=2.4)
    c.poly([(292, 340), (282, 402), (372, 402), (352, 340)], fill=255, outline=0, t=2.4)
    c.circle((188, 380), 9, outline=0, t=1.6)
    c.circle((324, 380), 9, outline=0, t=1.6)
    # main silhouette with end bells
    c.round_rect(100, 180, 430, 340, 35, fill=255, outline=0, t=3.0)
    c.line((134, 182), (134, 338), t=1.6)
    c.line((396, 182), (396, 338), t=1.6)
    # cooling fins
    for y in (204, 224, 244, 264, 284, 304, 324):
        c.line((142, y), (388, y), t=1.4)
    # terminal box on top
    c.rect_fill(214, 140, 302, 184, 255)
    c.line((214, 140), (214, 180), t=2.2)
    c.line((302, 140), (302, 180), t=2.2)
    c.line((214, 140), (302, 140), t=2.2)
    c.circle((258, 160), 10, outline=0, t=1.4)
    # shaft collar + shaft on right
    c.round_rect(424, 236, 450, 284, 6, fill=255, outline=0, t=2.2)
    c.rect(450, 248, 496, 272, fill=255, outline=0, t=2.4)
    # keyway on shaft
    c.line((462, 248), (462, 256), t=1.6)
    c.line((462, 256), (488, 256), t=1.6)
    c.line((488, 256), (488, 248), t=1.6)
    return c


# ---------------------------------------------------------------------------
# Complex category
# ---------------------------------------------------------------------------

def draw_009():
    """Two-finger pneumatic robot gripper with mounting flange."""
    c = Canvas()
    left = [(206, 190), (176, 270), (160, 340), (160, 392), (240, 392),
            (240, 310), (232, 250), (236, 190)]
    right = mirror(left)
    c.poly(left, fill=255, outline=0, t=2.8)
    c.poly(right, fill=255, outline=0, t=2.8)
    # pivot holes
    for p in ((196, 290), (316, 290)):
        c.circle(p, 13, outline=0, t=1.8)
        c.circle(p, 5, outline=0, t=1.4)
    for p in ((214, 232), (298, 232)):
        c.circle(p, 8, outline=0, t=1.6)
        c.circle(p, 3, outline=0, t=1.2)
    # serrated grip pads
    for y0 in (316, 330, 344, 358, 372):
        c.poly([(240, y0), (240, y0 + 8), (247, y0 + 4)], fill=0, outline=0, t=1.0)
        c.poly([(272, y0), (272, y0 + 8), (265, y0 + 4)], fill=0, outline=0, t=1.0)
    # bolted jaw inserts (adds structural detail to the fingers)
    for x0, x1 in ((160, 240), (272, 352)):
        c.line((x0, 372), (x1, 372), t=1.4)
    for p in ((180, 382), (215, 382), (332, 382), (297, 382)):
        c.circle(p, 3, outline=0, t=1.2)
    # body
    c.round_rect(188, 96, 324, 220, 24, fill=255, outline=0, t=3.0)
    c.round_rect(230, 122, 282, 198, 12, outline=0, t=2.0)
    # piston inside the body slot
    c.round_rect(240, 134, 272, 176, 6, fill=255, outline=0, t=1.8)
    c.line((250, 176), (250, 198), t=1.6)
    c.line((262, 176), (262, 198), t=1.6)
    c.circle((204, 150), 10, outline=0, t=1.8)
    c.circle((204, 150), 5, outline=0, t=1.4)
    c.circle((308, 150), 10, outline=0, t=1.8)
    c.circle((308, 150), 5, outline=0, t=1.4)
    for p in ((204, 112), (308, 112), (204, 198), (308, 198)):
        c.circle(p, 5, outline=0, t=1.5)
    # mounting flange
    c.circle((256, 62), 44, fill=255, outline=0, t=3.0)
    c.circle((256, 62), 13, fill=255, outline=0, t=2.2)
    for k in range(6):
        a = math.radians(60 * k)
        c.circle((256 + 31 * math.cos(a), 62 + 31 * math.sin(a)), 6,
                 fill=255, outline=0, t=1.6)
    return c


def draw_010():
    """Gear pump body with two meshing gears and two port flanges."""
    c = Canvas()
    # feet
    c.poly([(120, 452), (225, 452), (245, 500), (100, 500)], fill=255, outline=0, t=2.6)
    c.poly([(287, 452), (392, 452), (412, 500), (267, 500)], fill=255, outline=0, t=2.6)
    c.circle((172, 478), 9, outline=0, t=1.8)
    c.circle((340, 478), 9, outline=0, t=1.8)
    # housing
    c.round_rect(42, 90, 470, 452, 36, fill=255, outline=0, t=3.0)
    c.round_rect(68, 116, 444, 428, 24, outline=0, t=2.4)
    # port flanges
    for pc in ((150, 62), (362, 62)):
        c.circle(pc, 38, fill=255, outline=0, t=2.8)
        c.circle(pc, 23, outline=0, t=2.0)
        for k in range(4):
            a = math.radians(45 + 90 * k)
            c.circle((pc[0] + 30 * math.cos(a), pc[1] + 30 * math.sin(a)), 5,
                     fill=255, outline=0, t=1.5)
    # figure-eight chamber outline (union of two circles)
    c.ellipse((192, 300), 70, 70, start=23.85, end=336.15, outline=0, t=2.4)
    c.ellipse((320, 300), 70, 70, start=203.85, end=516.15, outline=0, t=2.4)
    # gears (meshing: 18 teeth, right gear phase half a pitch)
    for gx, gy, phase in ((192, 300, 0.0), (320, 300, math.radians(10))):
        c.gear(gx, gy, 64, 52, 18, phase=phase, t=2.4)
        c.circle((gx, gy), 22, outline=0, t=2.0)
        c.circle((gx, gy), 12, outline=0, t=1.4)
        c.circle((gx, gy), 8, outline=0, t=1.8)
        for k in range(3):
            a = math.radians(90 + 120 * k)
            c.circle((gx + 38 * math.cos(a), gy + 38 * math.sin(a)), 8, outline=0, t=1.6)
    # housing bolts
    for p in ((256, 103), (160, 439), (256, 439), (352, 439), (55, 270), (457, 270)):
        c.circle(p, 6, outline=0, t=1.8)
    for p in ((62, 106), (450, 106), (62, 436), (450, 436)):
        c.circle(p, 5, outline=0, t=1.6)
    return c


def draw_011():
    """Multi-stage gearbox assembly (front/top view with cover removed)."""
    c = Canvas()
    c.round_rect(40, 80, 480, 450, 40, fill=255, outline=0, t=3.0)
    c.round_rect(62, 102, 458, 428, 28, outline=0, t=2.4)
    # gears: G1 left, G2 right, G3 above G2
    # G1
    c.gear(160, 310, 78, 64, 24, phase=0.0, t=2.6)
    c.circle((160, 310), 30, outline=0, t=2.2)
    c.circle((160, 310), 12, outline=0, t=2.0)
    for k in range(4):
        a = math.radians(45 + 90 * k)
        c.circle((160 + 48 * math.cos(a), 310 + 48 * math.sin(a)), 11, outline=0, t=1.8)
    # G2
    c.gear(308, 310, 70, 57, 22, phase=math.radians(180 / 22), t=2.6)
    c.circle((308, 310), 26, outline=0, t=2.2)
    c.circle((308, 310), 10, outline=0, t=2.0)
    for k in range(3):
        a = math.radians(90 + 120 * k)
        c.circle((308 + 43 * math.cos(a), 310 + 43 * math.sin(a)), 10, outline=0, t=1.8)
    # G3
    c.gear(308, 190, 50, 40, 16, phase=math.radians(101.25), t=2.4)
    c.circle((308, 190), 20, outline=0, t=2.0)
    c.circle((308, 190), 8, outline=0, t=1.8)
    # oil plug
    c.circle((420, 130), 11, outline=0, t=2.0)
    c.circle((420, 130), 5, outline=0, t=1.6)
    # nameplate with rivets
    c.round_rect(384, 392, 446, 420, 3, outline=0, t=1.6)
    c.circle((392, 406), 3, outline=0, t=1.2)
    c.circle((438, 406), 3, outline=0, t=1.2)
    # rim bolts
    for p in ((150, 91), (256, 91), (362, 91), (150, 439), (256, 439), (362, 439),
              (51, 265), (469, 265)):
        c.circle(p, 6, outline=0, t=1.8)
    return c


def draw_012():
    """Industrial control cabinet enclosure, front view."""
    c = Canvas()
    # body
    c.round_rect(46, 60, 466, 470, 8, fill=255, outline=0, t=3.0)
    # plinth
    c.round_rect(32, 470, 480, 494, 5, fill=255, outline=0, t=2.4)
    # feet
    c.rect(76, 494, 146, 504, fill=255, outline=0, t=2.0)
    c.rect(366, 494, 436, 504, fill=255, outline=0, t=2.0)
    # roof
    c.round_rect(36, 24, 476, 62, 10, fill=255, outline=0, t=2.8)
    # roof cooler
    c.round_rect(186, 4, 326, 24, 5, fill=255, outline=0, t=2.0)
    for x in range(202, 311, 16):
        c.line((x, 8), (x, 20), t=1.2)
    # doors + centre post
    c.round_rect(62, 74, 250, 456, 5, fill=255, outline=0, t=2.2)
    c.round_rect(262, 74, 452, 456, 5, fill=255, outline=0, t=2.2)
    c.line((256, 70), (256, 460), t=2.2)
    # hinges
    for y0 in (120, 240, 370):
        for x0 in (54, 448):
            c.round_rect(x0, y0, x0 + 10, y0 + 30, 3, fill=255, outline=0, t=1.6)
    # handles
    c.round_rect(230, 240, 242, 300, 6, fill=255, outline=0, t=1.8)
    c.round_rect(270, 240, 282, 300, 6, fill=255, outline=0, t=1.8)
    # left door: screen and buttons
    c.round_rect(82, 96, 216, 190, 6, fill=255, outline=0, t=2.2)
    c.round_rect(92, 106, 206, 164, 3, outline=0, t=1.8)
    for x, r in ((102, 6), (124, 6), (146, 6), (190, 8)):
        c.circle((x, 178), r, fill=255, outline=0, t=1.6)
    # left door vent
    c.round_rect(82, 300, 216, 404, 6, outline=0, t=2.2)
    for y in range(312, 401, 12):
        c.line((92, y), (206, y), t=1.4)
    # right door: two gauges
    gx, gy, gr = 310, 150, 42
    c.circle((gx, gy), gr, outline=0, t=2.2)
    c.circle((gx, gy), 34, outline=0, t=1.6)
    for k in range(12):
        a = math.radians(30 * k)
        c.line((gx + 27 * math.cos(a), gy + 27 * math.sin(a)),
               (gx + 33 * math.cos(a), gy + 33 * math.sin(a)), t=1.2)
    c.line((gx, gy), (gx + 22 * math.cos(math.radians(-60)), gy + 22 * math.sin(math.radians(-60))),
           t=2.0)
    c.circle((gx, gy), 5, outline=0, t=1.6)
    gx2, gy2, gr2 = 396, 150, 28
    c.circle((gx2, gy2), gr2, outline=0, t=2.2)
    c.circle((gx2, gy2), 22, outline=0, t=1.6)
    for k in range(8):
        a = math.radians(45 * k)
        c.line((gx2 + 16 * math.cos(a), gy2 + 16 * math.sin(a)),
               (gx2 + 21 * math.cos(a), gy2 + 21 * math.sin(a)), t=1.2)
    c.line((gx2, gy2), (gx2 + 14 * math.cos(math.radians(30)), gy2 + 14 * math.sin(math.radians(30))),
           t=2.0)
    c.circle((gx2, gy2), 4, outline=0, t=1.4)
    # right door vent
    c.round_rect(290, 250, 424, 396, 6, outline=0, t=2.2)
    for y in range(264, 385, 12):
        c.line((300, y), (414, y), t=1.4)
    # small label plate
    c.round_rect(306, 412, 408, 438, 3, outline=0, t=1.6)
    c.line((320, 420), (394, 420), t=1.2)
    c.line((320, 430), (394, 430), t=1.2)
    return c


# ---------------------------------------------------------------------------
# Dataset definition
# ---------------------------------------------------------------------------

PARTS = [
    dict(id="001", cat="简单结构", cat_en="Simple", name="圆柱", name_en="Hollow cylinder",
         view="轴测图", prompt="Hollow metal cylinder, industrial part, technical product render, clean white background, high detail, photorealistic",
         filename="001_hollow_cylinder.png", fn=draw_001),
    dict(id="002", cat="简单结构", cat_en="Simple", name="齿轮", name_en="Spur gear",
         view="正视图", prompt="Steel spur gear with 20 teeth, industrial machine part, technical product render, clean white background, high detail, photorealistic",
         filename="002_spur_gear.png", fn=draw_002),
    dict(id="003", cat="简单结构", cat_en="Simple", name="螺栓", name_en="Hex bolt",
         view="侧视图", prompt="Hex head bolt with threaded shank, industrial fastener, technical product render, clean white background, high detail, photorealistic",
         filename="003_hex_bolt.png", fn=draw_003),
    dict(id="004", cat="简单结构", cat_en="Simple", name="轴承", name_en="Ball bearing",
         view="正视图", prompt="Deep groove ball bearing, industrial machine part, technical product render, clean white background, high detail, photorealistic",
         filename="004_ball_bearing.png", fn=draw_004),
    dict(id="005", cat="中等结构", cat_en="Medium", name="支架", name_en="Mounting bracket",
         view="正视图", prompt="L-shaped steel mounting bracket with gusset and bolt holes, industrial part, technical product render, clean white background, high detail, photorealistic",
         filename="005_mounting_bracket.png", fn=draw_005),
    dict(id="006", cat="中等结构", cat_en="Medium", name="机械连接件", name_en="Flange coupling",
         view="侧视图", prompt="Flange shaft coupling with bolts and spacer, industrial mechanical connector, technical product render, clean white background, high detail, photorealistic",
         filename="006_flange_coupling.png", fn=draw_006),
    dict(id="007", cat="中等结构", cat_en="Medium", name="阀门", name_en="Ball valve",
         view="正视图", prompt="Ball valve with lever handle and pipe flanges, industrial valve, technical product render, clean white background, high detail, photorealistic",
         filename="007_ball_valve.png", fn=draw_007),
    dict(id="008", cat="中等结构", cat_en="Medium", name="外壳", name_en="Motor housing",
         view="侧视图", prompt="Electric motor housing with cooling fins and mounting feet, industrial part, technical product render, clean white background, high detail, photorealistic",
         filename="008_motor_housing.png", fn=draw_008),
    dict(id="009", cat="复杂结构", cat_en="Complex", name="机械夹爪", name_en="Robot gripper",
         view="正视图", prompt="Pneumatic robot gripper with two fingers and mounting flange, industrial automation component, technical product render, clean white background, high detail, photorealistic",
         filename="009_robot_gripper.png", fn=draw_009),
    dict(id="010", cat="复杂结构", cat_en="Complex", name="泵体", name_en="Gear pump body",
         view="正视图", prompt="Gear pump body with two gears and port flanges, industrial pump, technical product render, clean white background, high detail, photorealistic",
         filename="010_gear_pump_body.png", fn=draw_010),
    dict(id="011", cat="复杂结构", cat_en="Complex", name="复杂机械组件", name_en="Gearbox assembly",
         view="正视图", prompt="Multi-stage gearbox assembly with three meshing gears and housing, industrial machine assembly, technical product render, clean white background, high detail, photorealistic",
         filename="011_gearbox_assembly.png", fn=draw_011),
    dict(id="012", cat="复杂结构", cat_en="Complex", name="工业设备外壳", name_en="Control cabinet",
         view="正视图", prompt="Industrial control cabinet enclosure with doors, display, gauges and ventilation grille, front view, technical product render, clean white background, high detail, photorealistic",
         filename="012_control_cabinet.png", fn=draw_012),
]

CAT_DIR = {"简单结构": "Simple", "中等结构": "Medium", "复杂结构": "Complex"}


def imwrite_unicode(path, img):
    ok, buf = cv2.imencode(os.path.splitext(path)[1], img)
    if not ok:
        raise RuntimeError("imencode failed: " + path)
    buf.tofile(path)


def imread_unicode(path, flags=cv2.IMREAD_GRAYSCALE):
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    if img is None:
        raise RuntimeError("imdecode failed: " + path)
    return img


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_preview(base_dir, flat=False):
    font = FontProperties(fname=os.path.join(os.environ["WINDIR"], "Fonts", "msyh.ttc"))
    rows = ["简单结构", "中等结构", "复杂结构"]
    fig, axes = plt.subplots(3, 4, figsize=(16, 12), dpi=130)
    for r, cat in enumerate(rows):
        parts = [p for p in PARTS if p["cat"] == cat]
        for k, p in enumerate(parts):
            ax = axes[r][k]
            if flat:
                img_path = os.path.join(base_dir, p["filename"])
            else:
                img_path = os.path.join(base_dir, CAT_DIR[p["cat"]], p["filename"])
            img = imread_unicode(img_path)
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"{p['id']} {p['name']} / {p['name_en']}", fontproperties=font, fontsize=12)
            ax.axis("off")
            if k == 0:
                ax.text(-0.08, 0.5, cat, transform=ax.transAxes, rotation=90,
                        va="center", ha="center", fontproperties=font, fontsize=13)
    plt.tight_layout()
    return fig


def main():
    for sub in ("Original/Simple", "Original/Medium", "Original/Complex", "Canny", "Generated"):
        os.makedirs(os.path.join(DS, sub), exist_ok=True)

    stats = []
    for p in PARTS:
        c = p["fn"]()
        small = cv2.resize(c.img, (S, S), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        or_path = os.path.join(DS, "Original", CAT_DIR[p["cat"]], p["filename"])
        cv2.imwrite(or_path, gray) if os.name != "nt" else imwrite_unicode(or_path, gray)
        edges = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH)
        canny_path = os.path.join(DS, "Canny", p["filename"])
        cv2.imwrite(canny_path, edges) if os.name != "nt" else imwrite_unicode(canny_path, edges)
        stats.append(dict(
            id=p["id"], category=p["cat"], name=p["name"], view=p["view"],
            original=os.path.relpath(or_path, DS).replace("\\", "/"),
            canny=os.path.relpath(canny_path, DS).replace("\\", "/"),
            original_sha256=sha256(or_path), canny_sha256=sha256(canny_path),
            original_size=[S, S], canny_size=[int(edges.shape[1]), int(edges.shape[0])],
            dark_pixel_ratio=round(float((gray < 128).mean()), 6),
            edge_pixel_ratio=round(float((edges > 0).mean()), 6),
        ))

    # Metadata.csv
    meta_path = os.path.join(DS, "Metadata.csv")
    header = ["编号", "零件类别", "零件名称", "视图", "图片来源", "许可", "提示词",
              "随机种子", "负面提示词", "Original路径", "Canny路径"]
    with open(meta_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for p, st in zip(PARTS, stats):
            w.writerow([
                p["id"], p["cat"], p["name"], p["view"],
                "自建（OpenCV程序化绘制，make_dataset.py）",
                "自建；无第三方版权",
                p["prompt"], 42, NEG_PROMPT,
                st["original"], st["canny"],
            ])

    # stats
    with open(os.path.join(ROOT, "dataset_stats.json"), "w", encoding="utf-8") as f:
        json.dump({"generated_at": datetime.now().isoformat(timespec="seconds"),
                   "resolution": [S, S], "canny_low": CANNY_LOW, "canny_high": CANNY_HIGH,
                   "parts": stats}, f, ensure_ascii=False, indent=2)

    # previews
    fig = build_preview(os.path.join(DS, "Original"))
    fig.savefig(os.path.join(ROOT, "preview_original.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    fig = build_preview(os.path.join(DS, "Canny"), flat=True)
    fig.savefig(os.path.join(ROOT, "preview_canny.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print("Built dataset at:", DS)
    for st in stats:
        print(st["id"], st["category"], st["name"], "edge_ratio=", st["edge_pixel_ratio"],
              "dark_ratio=", st["dark_pixel_ratio"])


if __name__ == "__main__":
    main()
