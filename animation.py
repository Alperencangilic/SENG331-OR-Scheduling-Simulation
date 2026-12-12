# OR scheduling - 2D animation (pygame)
# replays the SimPy trace of or_sim.py
# run:  python animation.py [--ors 4] [--buffer 15] [--policy preempt|next_gap] [--seed 66] [--compare]
# video: python animation.py --speed 4 --record day.mp4
# keys: SPACE pause, UP/DOWN speed, P policy, C compare, 3/4/5 ORs, B buffer, N new day, R restart, ESC quit
import argparse
import math
import os
import shutil
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pygame

from or_sim import Config, run_day, clock, busy, in_surgery, TYPE_NAMES, SURGERY, TURNOVER

W, H = 1400, 860
SPEEDS = [1, 2, 5, 10, 20, 40, 80]          # sim min per second

BG = (236, 241, 246)
PANEL = (255, 255, 255)
BORDER = (205, 214, 224)
INK = (30, 41, 59)
MUTED = (100, 116, 139)
TYPE_COL = [(127, 179, 213), (46, 134, 193), (27, 79, 114)]
EMERG = (231, 76, 60)
TURN = (245, 176, 65)
RESUME = (142, 68, 173)
GOOD = (39, 174, 96)
FLOOR = (222, 228, 236)          # corridor color
FLOOR_LINE = (190, 199, 212)
ROOM_FILL = {"idle": (234, 247, 237), "surgery": (224, 236, 250), "emergency": (253, 228, 228),
             "turnover": (255, 244, 214)}
ROOM_EDGE = {"idle": (150, 200, 160), "surgery": (46, 134, 193), "emergency": EMERG, "turnover": TURN}

SKIN = (241, 200, 165)
SCRUBS = (56, 150, 130)          # surgeons
STAFF = (70, 86, 104)            # cleaner overall
STEEL = (150, 160, 172)

LEFT = pygame.Rect(16, 72, 316, 500)
CENTER = pygame.Rect(376, 72, 626, 500)
CORRIDOR_X = (LEFT.right + CENTER.x) // 2          # main corridor
WALK_PX = 450                                      # walk speed px/s
RIGHT = pygame.Rect(1018, 72, 366, 500)
GANTT = pygame.Rect(16, 584, W - 32, 262)
TOKEN_R = 14
SLOT = 58                        # stretcher spacing


def lerp(a, b, s):
    return a + (b - a) * s


def shade(col, f):
    # darker (f < 1) / lighter (f > 1)
    out = []
    for v in col:
        if f < 1:
            out.append(int(v * f))
        else:
            out.append(int(v + (255 - v) * (f - 1)))
    return tuple(out)


def scene_width(r):
    # OR picture area
    if r.w < 250:
        return 88
    return 130


def move_along(obj, budget):
    # walk path, then to (tx, ty)
    while budget > 0:
        if obj.path:
            gx, gy = obj.path[0]
        else:
            gx, gy = obj.tx, obj.ty
        d = math.hypot(gx - obj.x, gy - obj.y)
        if d <= budget:
            obj.x, obj.y = gx, gy
            budget -= d
            if not obj.path:
                break
            obj.path.pop(0)
        else:
            obj.x += (gx - obj.x) / d * budget
            obj.y += (gy - obj.y) / d * budget
            budget = 0


class Cleaner:
    # turnover staff
    def __init__(self, x, y):
        self.x, self.y = x, y
        self.tx, self.ty = x, y
        self.path = []
        self.leaving = False
        self.moving = False
        self.alpha = 0


class Token:
    def __init__(self, case, x, y):
        self.case = case
        self.x, self.y = x, y
        self.tx, self.ty = x, y
        self.alpha = 255
        self.exit_time = None      # reached recovery
        self.loc = None            # ("hold", k), ("room", k) ...
        self.path = []             # waypoints
        self.vertical = False      # stretcher direction
        if case.kind == "emergency":
            self.color = EMERG
        else:
            self.color = TYPE_COL[case.stype]


class Animator:
    def __init__(self, cfg, seed, speed_idx=3):
        pygame.font.init()
        f = "segoeui,arial,dejavusans"
        self.font = pygame.font.SysFont(f, 15)
        self.small = pygame.font.SysFont(f, 12)
        self.tiny = pygame.font.SysFont(f, 11, bold=True)
        self.bold = pygame.font.SysFont(f, 16, bold=True)
        self.big = pygame.font.SysFont(f, 30, bold=True)
        self.speed_idx = speed_idx
        self.paused = False
        self.real_time = 0.0
        self.sprites = {}
        self.load(cfg, seed, 0.0)

    # ---- replay state ----
    def load(self, cfg, seed, start_at=0.0):
        self.cfg = cfg
        self.seed = seed
        self.model = run_day(cfg, seed, trace=True)
        self.cases = {}
        for c in self.model.electives + self.model.emergencies:
            self.cases[c.name] = c
        self.trace = self.model.trace
        self.T = self.model.env.now
        self.tmax = max(720.0, math.ceil((self.T + 20) / 60) * 60)
        self.cancel_time = {}
        for e in self.trace:
            if e["ev"] == "cancel":
                self.cancel_time[e["case"]] = e["t"]
        # 1-min grid for chart
        self.grid = np.arange(0, self.tmax + 1, 1.0)
        self.g_qel = self.sample(self.model.q_elective)
        self.g_qem = self.sample(self.model.q_emergency)
        self.g_qres = self.sample(self.model.q_resume)
        self.g_busy = 0
        for m in self.model.room_mon:
            self.g_busy = self.g_busy + (self.sample(m) > 0).astype(float)
        self.room_rects = self._room_layout(cfg.n_ors)
        self.seek(start_at)

    def sample(self, mon):
        # value at each grid minute
        idx = np.searchsorted(mon.t, self.grid, side="right") - 1
        return np.array(mon.x)[idx]

    def reset_state(self):
        n = self.cfg.n_ors
        self.now = 0.0
        self.ev_idx = 0
        self.tokens = {}
        self.holding = [[] for _ in range(n)]
        self.emerg_q = []
        self.resume_q = []
        self.recovery = []
        self.cancelled = []
        self.rooms = [dict(state="idle", case=None, t0=0.0, t1=0.0) for _ in range(n)]
        self.elapsed = {}          # surgery min done
        self.preempted = {}        # preempt count
        self.done = 0
        self.n_cancel = 0
        self.n_emerg = 0
        self.n_preempt = 0
        self.n_late = 0
        self.d_el = []
        self.d_em = []
        self.cleaners = {}         # room -> Cleaner

    def seek(self, t):
        self.reset_state()
        self.advance_to(min(t, self.T))
        self.update_targets()
        for tok in self.tokens.values():
            tok.x, tok.y = tok.tx, tok.ty
            tok.path = []
            tok.vertical = False
        for cl in self.cleaners.values():
            cl.x, cl.y = cl.tx, cl.ty
            cl.path = []
            cl.alpha = 255
        for name in list(self.recovery):
            self.tokens.pop(name, None)
        self.recovery.clear()

    def advance_to(self, t):
        self.now = t
        while self.ev_idx < len(self.trace) and self.trace[self.ev_idx]["t"] <= t:
            self.apply(self.trace[self.ev_idx])
            self.ev_idx += 1

    def _remove_everywhere(self, name):
        for lst in self.holding + [self.emerg_q, self.resume_q]:
            if name in lst:
                lst.remove(name)

    def apply(self, e):
        name = e["case"]
        k = e["room"]
        t = e["t"]
        case = self.cases[name]
        if e["ev"] == "ready":
            self.tokens[name] = Token(case, LEFT.x - 20, self._lane_y(k))
            self.tokens[name].loc = ("hold", k)
            self.holding[k].append(name)
        elif e["ev"] == "arrive":
            self.tokens[name] = Token(case, LEFT.x - 20, self._lane_y("emerg"))
            self.tokens[name].loc = ("hold", "emerg")
            self.emerg_q.append(name)
            self.n_emerg += 1
        elif e["ev"] == "start":
            self._remove_everywhere(name)
            if case.kind == "emergency":
                state = "emergency"
            else:
                state = "surgery"
            self.rooms[k] = dict(state=state, case=name, t0=t, t1=e["end"])
            if not e["resumed"]:
                self.elapsed[name] = 0.0
                if case.kind == "emergency":
                    self.d_em.append(t - case.arrival)
                else:
                    self.d_el.append(t - case.arrival)
        elif e["ev"] == "preempted":
            self.elapsed[name] += t - self.rooms[k]["t0"]
            self.rooms[k] = dict(state="idle", case=None, t0=t, t1=t)
            self.resume_q.append(name)
            self.n_preempt += 1
            self.preempted[name] = self.preempted.get(name, 0) + 1
        elif e["ev"] == "end":
            self.elapsed[name] += t - self.rooms[k]["t0"]
            self.recovery.append(name)
            self.done += 1
            if t > self.cfg.regular_end:
                self.n_late += 1
        elif e["ev"] == "turnover":
            self.rooms[k] = dict(state="turnover", case=name, t0=t, t1=e["end"])
        elif e["ev"] == "free":
            self.rooms[k] = dict(state="idle", case=None, t0=t, t1=t)
        elif e["ev"] == "cancel":
            self._remove_everywhere(name)
            self.cancelled.append(name)
            self.n_cancel += 1

    # ---- layout ----
    def _lane_y(self, lane):
        top = LEFT.y + 74
        if lane == "emerg":
            return top + self.cfg.n_ors * 46 + 22
        if lane == "resume":
            return top + self.cfg.n_ors * 46 + 22 + 62
        return top + lane * 46

    def _room_layout(self, n):
        cols = 2 if n == 4 else 3
        rows = math.ceil(n / cols)
        gap, hall, top, bottom = 14, 36, CENTER.y + 44, CENTER.bottom - 74
        w = (CENTER.w - 28 - (cols - 1) * gap) / cols
        if rows == 1:              # hallway below
            h = min(196, bottom - top - hall)
            y0 = top + ((bottom - top) - (h + hall)) / 2
        else:                      # hallway between rows
            h = min(196, (bottom - top - hall) / 2)
            y0 = top + ((bottom - top) - (2 * h + hall)) / 2
        rects = []
        for i in range(n):
            r, c = divmod(i, cols)
            in_row = min(cols, n - r * cols)
            x0 = CENTER.x + 14 + (CENTER.w - 28 - (in_row * w + (in_row - 1) * gap)) / 2
            rects.append(pygame.Rect(int(x0 + c * (w + gap)), int(y0 + r * (h + hall)), int(w), int(h)))
        # table per OR
        self.tables = []
        for r in rects:
            tcx = r.x + 12 + scene_width(r) // 2
            tcy = r.y + 46 + (r.h - 46 - 50) // 2
            self.tables.append((tcx, tcy))
        # hallway y, door per OR
        self.hall_y = rects[0].bottom + hall / 2
        self.doors = []
        for i in range(len(rects)):
            r = rects[i]
            tcx = self.tables[i][0]
            if r.y < self.hall_y:
                self.doors.append((tcx, r.bottom))
            else:
                self.doors.append((tcx, r.y))
        return rects

    def _recovery_y(self):
        return CENTER.bottom - 30

    def _cancel_y(self):
        return min(self._lane_y("resume") + 104, LEFT.bottom - 26)

    def _access(self, loc):
        # corridor -> place waypoints
        if loc[0] == "hold":
            return [(CORRIDOR_X, self._lane_y(loc[1]))]
        if loc[0] == "room":
            dx, dy = self.doors[loc[1]]
            return [(CORRIDOR_X, self.hall_y), (dx, self.hall_y), (dx, dy)]
        if loc[0] == "recovery":
            return [(CORRIDOR_X, self._recovery_y())]
        if loc[0] == "cancel":
            return [(CORRIDOR_X, self._cancel_y())]
        return None

    def _place(self, name, loc, x, y):
        # new target, plan walk
        tok = self.tokens[name]
        if loc != tok.loc:
            a = None
            if tok.loc:
                a = self._access(tok.loc)
            b = self._access(loc)
            if a is not None and b is not None:
                tok.path = list(reversed(a)) + b       # out, then in
            else:
                tok.path = []
            tok.loc = loc
        tok.tx, tok.ty = x, y

    def queue_x(self, i):
        # head next to corridor
        return LEFT.right - 42 - i * SLOT

    def update_targets(self):
        for k, lst in enumerate(self.holding):
            for i, name in enumerate(lst):
                self._place(name, ("hold", k), self.queue_x(i), self._lane_y(k))
        for lane, lst in (("emerg", self.emerg_q), ("resume", self.resume_q)):
            for i, name in enumerate(lst):
                self._place(name, ("hold", lane), self.queue_x(i), self._lane_y(lane))
        for i, name in enumerate(self.cancelled):
            self._place(name, ("cancel",), LEFT.x + 38 + i * SLOT, self._cancel_y())
        for k, room in enumerate(self.rooms):
            if room["case"] and room["state"] != "turnover":
                tcx, tcy = self.tables[k]
                self._place(room["case"], ("room", k), tcx, tcy)       # on the table
        for i, name in enumerate(self.recovery):
            self._place(name, ("recovery",), CENTER.x + 136 + (i % 8) * SLOT, self._recovery_y())
        # cleaner comes for turnover, leaves after
        for k in range(len(self.rooms)):
            st = self.rooms[k]["state"]
            cl = self.cleaners.get(k)
            if st == "turnover":
                if cl is None or cl.leaving:
                    cl = Cleaner(CORRIDOR_X, LEFT.bottom - 10)
                    cl.path = self._access(("room", k))
                    tcx, tcy = self.tables[k]
                    cl.tx, cl.ty = tcx + 44, tcy + 12
                    self.cleaners[k] = cl
            elif cl is not None and not cl.leaving:
                cl.leaving = True
                cl.path = list(reversed(self._access(("room", k))))
                cl.tx, cl.ty = CORRIDOR_X, LEFT.bottom - 10

    # ---- frame update ----
    def step(self, dt):
        self.real_time += dt
        if not self.paused:
            target = min(self.now + dt * SPEEDS[self.speed_idx], self.T + 15)
            self.advance_to(target)
            if target >= self.T + 15:
                self.paused = True
        self.update_targets()
        v = WALK_PX + 45 * SPEEDS[self.speed_idx]
        for name, tok in list(self.tokens.items()):
            # walk along path
            x0, y0 = tok.x, tok.y
            move_along(tok, v * dt)
            dx, dy = tok.x - x0, tok.y - y0
            if abs(dx) + abs(dy) > 0.01:
                tok.vertical = abs(dy) > abs(dx)
            if not tok.path and abs(tok.x - tok.tx) + abs(tok.y - tok.ty) < 0.5:
                tok.vertical = False       # parked: horizontal
            # fade out in recovery
            if name in self.recovery:
                if tok.exit_time is None and not tok.path and abs(tok.x - tok.tx) + abs(tok.y - tok.ty) < 3:
                    tok.exit_time = self.real_time
                if tok.exit_time is not None:
                    tok.alpha = max(0, 255 - int((self.real_time - tok.exit_time) * 140))
                    if tok.alpha == 0:
                        self.recovery.remove(name)
                        del self.tokens[name]
        # cleaners walk
        for k in list(self.cleaners):
            cl = self.cleaners[k]
            x0, y0 = cl.x, cl.y
            move_along(cl, 0.8 * v * dt)
            cl.moving = abs(cl.x - x0) + abs(cl.y - y0) > 0.01
            arrived = not cl.path and abs(cl.x - cl.tx) + abs(cl.y - cl.ty) < 0.5
            if cl.leaving and arrived:
                cl.alpha = max(0, cl.alpha - int(dt * 600))      # fade at corridor end
                if cl.alpha == 0:
                    del self.cleaners[k]
            else:
                cl.alpha = min(255, cl.alpha + int(dt * 600))

    # ---- drawing ----
    def text(self, surf, s, pos, font=None, color=INK, anchor="topleft"):
        if font is None:
            font = self.font
        img = font.render(s, True, color)
        rect = img.get_rect()
        setattr(rect, anchor, pos)
        surf.blit(img, rect)
        return rect

    def panel(self, surf, rect, title):
        pygame.draw.rect(surf, PANEL, rect, border_radius=10)
        pygame.draw.rect(surf, BORDER, rect, 1, border_radius=10)
        self.text(surf, title, (rect.x + 14, rect.y + 10), self.bold)

    def stretcher(self, color, vertical):
        # patient on stretcher (cached)
        key = (color, vertical)
        if key in self.sprites:
            return self.sprites[key]
        s = pygame.Surface((54, 26), pygame.SRCALPHA)
        for wx in (7, 47):                       # wheels
            for wy in (2, 24):
                pygame.draw.circle(s, (70, 80, 92), (wx, wy), 2)
        pygame.draw.rect(s, STEEL, (1, 3, 52, 20), border_radius=5)          # frame
        pygame.draw.rect(s, (250, 251, 253), (3, 5, 48, 16), border_radius=4)  # mattress
        pygame.draw.rect(s, (222, 228, 236), (4, 6, 12, 14), border_radius=4)  # pillow
        pygame.draw.circle(s, (96, 70, 52), (9, 13), 5)                        # hair
        pygame.draw.circle(s, SKIN, (11, 13), 4)                               # face
        pygame.draw.rect(s, color, (18, 5, 33, 16), border_radius=4)           # blanket
        pygame.draw.rect(s, (244, 246, 250), (18, 5, 5, 16), border_radius=2)  # sheet fold
        pygame.draw.line(s, shade(color, 0.8), (24, 13), (49, 13), 1)          # body line
        if vertical:
            s = pygame.transform.rotate(s, 90)
        self.sprites[key] = s
        return s

    def draw_token(self, surf, tok, label=True):
        img = self.stretcher(tok.color, tok.vertical).copy()
        img.set_alpha(tok.alpha)
        surf.blit(img, img.get_rect(center=(int(tok.x), int(tok.y))))
        if label:
            # name on blanket
            if tok.vertical:
                pos = (tok.x, tok.y - 9)
            else:
                pos = (tok.x + 9, tok.y)
            txt = self.tiny.render(tok.case.name, True, (255, 255, 255))
            txt.set_alpha(tok.alpha)
            surf.blit(txt, txt.get_rect(center=(int(pos[0]), int(pos[1]))))

    def draw_person(self, surf, x, y, body, cap=None, mask=False, alpha=255, mop=0.0):
        # standing figure, feet at (x, y)
        s = pygame.Surface((40, 34), pygame.SRCALPHA)
        cx, fy = 16, 32
        pygame.draw.ellipse(s, (0, 0, 0, 40), (cx - 7, fy - 3, 14, 5))               # shadow
        pygame.draw.rect(s, body, (cx - 6, fy - 15, 12, 14), border_radius=5)       # body
        pygame.draw.circle(s, SKIN, (cx, fy - 19), 5)                                # head
        if cap:
            pygame.draw.rect(s, cap, (cx - 5, fy - 25, 10, 5), border_radius=3)
        if mask:
            pygame.draw.rect(s, (214, 236, 232), (cx - 4, fy - 18, 8, 4), border_radius=2)
        if mop != 0.0 or body == STAFF:
            pygame.draw.rect(s, TURN, (cx - 6, fy - 14, 12, 6), border_radius=2)    # vest
            hx = cx + 14 + mop
            pygame.draw.line(s, (140, 110, 80), (cx + 5, fy - 10), (hx, fy - 1), 2)  # mop stick
            pygame.draw.ellipse(s, (120, 150, 190), (hx - 5, fy - 3, 10, 4))      # mop head
        s.set_alpha(alpha)
        surf.blit(s, (int(x) - cx, int(y) - fy))

    def draw_tiles(self, surf, rect, base, step=14):
        # tiled floor
        pygame.draw.rect(surf, shade(base, 0.985), rect, border_radius=6)
        line = shade(base, 0.94)
        for x in range(rect.x + step, rect.right, step):
            pygame.draw.line(surf, line, (x, rect.y + 2), (x, rect.bottom - 3))
        for y in range(rect.y + step, rect.bottom, step):
            pygame.draw.line(surf, line, (rect.x + 2, y), (rect.right - 3, y))

    def draw_or_scene(self, surf, k, r, st):
        # tiles, lamp, table, monitor, trolley, surgeons
        tcx, tcy = self.tables[k]
        sw = scene_width(r)
        scene = pygame.Rect(r.x + 12, r.y + 46, sw, r.h - 46 - 50)
        self.draw_tiles(surf, scene, ROOM_FILL[st])
        active = st in ("surgery", "emergency")
        # lamp light on the table
        if active:
            glow = pygame.Surface((96, 66), pygame.SRCALPHA)
            pygame.draw.ellipse(glow, (255, 238, 160, 70), (0, 0, 96, 66))
            pygame.draw.ellipse(glow, (255, 246, 200, 110), (18, 13, 60, 40))
            surf.blit(glow, (tcx - 48, tcy - 33))
        # table
        pygame.draw.rect(surf, (112, 122, 134), (tcx - 33, tcy - 14, 66, 28), border_radius=6)
        pygame.draw.rect(surf, (204, 211, 220), (tcx - 31, tcy - 12, 62, 24), border_radius=5)
        # anesthesia monitor
        m = pygame.Rect(scene.x + 4, scene.y + 4, 24, 17)
        pygame.draw.rect(surf, (64, 74, 86), m, border_radius=3)
        screen = m.inflate(-6, -6)
        pygame.draw.rect(surf, (18, 28, 34), screen)
        if active:
            pts = []
            for i in range(screen.w):
                ph = (i + int(self.real_time * 40)) % 12
                if ph == 5:
                    yy = screen.y + 1
                elif ph == 6:
                    yy = screen.bottom - 2
                else:
                    yy = screen.centery
                pts.append((screen.x + i, yy))
            pygame.draw.lines(surf, (80, 230, 140), False, pts, 1)
        # instrument trolley
        tr = pygame.Rect(scene.right - 26, scene.bottom - 17, 22, 13)
        pygame.draw.rect(surf, STEEL, tr, border_radius=3)
        for i in range(3):
            pygame.draw.line(surf, (235, 238, 242), (tr.x + 4 + i * 6, tr.y + 3), (tr.x + 6 + i * 6, tr.bottom - 3), 2)
        # surgeons
        if active:
            side = max(sw // 2 - 8, 42)
            self.draw_person(surf, tcx - side, tcy + 12, SCRUBS, cap=shade(SCRUBS, 0.75), mask=True)
            self.draw_person(surf, tcx + side, tcy + 12, SCRUBS, cap=shade(SCRUBS, 0.75), mask=True)

    def draw_header(self, surf):
        pygame.draw.rect(surf, (27, 50, 79), (0, 0, W, 60))
        self.text(surf, "Hospital Operating Room Scheduling", (18, 8), self.bold, (255, 255, 255))
        self.text(surf, "SimPy discrete-event simulation - event replay", (18, 32), self.small, (190, 205, 225))
        c = self.cfg
        info = (f"{c.n_ors} ORs  |  buffer {c.buffer:g} min  |  policy: {c.policy}  |  seed {self.seed}  |  "
                f"speed x{SPEEDS[self.speed_idx]} (sim-min/s)")
        if self.paused:
            info += "  |  PAUSED"
        self.text(surf, info, (390, 10), self.font, (255, 255, 255))
        self.text(surf, "SPACE pause   UP/DOWN speed   P policy   C compare   3/4/5 ORs   B buffer   N new day   R restart   ESC quit",
                  (390, 34), self.small, (190, 205, 225))
        if self.now > self.cfg.regular_end:
            col = (255, 200, 120)      # overtime
        else:
            col = (255, 255, 255)
        self.text(surf, clock(self.now), (W - 20, 30), self.big, col, "midright")

    def draw_left(self, surf):
        self.panel(surf, LEFT, "Pre-op holding area")
        self.text(surf, "electives wait here from their planned start", (LEFT.x + 14, LEFT.y + 32), self.small, MUTED)
        lanes = []
        for k in range(self.cfg.n_ors):
            lanes.append((k, f"OR {k + 1}", TYPE_COL[1]))
        lanes.append(("emerg", "EMERG.", EMERG))
        lanes.append(("resume", "Resume", RESUME))
        # ward floor
        self.draw_tiles(surf, pygame.Rect(LEFT.x + 6, LEFT.y + 50, LEFT.w - 12, LEFT.h - 56), (250, 251, 253), 16)
        for lane, label, col in lanes:
            y = self._lane_y(lane)
            pygame.draw.rect(surf, (255, 255, 255), (LEFT.x + 10, y - 19, LEFT.w - 20, 38), border_radius=8)
            pygame.draw.rect(surf, BORDER, (LEFT.x + 10, y - 19, LEFT.w - 20, 38), 1, border_radius=8)
            pygame.draw.rect(surf, col, (LEFT.x + 10, y - 19, 5, 38), border_radius=3)
            # bed bays
            for i in range(4):
                bay = pygame.Rect(0, 0, SLOT - 2, 32)
                bay.center = (self.queue_x(i), y)
                if bay.x > LEFT.x + 100:
                    self._dashed_rect(surf, (214, 221, 230), bay)
            if lane in ("emerg", "resume"):
                self.text(surf, label, (LEFT.x + 22, y), self.bold, col, "midleft")
            else:
                self.text(surf, label, (LEFT.x + 22, y), self.font, INK, "midleft")
        self.text(surf, "Emergency arrivals (common queue)", (LEFT.x + 14, self._lane_y("emerg") - 34),
                  self.small, MUTED)
        self.text(surf, "Preempted electives waiting to resume", (LEFT.x + 14, self._lane_y("resume") - 34),
                  self.small, MUTED)
        cy = self._cancel_y() - 34
        self.text(surf, f"Cancelled (time overrun): {self.n_cancel}", (LEFT.x + 14, cy), self.font, EMERG)

    def draw_rooms(self, surf):
        self.panel(surf, CENTER, "Operating rooms")
        self.text(surf, "a case holds its OR during surgery and turnover (cleaning)", (CENTER.x + 150, CENTER.y + 13),
                  self.small, MUTED)
        # hallway
        right = max([r.right for r in self.room_rects])
        hall = pygame.Rect(CENTER.x, int(self.hall_y) - 11, right - CENTER.x, 22)
        pygame.draw.rect(surf, FLOOR, hall)
        self._center_dashes(surf, (hall.x + 6, hall.centery), (hall.right - 6, hall.centery))
        for k, r in enumerate(self.room_rects):
            room = self.rooms[k]
            st = room["state"]
            pygame.draw.rect(surf, ROOM_FILL[st], r, border_radius=10)
            pygame.draw.rect(surf, ROOM_EDGE[st], r, 2, border_radius=10)
            # door
            dx, dy = self.doors[k]
            pygame.draw.line(surf, ROOM_FILL[st], (dx - 13, dy), (dx + 13, dy), 4)
            for px in (dx - 14, dx + 14):
                pygame.draw.line(surf, ROOM_EDGE[st], (px, dy - 4), (px, dy + 4), 3)
            self.text(surf, f"OR {k + 1}", (r.x + 12, r.y + 8), self.bold)
            badge = st.upper()
            b = self.text(surf, badge, (r.right - 12, r.y + 10), self.tiny, (255, 255, 255), "topright")
            pygame.draw.rect(surf, ROOM_EDGE[st], b.inflate(10, 4), border_radius=6)
            self.text(surf, badge, (r.right - 12, r.y + 10), self.tiny, (255, 255, 255), "topright")
            # busy so far
            u = 0.0
            if self.now > 0:
                u = self.model.room_mon[k].integral(0, self.now, busy) / self.now
            ub = pygame.Rect(r.right - 12 - 64, r.y + 34, 64, 6)
            pygame.draw.rect(surf, (255, 255, 255), ub, border_radius=3)
            pygame.draw.rect(surf, (27, 79, 114), (ub.x, ub.y, max(1, int(ub.w * u)), ub.h), border_radius=3)
            self.text(surf, f"busy {u:.0%}", (ub.x - 6, ub.centery), self.small, MUTED, "midright")
            self.draw_or_scene(surf, k, r, st)
            bar = pygame.Rect(r.x + 12, r.bottom - 30, r.w - 24, 12)
            pygame.draw.rect(surf, (225, 230, 236), bar, border_radius=6)
            x_text = r.x + 12 + scene_width(r) + 10
            narrow = r.w < 250
            if st in ("surgery", "emergency"):
                case = self.cases[room["case"]]
                done = self.elapsed.get(case.name, 0.0) + self.now - room["t0"]
                frac = done / case.planned_dur
                if case.kind == "emergency":
                    tname = "emergency"
                else:
                    tname = TYPE_NAMES[case.stype]
                if narrow:
                    self.text(surf, case.name, (x_text, r.y + 48), self.font)
                    self.text(surf, tname, (x_text, r.y + 66), self.small, MUTED)
                    y_info = r.y + 82
                else:
                    self.text(surf, f"{case.name}  ({tname})", (x_text, r.y + 48), self.font)
                    y_info = r.y + 68
                if narrow:
                    words = ("start", "plan", "preempt")
                else:
                    words = ("started", "planned", "preempted")
                self.text(surf, f"{words[0]} {clock(case.start)}", (x_text, y_info), self.small, MUTED)
                self.text(surf, f"{words[1]} {case.planned_dur:.0f} min", (x_text, y_info + 16), self.small, MUTED)
                if case.name in self.preempted:
                    self.text(surf, f"{words[2]} {self.preempted[case.name]}x", (x_text, y_info + 32),
                              self.small, RESUME)
                # progress bar
                if frac > 1:
                    col = EMERG
                elif case.kind == "elective":
                    col = GOOD
                else:
                    col = (200, 90, 80)
                fill = bar.copy()
                fill.w = int(bar.w * min(frac, 1))
                pygame.draw.rect(surf, col, fill, border_radius=6)
                if frac <= 1:
                    self.text(surf, f"{done:.0f} / {case.planned_dur:.0f} min", (bar.x, bar.y - 4),
                              self.small, INK, "bottomleft")
                else:
                    self.text(surf, f"{done - case.planned_dur:.0f} min over plan", (bar.x, bar.y - 4),
                              self.small, EMERG, "bottomleft")
            elif st == "turnover":
                frac = (self.now - room["t0"]) / max(room["t1"] - room["t0"], 1e-9)
                fill = bar.copy()
                fill.w = int(bar.w * min(frac, 1))
                pygame.draw.rect(surf, TURN, fill, border_radius=6)
                for i in range(0, fill.w, 12):            # cleaning stripes
                    x = bar.x + (i + int(self.real_time * 30)) % max(fill.w, 1)
                    pygame.draw.line(surf, (255, 255, 255), (x, bar.y + 2), (x + 5, bar.bottom - 2), 2)
                self.text(surf, "cleaning", (x_text, r.y + 48), self.font)
                self.text(surf, f"after {room['case']}", (x_text, r.y + 68), self.small, MUTED)
                self.text(surf, f"{self.now - room['t0']:.0f} / {room['t1'] - room['t0']:.0f} min",
                          (bar.x, bar.y - 4), self.small, INK, "bottomleft")
            else:
                # next planned case
                nxt = None
                for c in self.model.electives:
                    if c.room == k and c.planned_start > self.now - 1e-9 and c.name not in self.tokens \
                            and c.name not in self.cancel_time:
                        if nxt is None or c.planned_start < nxt.planned_start:
                            nxt = c
                self.text(surf, "ready", (x_text, r.y + 48), self.font, GOOD)
                if nxt:
                    self.text(surf, f"next: {nxt.name}", (x_text, r.y + 68), self.small, MUTED)
                    self.text(surf, f"at {clock(nxt.planned_start)}", (x_text, r.y + 84), self.small, MUTED)
        y = self._recovery_y()
        pygame.draw.rect(surf, FLOOR, (CENTER.x, y - 11, CENTER.w - 12, 22))
        self.text(surf, "Recovery", (CENTER.x + 14, y), self.bold, GOOD, "midleft")
        pygame.draw.line(surf, BORDER, (CENTER.x + 12, CENTER.bottom - 58), (CENTER.right - 12, CENTER.bottom - 58))

    def draw_stats(self, surf):
        self.panel(surf, RIGHT, "Statistics so far")
        n = self.cfg.n_ors
        R = self.cfg.regular_end
        # same as notebook
        t_reg = min(self.now, R)
        util_reg = 0.0
        if t_reg > 0:
            util_reg = self.busy_time(0, t_reg) / (n * t_reg)
        t_day = min(self.now, self.T)          # day_end
        util_day = 0.0
        if t_day > 0:
            util_day = self.busy_time(0, t_day) / (n * t_day)
        if self.now > R:
            util_day_txt = f"{util_day:.1%}"
        else:
            util_day_txt = "-"
        rows = [
            ("Electives (today's list)", f"{len(self.model.electives)}"),
            ("Surgeries completed", f"{self.done}"),
            ("Emergencies arrived", f"{self.n_emerg}"),
            ("Preemptions", f"{self.n_preempt}"),
            ("Cancelled electives", f"{self.n_cancel}"),
            ("Finished after 18:00", f"{self.n_late}"),
            ("Avg elective start delay", avg_text(self.d_el)),
            ("Avg emergency delay", avg_text(self.d_em)),
            (f"OR utilisation 08:00-{clock(t_reg)}", f"{util_reg:.1%}"),
            ("OR utilisation incl. overtime", util_day_txt),
        ]
        y = RIGHT.y + 38
        for label, val in rows:
            self.text(surf, label, (RIGHT.x + 14, y), self.font, MUTED)
            self.text(surf, val, (RIGHT.right - 14, y), self.bold, INK, "topright")
            y += 22
        # live chart Q(t), B(t)
        ch = pygame.Rect(RIGHT.x + 30, y + 22, RIGHT.w - 44, RIGHT.bottom - y - 44)
        pygame.draw.rect(surf, (246, 248, 251), ch, border_radius=6)
        ymax = n + 1
        idx = int(min(self.now, self.tmax))

        def sx(t):
            return ch.x + ch.w * t / self.tmax

        def sy(v):
            return ch.bottom - 4 - (ch.h - 8) * v / ymax

        for v in range(0, ymax + 1):
            if v:
                pygame.draw.line(surf, (230, 234, 240), (ch.x, sy(v)), (ch.right, sy(v)))
            if v % 2 == 0 or ymax <= 4:
                self.text(surf, str(v), (ch.x - 5, sy(v)), self.small, MUTED, "midright")
        for hh in range(0, int(self.tmax) + 1, 120):
            pygame.draw.line(surf, (200, 208, 218), (sx(hh), ch.bottom), (sx(hh), ch.bottom + 3))
            self.text(surf, clock(hh)[:2], (sx(hh), ch.bottom + 3), self.small, MUTED, "midtop")
        pygame.draw.line(surf, (160, 170, 180), (sx(self.cfg.regular_end), ch.y), (sx(self.cfg.regular_end), ch.bottom))
        pygame.draw.line(surf, (231, 76, 60), (sx(min(self.now, self.tmax)), ch.y), (sx(min(self.now, self.tmax)), ch.bottom), 1)
        for arr, col in ((self.g_busy, (27, 79, 114)), (self.g_qel, TYPE_COL[1]), (self.g_qres, RESUME),
                         (self.g_qem, EMERG)):
            if idx >= 1:
                pts = [(sx(t), sy(arr[t])) for t in range(0, idx + 1, 2)]
                if len(pts) > 1:
                    pygame.draw.lines(surf, col, False, pts, 2)
        x = RIGHT.x + 14
        for label, col in (("B(t) busy ORs", (27, 79, 114)), ("Q elective", TYPE_COL[1]),
                           ("Q resume", RESUME), ("Q emerg.", EMERG)):
            pygame.draw.rect(surf, col, (x, ch.y - 14, 10, 10))
            x = self.text(surf, label, (x + 13, ch.y - 16), self.small, MUTED).right + 9

    def draw_gantt(self, surf, rect=None, title=None, legend=True):
        # planned vs actual
        G = rect
        if G is None:
            G = GANTT
        if title is None:
            title = "Schedule: planned (dashed, upper half) vs actual (filled, lower half)"
        self.panel(surf, G, title)
        if legend:
            self.draw_legend(surf, G.right - 16, G.y + 12)
        n = self.cfg.n_ors
        x0, x1 = G.x + 64, G.right - 16
        top, bottom = G.y + 40, G.bottom - 26
        rh = (bottom - top) / n

        def sx(t):
            return x0 + (x1 - x0) * t / self.tmax

        for hh in range(0, int(self.tmax) + 1, 60):
            pygame.draw.line(surf, (235, 238, 243), (sx(hh), top), (sx(hh), bottom))
            self.text(surf, clock(hh), (sx(hh), bottom + 3), self.small, MUTED, "midtop")
        pygame.draw.line(surf, INK, (sx(self.cfg.regular_end), top - 6), (sx(self.cfg.regular_end), bottom), 2)
        for k in range(n):
            y = top + k * rh
            self.text(surf, f"OR {k + 1}", (G.x + 14, y + rh / 2), self.font, INK, "midleft")
            # state dot
            pygame.draw.circle(surf, ROOM_EDGE[self.rooms[k]["state"]], (G.x + 56, int(y + rh / 2)), 5)
            pygame.draw.line(surf, (235, 238, 243), (x0, y + rh), (x1, y + rh))
        # planned
        for c in self.model.electives:
            y = top + c.room * rh
            r = pygame.Rect(sx(c.planned_start), y + 4, sx(c.planned_dur) - x0, rh * 0.42)
            self._dashed_rect(surf, TYPE_COL[c.stype], r)
            if r.w > 34:
                self.text(surf, c.name, (r.x + 4, r.centery), self.small, MUTED, "midleft")
            if c.name in self.cancel_time and self.cancel_time[c.name] <= self.now:
                pygame.draw.line(surf, EMERG, r.topleft, r.bottomright, 2)
                pygame.draw.line(surf, EMERG, r.bottomleft, r.topright, 2)
        # actual
        for c in self.cases.values():
            if c.kind == "emergency":
                col = EMERG
            else:
                col = TYPE_COL[c.stype]
            in_room = False
            for room in self.rooms:
                if room["case"] == c.name and room["state"] != "turnover":
                    in_room = True
            segs = []
            for k, a, b in c.segments:
                if a < self.now:
                    segs.append((k, a, min(b, self.now)))
            for k, a, b in segs:
                y = top + k * rh + rh * 0.5
                pygame.draw.rect(surf, col, (sx(a), y, max(1, sx(b) - sx(a)), rh * 0.42))
                if sx(b) - sx(a) > 34:
                    self.text(surf, c.name, (sx(a) + 4, y + rh * 0.21), self.tiny, (255, 255, 255), "midleft")
            if not c.cancelled and c.end < self.now and not in_room:      # turnover
                k = c.segments[-1][0]
                b = min(c.end + c.turnover, self.now)
                pygame.draw.rect(surf, TURN, (sx(c.end), top + k * rh + rh * 0.5, max(1, sx(b) - sx(c.end)), rh * 0.42))
            if c.kind == "emergency" and c.arrival <= self.now:
                # emergency wait tail
                w_end = min(c.start, self.now)
                if w_end - c.arrival > 1:
                    pygame.draw.line(surf, EMERG, (sx(c.arrival), top - 7), (sx(w_end), top - 7), 3)
                    if c.start <= self.now:
                        pygame.draw.line(surf, EMERG, (sx(c.start), top - 11), (sx(c.start), top - 3), 2)
            if c.kind == "emergency" and c.arrival <= self.now:
                pygame.draw.polygon(surf, EMERG, [(sx(c.arrival), top - 2), (sx(c.arrival) - 5, top - 11),
                                                  (sx(c.arrival) + 5, top - 11)])
        pygame.draw.line(surf, (231, 76, 60), (sx(self.now), top - 8), (sx(self.now), bottom), 2)

    def draw_legend(self, surf, right, y):
        # color key, right aligned
        items = [("short", TYPE_COL[0], "fill"), ("medium", TYPE_COL[1], "fill"), ("long", TYPE_COL[2], "fill"),
                 ("emergency", EMERG, "fill"), ("turnover", TURN, "fill"), ("planned", INK, "dash"),
                 ("now", (231, 76, 60), "line")]
        imgs = []
        width = 16 * (len(items) - 1)
        for item in items:
            img = self.small.render(item[0], True, INK)
            imgs.append(img)
            width += 14 + 5 + img.get_width()
        x = right - width
        for i in range(len(items)):
            label, col, kind = items[i]
            img = imgs[i]
            box = pygame.Rect(x, y + 2, 14, 12)
            if kind == "fill":
                pygame.draw.rect(surf, col, box, border_radius=3)
            elif kind == "dash":
                self._dashed_rect(surf, TYPE_COL[1], box)
            else:
                pygame.draw.line(surf, col, (box.centerx, box.y - 1), (box.centerx, box.bottom + 1), 2)
            surf.blit(img, img.get_rect(midleft=(box.right + 5, box.centery)))
            x = box.right + 5 + img.get_width() + 16

    def _dashed_rect(self, surf, col, r):
        for (ax, ay), (bx, by) in ((r.topleft, r.topright), (r.bottomleft, r.bottomright),
                                   (r.topleft, r.bottomleft), (r.topright, r.bottomright)):
            length = max(abs(bx - ax), abs(by - ay))
            for d in range(0, int(length), 8):
                e = min(d + 4, length)
                pygame.draw.line(surf, col, (lerp(ax, bx, d / length), lerp(ay, by, d / length)),
                                 (lerp(ax, bx, e / length), lerp(ay, by, e / length)), 2)

    def _center_dashes(self, surf, a, b):
        ax, ay = a
        bx, by = b
        length = max(1.0, math.hypot(bx - ax, by - ay))
        for d in range(0, int(length), 14):
            e = min(length, d + 7)
            pygame.draw.line(surf, FLOOR_LINE, (lerp(ax, bx, d / length), lerp(ay, by, d / length)),
                             (lerp(ax, bx, e / length), lerp(ay, by, e / length)), 2)

    def draw_corridor(self, surf):
        # main corridor + branches
        col = pygame.Rect(CORRIDOR_X - 13, LEFT.y + 44, 26, LEFT.h - 44)
        pygame.draw.rect(surf, FLOOR, col, border_radius=6)
        self._center_dashes(surf, (CORRIDOR_X, col.y + 8), (CORRIDOR_X, col.bottom - 8))
        # to hallway, recovery
        for y in (self.hall_y, self._recovery_y()):
            pygame.draw.rect(surf, FLOOR, (CORRIDOR_X, int(y) - 11, CENTER.x - CORRIDOR_X + 2, 22))
        # to queue lanes
        for lane in list(range(self.cfg.n_ors)) + ["emerg", "resume"]:
            y = self._lane_y(lane)
            pygame.draw.rect(surf, FLOOR, (LEFT.right - 10, y - 9, CORRIDOR_X - LEFT.right + 10, 18))
        y = self._cancel_y()          # cancelled strip
        pygame.draw.rect(surf, FLOOR, (LEFT.x + 8, y - 9, CORRIDOR_X - LEFT.x - 8, 18), border_radius=4)
        # staff door (cleaners)
        pygame.draw.rect(surf, STAFF, (CORRIDOR_X - 11, LEFT.bottom - 5, 22, 5), border_radius=2)
        img = self.tiny.render("CORRIDOR", True, FLOOR_LINE)
        img = pygame.transform.rotate(img, 90)
        surf.blit(img, img.get_rect(center=(CORRIDOR_X, (self._lane_y("resume") + self._recovery_y()) / 2)))

    def draw(self, surf):
        surf.fill(BG)
        self.draw_header(surf)
        self.draw_left(surf)
        self.draw_rooms(surf)
        self.draw_corridor(surf)
        self.draw_stats(surf)
        self.draw_gantt(surf)
        for name, tok in self.tokens.items():
            self.draw_token(surf, tok, label=name not in self.cancelled)
            if name in self.cancelled:
                pygame.draw.line(surf, EMERG, (tok.x - 7, tok.y - 7), (tok.x + 7, tok.y + 7), 3)
                pygame.draw.line(surf, EMERG, (tok.x - 7, tok.y + 7), (tok.x + 7, tok.y - 7), 3)
            elif name in self.resume_q:
                self.text(surf, f"OR{self.cases[name].segments[-1][0] + 1}", (tok.x, tok.y + 12),
                          self.small, RESUME, "midtop")
        # cleaners
        for cl in self.cleaners.values():
            if cl.moving:
                bob = abs(math.sin(self.real_time * 14)) * 2           # walking
                mop = 0.0
            else:
                bob = 0
                mop = math.sin(self.real_time * 7) * 4                   # mopping
            self.draw_person(surf, cl.x, cl.y - bob, STAFF, alpha=cl.alpha, mop=mop if mop else 0.001)
        if self.paused and self.now >= self.T:
            self.draw_summary(surf)

    def draw_summary(self, surf):
        # end of day card
        cfg = self.cfg
        res = self.model.result
        R = cfg.regular_end
        S = CENTER.inflate(-8, -8)
        shadow = pygame.Surface((S.w + 6, S.h + 6), pygame.SRCALPHA)
        pygame.draw.rect(shadow, (15, 23, 42, 35), shadow.get_rect(), border_radius=14)
        surf.blit(shadow, (S.x - 3, S.y))
        pygame.draw.rect(surf, PANEL, S, border_radius=12)
        pygame.draw.rect(surf, BORDER, S, 1, border_radius=12)
        head = pygame.Rect(S.x, S.y, S.w, 54)
        pygame.draw.rect(surf, (27, 50, 79), head, border_top_left_radius=12, border_top_right_radius=12)
        self.text(surf, f"Day summary  -  last OR free at {clock(self.T)}", (S.x + 18, S.y + 8), self.bold,
                  (255, 255, 255))
        self.text(surf, f"{cfg.n_ors} ORs  |  buffer {cfg.buffer:g} min  |  policy: {cfg.policy}  |  seed {self.seed}",
                  (S.x + 18, S.y + 31), self.small, (190, 205, 225))

        # tiles
        done = len(self.model.emergencies)
        for c in self.model.electives:
            if not c.cancelled:
                done += 1
        cancel_col = INK
        if res["n_cancelled"]:
            cancel_col = EMERG
        late_col = INK
        if res["n_late"]:
            late_col = TURN
        tiles = [
            ("Surgeries done", f"{done}", INK), ("Cancelled", f"{res['n_cancelled']}", cancel_col),
            ("Finished after 18:00", f"{res['n_late']}", late_col),
            ("Overtime (all ORs)", f"{res['overtime']:.0f} min", INK),
            ("Avg elective delay", min_text(res["delay_elective"]), INK),
            ("Avg emergency delay", min_text(res["delay_emergency"]), INK),
            ("Preemptions", f"{res['n_preemptions']}", RESUME),
            ("OR util. 08:00-18:00", f"{res['util_regular']:.1%}", (27, 79, 114)),
        ]
        gap, cols = 10, 4
        tw = (S.w - 36 - gap * (cols - 1)) / cols
        for i in range(len(tiles)):
            label, val, col = tiles[i]
            rr = i // cols
            cc = i % cols
            t = pygame.Rect(int(S.x + 18 + cc * (tw + gap)), S.y + 66 + rr * 66, int(tw), 56)
            pygame.draw.rect(surf, (246, 248, 251), t, border_radius=8)
            self.text(surf, label, (t.x + 10, t.y + 7), self.small, MUTED)
            self.text(surf, val, (t.x + 10, t.y + 24), self.bold, col)

        # per OR bars
        y = S.y + 66 + 2 * 66 + 6
        self.text(surf, "Utilisation per OR, 08:00-18:00", (S.x + 18, y), self.bold)
        x0, x1 = S.x + 70, S.right - 178
        rows_h = min(32, (S.bottom - 70 - (y + 28)) / cfg.n_ors)
        for k, mon in enumerate(self.model.room_mon):
            yy = y + 28 + k * rows_h
            surg = mon.integral(0, R, in_surgery) / R
            turn = mon.integral(0, R, is_turnover) / R
            over = mon.integral(R, max(R, self.T), busy)
            self.text(surf, f"OR {k + 1}", (S.x + 18, yy + 8), self.font, INK, "midleft")
            bar = pygame.Rect(x0, yy, x1 - x0, 16)
            pygame.draw.rect(surf, (230, 234, 240), bar, border_radius=4)
            ws = int(bar.w * min(1.0, surg))
            wt = int(bar.w * min(1.0, turn))
            pygame.draw.rect(surf, TYPE_COL[1], (bar.x, bar.y, ws, bar.h), border_top_left_radius=4,
                             border_bottom_left_radius=4)
            pygame.draw.rect(surf, TURN, (bar.x + ws, bar.y, wt, bar.h))
            self.text(surf, f"{surg + turn:.0%}", (x1 + 8, yy + 8), self.bold, INK, "midleft")
            if over > 0.5:
                self.text(surf, f"+{over:.0f} min overtime", (x1 + 56, yy + 8), self.small, TURN, "midleft")
            else:
                self.text(surf, "no overtime", (x1 + 56, yy + 8), self.small, MUTED, "midleft")
        # key
        ly = int(y + 28 + cfg.n_ors * rows_h + 4)
        x = S.x + 18
        for label, col in (("surgery", TYPE_COL[1]), ("turnover (cleaning)", TURN), ("idle", (230, 234, 240))):
            pygame.draw.rect(surf, col, (x, ly + 2, 12, 12), border_radius=3)
            x = self.text(surf, label, (x + 17, ly), self.small, MUTED).right + 16
        p30 = res["pct_delayed_30"]
        if not math.isnan(p30):
            self.text(surf, f"{p30:.0%} of the electives that were operated started more than 30 min after "
                            f"their planned time.", (S.x + 18, ly + 26), self.small, INK)
        pygame.draw.line(surf, BORDER, (S.x + 12, S.bottom - 28), (S.right - 12, S.bottom - 28))
        self.text(surf, "R or SPACE replay    N new day    P policy, 3 4 5 ORs, B buffer: same day, same patients",
                  (S.centerx, S.bottom - 14), self.small, MUTED, "center")

    # ---- keys ----
    def handle_key(self, key):
        cfg = self.cfg
        if key == pygame.K_SPACE:
            self.paused = not self.paused
            if not self.paused and self.now >= self.T + 15:
                self.seek(0.0)
        elif key == pygame.K_UP:
            self.speed_idx = min(self.speed_idx + 1, len(SPEEDS) - 1)
        elif key == pygame.K_DOWN:
            self.speed_idx = max(self.speed_idx - 1, 0)
        elif key == pygame.K_r:
            self.seek(0.0)
            self.paused = False
        elif key == pygame.K_n:
            self.load(cfg, int(np.random.default_rng().integers(0, 10000)))
            self.paused = False
        elif key == pygame.K_p:
            if cfg.policy == "preempt":
                new_policy = "next_gap"
            else:
                new_policy = "preempt"
            self.load(replace(cfg, policy=new_policy), self.seed, self.now)
        elif key == pygame.K_b:
            self.load(replace(cfg, buffer=other_buffer(cfg.buffer)), self.seed, self.now)
        elif key in (pygame.K_3, pygame.K_4, pygame.K_5):
            self.load(replace(cfg, n_ors=int(pygame.key.name(key))), self.seed, self.now)

    def busy_time(self, a, b):
        total = 0.0
        for m in self.model.room_mon:
            total += m.integral(a, b, busy)
        return total


def is_turnover(x):
    return (x == TURNOVER).astype(float)


def avg_text(v):
    if not v:
        return "-"
    return f"{np.mean(v):.1f} min"


def min_text(v):
    if math.isnan(v):
        return "-"
    return f"{v:.1f} min"


def other_buffer(b):
    if b == 15.0:
        return 30.0
    return 15.0


class Compare:
    # key C: preempt vs next_gap, same day
    TITLES = {"preempt": "preempt: an emergency interrupts the elective that started last",
              "next_gap": "next_gap: an emergency waits for the next OR that becomes free"}
    LOWER_IS_BETTER = ("Cancelled electives", "Finished after 18:00", "Preemptions",
                       "Avg elective start delay", "Avg emergency wait", "Overtime (all ORs)")

    def __init__(self, cfg, seed, speed_idx=3, start_at=0.0):
        self.speed_idx = speed_idx
        self.paused = False
        self.load(cfg, seed, start_at)

    def load(self, cfg, seed, start_at=0.0):
        self.cfg = cfg
        self.seed = seed
        self.views = []
        for p in ("preempt", "next_gap"):
            self.views.append(Animator(replace(cfg, policy=p), seed, self.speed_idx))
        self.T = max(self.views[0].T, self.views[1].T)
        tmax = max(self.views[0].tmax, self.views[1].tmax)
        for v in self.views:
            v.tmax = tmax              # same time axis
        self.ui = self.views[0]        # fonts
        self.seek(start_at)

    def seek(self, t):
        self.now = min(t, self.T + 15)
        for v in self.views:
            v.reset_state()
            v.advance_to(self.now)

    def step(self, dt):
        if not self.paused:
            self.now = min(self.now + dt * SPEEDS[self.speed_idx], self.T + 15)
            for v in self.views:
                v.advance_to(self.now)
            if self.now >= self.T + 15:
                self.paused = True

    def stats(self, v):
        R = v.cfg.regular_end
        t_reg = min(self.now, R)
        busy_reg = v.busy_time(0, t_reg)
        over = v.busy_time(R, max(R, self.now))
        util = 0.0
        if t_reg > 0:
            util = busy_reg / (v.cfg.n_ors * t_reg)
        return [("Surgeries completed", v.done, "{:.0f}"),
                ("Cancelled electives", v.n_cancel, "{:.0f}"),
                ("Finished after 18:00", v.n_late, "{:.0f}"),
                ("Preemptions", v.n_preempt, "{:.0f}"),
                ("Avg elective start delay", avg_or_nan(v.d_el), "{:.1f} min"),
                ("Avg emergency wait", avg_or_nan(v.d_em), "{:.1f} min"),
                ("Overtime (all ORs)", over, "{:.0f} min"),
                ("OR utilisation 08:00-18:00", util, "{:.1%}")]

    def draw(self, surf):
        ui = self.ui
        c = self.cfg
        surf.fill(BG)
        pygame.draw.rect(surf, (27, 50, 79), (0, 0, W, 60))
        ui.text(surf, "Policy comparison - same day, same patients", (18, 8), ui.bold, (255, 255, 255))
        ui.text(surf, "SimPy discrete-event simulation - event replay", (18, 32), ui.small, (190, 205, 225))
        info = (f"{c.n_ors} ORs  |  buffer {c.buffer:g} min  |  seed {self.seed}  |  "
                f"speed x{SPEEDS[self.speed_idx]} (sim-min/s)")
        if self.paused:
            info += "  |  PAUSED"
        ui.text(surf, info, (430, 10), ui.font, (255, 255, 255))
        ui.text(surf, "SPACE pause   UP/DOWN speed   3/4/5 ORs   B buffer   N new day   R restart   C back   ESC quit",
                (430, 34), ui.small, (190, 205, 225))
        if self.now > c.regular_end:
            col = (255, 200, 120)
        else:
            col = (255, 255, 255)
        ui.text(surf, clock(self.now), (W - 20, 30), ui.big, col, "midright")

        all_stats = [self.stats(self.views[0]), self.stats(self.views[1])]
        h = (H - 72 - 12 - 12) // 2
        for i in range(2):
            v = self.views[i]
            y = 72 + i * (h + 12)
            S = pygame.Rect(16, y, 300, h)
            ui.panel(surf, S, v.cfg.policy)
            if v.cfg.policy == "preempt":
                mark = EMERG
            else:
                mark = (230, 126, 34)
            pygame.draw.rect(surf, mark, (S.x + 1, S.y + 12, 4, 20), border_radius=2)
            if self.now < v.T:
                status = "so far"
            else:
                status = f"day ended {clock(v.T)}"
            ui.text(surf, status, (S.right - 14, S.y + 13), ui.small, MUTED, "topright")
            yy = S.y + 46
            for j in range(len(all_stats[i])):
                label, val, fmt = all_stats[i][j]
                other = all_stats[1 - i][j][1]
                # green = better
                better = False
                if label in self.LOWER_IS_BETTER and not math.isnan(val) and not math.isnan(other):
                    better = val < other - 1e-9
                ui.text(surf, label, (S.x + 14, yy), ui.font, MUTED)
                if math.isnan(val):
                    txt = "-"
                else:
                    txt = fmt.format(val)
                if better:
                    r = ui.text(surf, txt, (S.right - 14, yy), ui.bold, GOOD, "topright")
                    pygame.draw.circle(surf, GOOD, (r.x - 9, r.centery), 4)
                else:
                    ui.text(surf, txt, (S.right - 14, yy), ui.bold, INK, "topright")
                yy += 26
            ui.text(surf, "green = better of the two policies", (S.x + 14, S.bottom - 24), ui.small, MUTED)
            g = pygame.Rect(S.right + 12, y, W - 16 - S.right - 12, h)
            v.draw_gantt(surf, g, self.TITLES[v.cfg.policy], legend=(i == 0))
        if self.paused and self.now >= self.T:
            msg = "Both days finished  -  R or SPACE replay   N new day   C back to the normal view"
            img = ui.small.render(msg, True, (255, 255, 255))
            box = img.get_rect(center=(W // 2, 72 + h + 6)).inflate(24, 10)
            pygame.draw.rect(surf, (27, 50, 79), box, border_radius=8)
            surf.blit(img, img.get_rect(center=box.center))

    def handle_key(self, key):
        cfg = self.cfg
        if key == pygame.K_SPACE:
            self.paused = not self.paused
            if not self.paused and self.now >= self.T + 15:
                self.seek(0.0)
        elif key == pygame.K_UP:
            self.speed_idx = min(self.speed_idx + 1, len(SPEEDS) - 1)
        elif key == pygame.K_DOWN:
            self.speed_idx = max(self.speed_idx - 1, 0)
        elif key == pygame.K_r:
            self.seek(0.0)
            self.paused = False
        elif key == pygame.K_n:
            self.load(cfg, int(np.random.default_rng().integers(0, 10000)))
            self.paused = False
        elif key == pygame.K_b:
            self.load(replace(cfg, buffer=other_buffer(cfg.buffer)), self.seed, self.now)
        elif key in (pygame.K_3, pygame.K_4, pygame.K_5):
            self.load(replace(cfg, n_ors=int(pygame.key.name(key))), self.seed, self.now)


def avg_or_nan(v):
    if not v:
        return math.nan
    return float(np.mean(v))


def find_ffmpeg():
    # imageio-ffmpeg or system ffmpeg
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
        if exe is None:
            sys.exit("ffmpeg not found: install it with  sudo apt install ffmpeg  (or pip install imageio-ffmpeg)")
        return exe


def record(view, screen, path, fps=30, start=0.0, end=None, width=None, hold=4.0):
    # frames -> ffmpeg (mp4 / gif)
    ext = os.path.splitext(path)[1].lower()
    if ext not in (".mp4", ".gif"):
        sys.exit("--record needs a file name ending in .mp4 or .gif")
    if width is None:
        if ext == ".mp4":
            width = W
        else:
            width = 700
    scale = f"scale={width}:-2:flags=lanczos"
    if ext == ".mp4":
        out = ["-vf", scale, "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart"]
    else:
        out = ["-vf", f"{scale},split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];"
                      f"[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", "-loop", "0"]
    cmd = [find_ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(fps), "-i", "-"] + out + [path]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    view.seek(start)
    view.paused = False
    if end is None:
        end = view.T + 15
    end = min(end, view.T + 15)
    frames = 0
    held = 0
    while True:
        view.step(1.0 / fps)          # fixed time step
        view.draw(screen)
        if hasattr(pygame.image, "tobytes"):
            enc.stdin.write(pygame.image.tobytes(screen, "RGB"))
        else:
            enc.stdin.write(pygame.image.tostring(screen, "RGB"))
        frames += 1
        if view.now >= end - 1e-9:
            view.paused = True        # hold last frame
            held += 1
            if held >= hold * fps:
                break
        if frames % (fps * 5) == 0:
            print(f"  {clock(view.now)}  ({frames / fps:.0f} s of video)", flush=True)
    enc.stdin.close()
    if enc.wait() != 0:
        sys.exit("ffmpeg failed")
    print(f"saved {path}: {frames / fps:.1f} s, {os.path.getsize(path) / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser(description="2D animation of the OR scheduling SimPy model")
    ap.add_argument("--ors", type=int, default=4, choices=(3, 4, 5))
    ap.add_argument("--buffer", type=float, default=15.0)
    ap.add_argument("--policy", default="preempt", choices=("preempt", "next_gap"))
    ap.add_argument("--seed", type=int, default=66)
    ap.add_argument("--speed", type=int, default=3, help="index into SPEEDS %s" % SPEEDS)
    ap.add_argument("--screenshot", help="render one frame at --at minutes to this PNG and exit")
    ap.add_argument("--at", type=float, default=330.0)
    ap.add_argument("--compare", action="store_true", help="start in the policy comparison view (key C)")
    ap.add_argument("--record", metavar="FILE", help="record the replay to FILE (.mp4 or .gif) without a window")
    ap.add_argument("--fps", type=int, default=30, help="frames per second of the recording")
    ap.add_argument("--start", type=float, default=0.0, help="recording: first simulated minute (0 = 08:00)")
    ap.add_argument("--end", type=float, default=None, help="recording: last simulated minute (default: end of day)")
    ap.add_argument("--width", type=int, default=None, help="recording: video width in px (mp4 1400, gif 700)")
    ap.add_argument("--hold", type=float, default=4.0, help="recording: seconds the last picture stays on screen")
    args = ap.parse_args()

    cfg = Config(n_ors=args.ors, buffer=args.buffer, policy=args.policy)
    if args.screenshot or args.record:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("OR Scheduling - SimPy animation")
    anim = Animator(cfg, args.seed, args.speed)
    if args.compare:
        view = Compare(cfg, args.seed, args.speed)
    else:
        view = anim

    if args.record:
        record(view, screen, args.record, args.fps, args.start, args.end, args.width, args.hold)
        pygame.quit()
        return

    if args.screenshot:
        view.seek(args.at)
        view.paused = True
        view.step(0.0)
        view.draw(screen)
        pygame.image.save(screen, args.screenshot)
        pygame.quit()
        return

    timer = pygame.time.Clock()
    running = True
    while running:
        dt = timer.tick(60) / 1000.0
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_c:
                if view is anim:          # to compare view
                    view = Compare(anim.cfg, anim.seed, anim.speed_idx, anim.now)
                else:                     # back to normal
                    anim.speed_idx = view.speed_idx
                    anim.load(replace(view.cfg, policy=anim.cfg.policy), view.seed, view.now)
                    anim.paused = view.paused
                    view = anim
            elif event.type == pygame.KEYDOWN:
                view.handle_key(event.key)
        view.step(dt)
        view.draw(screen)
        pygame.display.flip()
    pygame.quit()


if __name__ == "__main__":
    main()
