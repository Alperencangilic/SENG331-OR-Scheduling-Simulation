# 2D animation of the OR model (pygame) - bonus part of the project.
# The SimPy model of or_sim.py runs live: every frame the animation clock moves forward and
# env.run(until=clock) processes all events up to that time. Then the picture is drawn from
# the model's state (OR status, waiting lists, monitors).
# Animasyon kendi verisini üretmez; ekrandaki her şey ORSuite'in o anki durumundan çizilir.
#
# Run:  python animation.py
# Keys: SPACE pause, UP/DOWN speed, P policy, 3/4/5 ORs, B buffer 15/30, N new day, R restart, ESC quit
import math

import pygame

from or_sim import DAY_END, Config, ORSuite, clock, mean

WIDTH, HEIGHT = 1240, 780
SPEEDS = [2, 5, 10, 20, 40]          # simulated minutes per real second
LAST_MINUTE = 780                    # time axis ends at 21:00

WHITE = (255, 255, 255)
BLACK = (40, 40, 40)
GREY = (170, 170, 170)
LIGHT = (236, 239, 243)
DARK = (30, 50, 75)
BLUE = (46, 134, 193)
RED = (220, 70, 60)
ORANGE = (240, 170, 60)
PURPLE = (140, 80, 170)


def status_color(status, s):
    # mavi = elektif ameliyat, kırmızı = acil ameliyat, turuncu = temizlik, gri = boş
    if status == "turnover":
        return ORANGE
    if status == "surgery" and s.kind == "emergency":
        return RED
    if status == "surgery":
        return BLUE
    return GREY


class Animation:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("OR Scheduling - SimPy animation")
        self.font = pygame.font.SysFont("arial", 16)
        self.bold = pygame.font.SysFont("arial", 16, bold=True)
        self.small = pygame.font.SysFont("arial", 13)
        self.big = pygame.font.SysFont("arial", 36, bold=True)
        self.cfg = Config()
        self.seed = 15                   # same day as section 5 of the notebook
        self.speed = 2
        self.restart()

    def restart(self):
        """New model with the current settings, clock back to 08:00."""
        # Bir ayar değişince (P, B, 3/4/5, N) model sıfırdan kurulur, aynı gün yeniden başlar.
        self.model = ORSuite(self.cfg, self.seed)
        self.paused = False
        self.day_over = False

    def advance(self, seconds):
        """Move the clock forward and let SimPy process the events up to the new time."""
        if self.paused or self.day_over:
            return
        env = self.model.env
        # env.run(until=...) bu zamana kadar olan tüm olayları işler ve orada durur.
        until = env.now + SPEEDS[self.speed] * seconds
        if until > env.now:
            env.run(until=until)
        # Gün sonunu kendimiz kontrol ediyoruz: her ameliyat bitti/iptal edildi ve tüm OR'lar boş.
        m = self.model
        all_done = all(s.cancelled or not math.isnan(s.end) for s in m.electives + m.emergencies)
        if all_done and m.status.count("idle") == self.cfg.n_ors:     # every OR is free
            self.day_over = True

    # ---------- drawing ----------
    def text(self, value, x, y, font=None, color=BLACK):
        self.screen.blit((font or self.font).render(str(value), True, color), (x, y))

    def panel(self, x, y, w, h, title):
        pygame.draw.rect(self.screen, WHITE, (x, y, w, h), border_radius=8)
        self.text(title, x + 12, y + 8, self.bold)

    def draw(self):
        # Her karede ekran baştan çizilir: başlık, kuyruklar, OR'lar, istatistikler, çizelge.
        self.screen.fill(LIGHT)
        self.draw_header()
        self.draw_queues(16, 76)
        self.draw_rooms(328, 76)
        self.draw_stats(860, 76)
        self.draw_timeline(16, 458)
        pygame.display.flip()

    def draw_header(self):
        pygame.draw.rect(self.screen, DARK, (0, 0, WIDTH, 64))
        self.text("Hospital Operating Room Scheduling - SimPy", 16, 8, self.bold, WHITE)
        info = (f"{self.cfg.n_ors} ORs  |  buffer {self.cfg.buffer} min  |  policy: {self.cfg.policy}"
                f"  |  day {self.seed}  |  speed x{SPEEDS[self.speed]}")
        if self.paused:
            info += "  |  PAUSED"
        if self.day_over:
            info += "  |  DAY OVER"
        self.text(info, 16, 28, self.small, WHITE)
        self.text("SPACE pause   UP/DOWN speed   P policy   3/4/5 ORs   B buffer   N new day   R restart   ESC quit",
                  16, 44, self.small, GREY)
        self.text(clock(self.model.env.now), WIDTH - 120, 10, self.big, WHITE)

    def draw_queues(self, x, y):
        m = self.model
        self.panel(x, y, 300, 370, "Waiting patients")
        groups = [("Emergency queue", m.waiting_emergency, RED),
                  ("Elective queue", m.waiting_elective, BLUE),
                  ("Resume queue (preempted)", m.waiting_resume, PURPLE)]
        gy = y + 40
        for title, queue, color in groups:
            self.text(f"{title}: {len(queue)}", x + 12, gy)
            for i, s in enumerate(queue[:8]):              # en fazla 8 hasta kutusu (2 satır x 4)
                cx = x + 12 + (i % 4) * 70
                cy = gy + 24 + (i // 4) * 32
                label = s.name if s.kind == "emergency" else f"{s.name} OR{s.room + 1}"
                pygame.draw.rect(self.screen, color, (cx, cy, 64, 26), border_radius=6)
                self.text(label, cx + 6, cy + 5, self.small, WHITE)
            gy += 108

    def draw_rooms(self, x, y):
        m = self.model
        now = m.env.now
        self.panel(x, y, 520, 370, "Operating rooms")
        for k in range(self.cfg.n_ors):
            bx = x + 12 + (k % 2) * 252
            by = y + 38 + (k // 2) * 110
            status, s = m.status[k], m.patient[k]
            color = status_color(status, s)
            pygame.draw.rect(self.screen, LIGHT, (bx, by, 244, 102), border_radius=8)
            pygame.draw.rect(self.screen, color, (bx, by, 244, 102), 3, border_radius=8)
            self.text(f"OR {k + 1}", bx + 10, by + 8, self.bold)
            self.text(status.upper(), bx + 150, by + 10, self.small, color)
            if status == "surgery":
                self.text(f"{s.name} ({s.kind})", bx + 10, by + 34)
            if status == "turnover":
                self.text(f"cleaning after {s.name}", bx + 10, by + 34)
            if status != "idle":
                self.text(f"since {clock(m.since[k])}", bx + 10, by + 56, self.small)
            # şimdiye kadarki doluluk = B_k(t) eğrisinin alanı / geçen süre
            busy = m.B[k].area(0, now) / now if now > 0 else 0
            self.text(f"busy so far: {busy:.0%}", bx + 10, by + 78, self.small)

    def draw_stats(self, x, y):
        m = self.model
        now = m.env.now
        self.panel(x, y, 364, 370, "Statistics so far")
        started = [s for s in m.electives if not math.isnan(s.start)]
        finished = [s for s in m.electives + m.emergencies if not math.isnan(s.end)]
        delay = mean([s.start - s.arrival for s in started])
        util = m.busy_ors.area(0, now) / (self.cfg.n_ors * now) if now > 0 else 0
        lines = [("Electives on today's plan", len(m.electives)),
                 ("Emergencies arrived", sum(s.arrival <= now for s in m.emergencies)),
                 ("Surgeries finished", len(finished)),
                 ("Finished after 18:00", sum(s.end > DAY_END for s in finished)),
                 ("Cancelled electives", sum(s.cancelled for s in m.electives)),
                 ("Preemptions", m.preemptions),
                 ("Avg elective start delay", "-" if not started else f"{delay:.1f} min"),
                 ("OR utilisation so far", f"{util:.0%}")]
        for i, (name, value) in enumerate(lines):
            self.text(name, x + 12, y + 36 + 22 * i)
            self.text(value, x + 260, y + 36 + 22 * i, self.bold)
        self.draw_chart(x + 12, y + 226, 340, 112)

    def draw_chart(self, x, y, w, h):
        """B(t) and Q(t) from the monitors, 08:00 until now."""
        m = self.model
        top = 6                                   # y axis 0..6
        sx, sy = w / LAST_MINUTE, h / top
        pygame.draw.rect(self.screen, LIGHT, (x, y, w, h))
        pygame.draw.line(self.screen, GREY, (x + DAY_END * sx, y), (x + DAY_END * sx, y + h))
        series = [(m.busy_ors, BLACK, "B(t)"), (m.Q_elective, BLUE, "Q elective"),
                  (m.Q_emergency, RED, "Q emergency"), (m.Q_resume, PURPLE, "Q resume")]
        for i, (monitor, color, label) in enumerate(series):
            # basamak çizgisi: her değişim anında önce eski değerde, sonra yeni değerde bir nokta
            points = []
            value = 0
            for t, v in zip(monitor.times, monitor.values):
                points.append((x + t * sx, y + h - min(value, top) * sy))
                points.append((x + t * sx, y + h - min(v, top) * sy))
                value = v
            points.append((x + m.env.now * sx, y + h - min(value, top) * sy))
            pygame.draw.lines(self.screen, color, False, points, 2)
            self.text(label, x + i * 85, y + h + 4, self.small, color)

    def draw_timeline(self, x, y):
        m = self.model
        now = m.env.now
        self.panel(x, y, 1208, 306, "Schedule: planned (outline, upper) and actual (filled, lower)")
        left, top, row = x + 70, y + 40, 46
        sx = (1208 - 90) / LAST_MINUTE
        for t in range(0, LAST_MINUTE + 1, 60):             # hour grid
            pygame.draw.line(self.screen, LIGHT, (left + t * sx, top), (left + t * sx, top + 5 * row))
            self.text(clock(t), left + t * sx - 16, top + 5 * row + 4, self.small)
        for k in range(self.cfg.n_ors):
            self.text(f"OR {k + 1}", x + 14, top + k * row + 14)
        for s in m.electives:                                # planned slots
            color = RED if s.cancelled else GREY
            px, py = left + s.arrival * sx, top + s.room * row
            pygame.draw.rect(self.screen, color, (px, py + 4, s.planned * sx, 16), 1)
            self.text(s.name + (" cancelled" if s.cancelled else ""), px + 3, py + 5, self.small, color)
        # henüz bitmemiş dönem de "şu an"a kadar çizilir
        periods = list(m.periods)                            # finished periods + current ones
        for k in range(self.cfg.n_ors):
            if m.status[k] != "idle":
                periods.append((k, m.since[k], now, m.status[k], m.patient[k]))
        for k, a, b, status, s in periods:
            px, py = left + a * sx, top + k * row
            pygame.draw.rect(self.screen, status_color(status, s), (px, py + 22, (b - a) * sx, 20))
            if status == "surgery" and (b - a) * sx > 26:
                self.text(s.name, px + 3, py + 24, self.small, WHITE)
        # siyah dikey çizgi = 18:00, kırmızı dikey çizgi = şu anki saat
        pygame.draw.line(self.screen, BLACK, (left + DAY_END * sx, top), (left + DAY_END * sx, top + 5 * row), 2)
        pygame.draw.line(self.screen, RED, (left + now * sx, top), (left + now * sx, top + 5 * row), 2)

    # ---------- main loop ----------
    def key(self, key):
        """Handle one key. Returns False to quit."""
        if key == pygame.K_ESCAPE:
            return False
        if key == pygame.K_SPACE:
            self.paused = not self.paused
        elif key == pygame.K_UP:
            self.speed = min(self.speed + 1, len(SPEEDS) - 1)
        elif key == pygame.K_DOWN:
            self.speed = max(self.speed - 1, 0)
        elif key == pygame.K_r:
            self.restart()
        elif key == pygame.K_n:
            self.seed += 1
            self.restart()
        elif key == pygame.K_p:
            self.cfg.policy = "next_gap" if self.cfg.policy == "preempt" else "preempt"
            self.restart()
        elif key == pygame.K_b:
            self.cfg.buffer = 30 if self.cfg.buffer == 15 else 15
            self.restart()
        elif key in (pygame.K_3, pygame.K_4, pygame.K_5):
            self.cfg.n_ors = key - pygame.K_0
            self.restart()
        return True

    def run(self):
        timer = pygame.time.Clock()
        running = True
        # Saniyede 30 kare: tuşları oku -> modeli ilerlet -> ekranı çiz.
        while running:
            seconds = timer.tick(30) / 1000
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                if event.type == pygame.KEYDOWN and not self.key(event.key):
                    running = False
            self.advance(seconds)
            self.draw()
        pygame.quit()


if __name__ == "__main__":
    Animation().run()
