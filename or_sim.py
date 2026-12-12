# OR scheduling - SimPy model
# time unit: minutes, t=0 is 08:00, t=600 is 18:00
from dataclasses import dataclass, field, replace
import math

import numpy as np
import pandas as pd
import simpy
from scipy import stats as st

# ===== constants =====
DAY_START = 8 * 60          # 08:00
TYPE_NAMES = ("short", "medium", "long")

# request priorities
PRIO_EMERGENCY = 0
PRIO_RESUME = 1
PRIO_ELECTIVE = 2

# OR states
IDLE, SURGERY, TURNOVER = 0, 1, 2

POLICIES = ("preempt", "next_gap")


def clock(t):
    m = int(round(DAY_START + t))
    return f"{m // 60:02d}:{m % 60:02d}"


# ===== config =====
@dataclass
class Config:
    # factors
    n_ors: int = 4
    buffer: float = 15.0
    policy: str = "preempt"
    # electives
    electives_min: int = 8
    electives_max: int = 12
    type_probs: tuple = (0.3, 0.4, 0.3)
    type_means: tuple = (60.0, 120.0, 180.0)
    type_cv: float = 0.30
    # turnover, emergencies
    turnover: tuple = (15.0, 25.0, 35.0)      # triangular
    emerg_interarrival: float = 180.0         # exponential mean
    emerg_mean: float = 90.0
    emerg_sd: float = 45.0
    # day end, cancel rule
    regular_end: float = 600.0                # 18:00
    overtime_tolerance: float = 30.0          # cancel limit 18:30


# ===== cases and inputs =====
@dataclass
class Case:
    name: str
    kind: str                  # elective / emergency
    stype: int                 # 0 short, 1 medium, 2 long, -1 emergency
    duration: float            # real duration
    turnover: float
    planned_dur: float         # type mean
    room: int = -1
    planned_start: float = math.nan
    arrival: float = math.nan
    start: float = math.nan
    end: float = math.nan
    cancelled: bool = False
    preemptions: int = 0
    segments: list = field(default_factory=list)   # (room, start, end)


def lognormal_params(mean, sd):
    sigma2 = math.log(1.0 + (sd / mean) ** 2)
    return math.log(mean) - sigma2 / 2.0, math.sqrt(sigma2)


def generate_day(cfg, seed):
    # two streams -> common random numbers
    seeds = np.random.SeedSequence(seed).spawn(2)
    rng_el = np.random.default_rng(seeds[0])
    rng_em = np.random.default_rng(seeds[1])

    electives = []
    n = int(rng_el.integers(cfg.electives_min, cfg.electives_max + 1))
    for i in range(n):
        stype = int(rng_el.choice(3, p=cfg.type_probs))
        mean = cfg.type_means[stype]
        mu, sigma = lognormal_params(mean, cfg.type_cv * mean)
        duration = float(rng_el.lognormal(mu, sigma))
        turnover = float(rng_el.triangular(*cfg.turnover))
        electives.append(Case(f"C{i + 1:02d}", "elective", stype, duration, turnover, mean))

    emergencies = []
    mu, sigma = lognormal_params(cfg.emerg_mean, cfg.emerg_sd)
    t = 0.0
    while True:
        t += float(rng_em.exponential(cfg.emerg_interarrival))
        if t >= cfg.regular_end:          # only 08-18
            break
        duration = float(rng_em.lognormal(mu, sigma))
        turnover = float(rng_em.triangular(*cfg.turnover))
        case = Case(f"E{len(emergencies) + 1}", "emergency", -1, duration, turnover, cfg.emerg_mean)
        case.arrival = t
        emergencies.append(case)
    return electives, emergencies


def build_schedule(electives, cfg):
    # greedy: OR with earliest free time
    free = [0.0] * cfg.n_ors
    for c in electives:
        k = free.index(min(free))
        c.room = k
        c.planned_start = free[k]
        c.arrival = free[k]
        free[k] += c.planned_dur + cfg.buffer
    return electives


# ===== monitor =====
class StepMonitor:
    # X(t) step function
    def __init__(self, env, initial=0):
        self.env = env
        self.t = [0.0]
        self.x = [initial]

    def set(self, value):
        if self.env.now == self.t[-1]:
            self.x[-1] = value
        else:
            self.t.append(self.env.now)
            self.x.append(value)

    def add(self, delta):
        self.set(self.x[-1] + delta)

    def integral(self, a, b, f=None):
        # area of f(X) on [a, b]
        t = np.array(self.t + [max(b, self.t[-1])])
        x = np.array(self.x, dtype=float)
        if f is not None:
            x = f(x)
        lo = np.clip(t[:-1], a, b)
        hi = np.clip(t[1:], a, b)
        return float(np.dot(x, hi - lo))

    def time_average(self, T, f=None):
        if T <= 0:
            return 0.0
        return self.integral(0.0, T, f) / T


def busy(x):
    return (x > 0).astype(float)


def in_surgery(x):
    return (x == SURGERY).astype(float)


# ===== model =====
class ORModel:
    def __init__(self, cfg=Config(), seed=0, trace=False):
        self.cfg = cfg
        self.seed = seed
        self.env = simpy.Environment()
        env = self.env

        # one resource per OR
        self.rooms = [simpy.PreemptiveResource(env, capacity=1) for _ in range(cfg.n_ors)]
        self.state = [IDLE] * cfg.n_ors
        self.current = [None] * cfg.n_ors

        self.electives, self.emergencies = generate_day(cfg, seed)
        build_schedule(self.electives, cfg)

        # monitors
        self.q_elective = StepMonitor(env)
        self.q_elective_room = [StepMonitor(env) for _ in range(cfg.n_ors)]
        self.q_emergency = StepMonitor(env)
        self.q_resume = StepMonitor(env)
        self.in_system = StepMonitor(env)
        self.room_mon = [StepMonitor(env, IDLE) for _ in range(cfg.n_ors)]

        self.resume_waits = []
        self.n_preemptions = 0
        self.trace = [] if trace else None     # for animation

    def log(self, ev, case, room=None, **info):
        if self.trace is not None:
            self.trace.append(dict(t=self.env.now, ev=ev, case=case.name, kind=case.kind,
                                   stype=case.stype, room=room, **info))

    def set_room(self, k, state, case=None):
        self.state[k] = state
        self.current[k] = case
        self.room_mon[k].set(state)

    def preempt_target(self):
        # idle OR first
        for k in range(self.cfg.n_ors):
            if self.rooms[k].count == 0:
                return k
        # else elective started last
        target = None
        for k in range(self.cfg.n_ors):
            c = self.current[k]
            if self.state[k] == SURGERY and c.kind == "elective":
                if target is None or c.start > self.current[target].start:
                    target = k
        return target

    def elective(self, case):
        env = self.env
        k = case.room
        room = self.rooms[k]

        # ElectiveReady
        yield env.timeout(case.planned_start)
        self.q_elective.add(1)
        self.q_elective_room[k].add(1)
        self.in_system.add(1)
        self.log("ready", case, k, planned=case.planned_start)

        req = room.request(priority=PRIO_ELECTIVE, preempt=False)
        yield req
        self.q_elective.add(-1)
        self.q_elective_room[k].add(-1)

        # Cancel (overrun check)
        if env.now + case.planned_dur > self.cfg.regular_end + self.cfg.overtime_tolerance:
            case.cancelled = True
            self.in_system.add(-1)
            self.log("cancel", case, k)
            room.release(req)
            return

        # StartElective
        case.start = env.now
        remaining = case.duration
        while True:
            self.set_room(k, SURGERY, case)
            self.log("start", case, k, end=env.now + remaining, resumed=case.preemptions > 0)
            t0 = env.now
            try:
                yield env.timeout(remaining)       # EndSurgery
                case.segments.append((k, t0, env.now))
                break
            except simpy.Interrupt:
                # Preempt
                case.segments.append((k, t0, env.now))
                remaining -= env.now - t0
                case.preemptions += 1
                self.n_preemptions += 1
                self.q_resume.add(1)
                self.log("preempted", case, k, remaining=remaining)
                t_wait = env.now
                req = room.request(priority=PRIO_RESUME, preempt=False)
                yield req                          # ResumeElective
                self.q_resume.add(-1)
                self.resume_waits.append(env.now - t_wait)

        case.end = env.now
        self.in_system.add(-1)
        self.log("end", case, k)

        # EndTurnover
        self.set_room(k, TURNOVER, case)
        self.log("turnover", case, k, end=env.now + case.turnover)
        yield env.timeout(case.turnover)
        self.set_room(k, IDLE)
        self.log("free", case, k)
        room.release(req)

    def emergency(self, case):
        env = self.env
        self.q_emergency.add(1)
        self.in_system.add(1)
        self.log("arrive", case)

        k = None
        if self.cfg.policy == "preempt":
            k = self.preempt_target()

        if k is not None:
            # preempt policy
            req = self.rooms[k].request(priority=PRIO_EMERGENCY, preempt=True)
            yield req
        else:
            # next gap: first free OR
            reqs = [r.request(priority=PRIO_EMERGENCY, preempt=False) for r in self.rooms]
            yield env.any_of(reqs)
            for i in range(len(reqs)):
                if reqs[i].triggered:
                    k = i
                    break
            for i in range(len(reqs)):
                if i != k:
                    if reqs[i].triggered:
                        self.rooms[i].release(reqs[i])
                    else:
                        reqs[i].cancel()
            req = reqs[k]

        # StartEmergency
        self.q_emergency.add(-1)
        case.room = k
        case.start = env.now
        self.set_room(k, SURGERY, case)
        self.log("start", case, k, end=env.now + case.duration, resumed=False)
        yield env.timeout(case.duration)           # EndSurgery
        case.segments.append((k, case.start, env.now))
        case.end = env.now
        self.in_system.add(-1)
        self.log("end", case, k)

        self.set_room(k, TURNOVER, case)
        self.log("turnover", case, k, end=env.now + case.turnover)
        yield env.timeout(case.turnover)           # EndTurnover
        self.set_room(k, IDLE)
        self.log("free", case, k)
        self.rooms[k].release(req)

    def emergency_source(self):
        # EmergencyArrival
        for case in self.emergencies:
            yield self.env.timeout(case.arrival - self.env.now)
            self.env.process(self.emergency(case))

    def run(self):
        for case in self.electives:
            self.env.process(self.elective(case))
        self.env.process(self.emergency_source())
        self.env.run()
        return self.summary()

    def summary(self):
        cfg = self.cfg
        T = self.env.now           # day end
        R = cfg.regular_end
        done_el = [c for c in self.electives if not c.cancelled]
        emerg = self.emergencies
        all_done = done_el + emerg

        res = {}
        res["n_elective"] = len(self.electives)
        res["n_emergency"] = len(emerg)
        res["n_cancelled"] = sum(c.cancelled for c in self.electives)
        res["n_preemptions"] = self.n_preemptions
        # delay in queue
        res["delay_elective"] = mean([c.start - c.planned_start for c in done_el])
        res["delay_emergency"] = mean([c.start - c.arrival for c in emerg])
        res["delay_resume"] = mean(self.resume_waits)
        # time in system
        res["tis_elective"] = mean([c.end - c.arrival for c in done_el])
        res["tis_emergency"] = mean([c.end - c.arrival for c in emerg])
        res["tis_all"] = mean([c.end - c.arrival for c in all_done])
        # time-avg numbers
        res["Lq_elective"] = self.q_elective.time_average(T)
        res["Lq_emergency"] = self.q_emergency.time_average(T)
        res["Lq_resume"] = self.q_resume.time_average(T)
        res["L_system"] = self.in_system.time_average(T)
        # project outputs
        res["n_late"] = sum(c.end > R for c in all_done)
        res["n_late_elective"] = sum(c.end > R for c in done_el)
        res["n_late_emergency"] = sum(c.end > R for c in emerg)
        res["pct_delayed_30"] = mean([(c.start - c.planned_start) > 30 for c in done_el])
        # utilisation (surgery + turnover)
        n = cfg.n_ors
        res["util_regular"] = sum(m.integral(0, R, busy) for m in self.room_mon) / (n * R)
        res["util_surgery_regular"] = sum(m.integral(0, R, in_surgery) for m in self.room_mon) / (n * R)
        res["util_day"] = sum(m.integral(0, T, busy) for m in self.room_mon) / (n * T)
        res["overtime"] = sum(m.integral(R, max(R, T), busy) for m in self.room_mon)
        res["day_end"] = T
        for k in range(n):
            res[f"util_OR{k + 1}"] = self.room_mon[k].integral(0, R, busy) / R
        return res


def mean(values):
    if len(values) == 0:
        return math.nan
    return float(np.mean(values))


def run_day(cfg=Config(), seed=0, trace=False):
    model = ORModel(cfg, seed, trace)
    model.result = model.run()
    return model


# ===== replications =====
def run_replications(cfg, n, base_seed=2025):
    # day i -> seed 2025+i
    rows = [run_day(cfg, base_seed + i).result for i in range(n)]
    return pd.DataFrame(rows)


def mean_ci(x, conf=0.95):
    # mean, t half-width, n
    x = np.array(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return math.nan, math.nan, 0
    if n == 1:
        return float(x[0]), math.nan, 1
    h = st.t.ppf(0.5 + conf / 2, n - 1) * x.std(ddof=1) / math.sqrt(n)
    return float(x.mean()), float(h), n


def required_replications(s, beta, n0, conf=0.95, n_max=100000):
    # smallest n with half-width <= beta
    n = max(n0, 2)
    while n < n_max and st.t.ppf(0.5 + conf / 2, n - 1) * s / math.sqrt(n) > beta:
        n += 1
    return n


if __name__ == "__main__":
    m = run_day(Config(), seed=1)
    for key, val in m.result.items():
        print(key, val)
