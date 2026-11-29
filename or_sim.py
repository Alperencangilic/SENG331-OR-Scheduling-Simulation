"""
Hospital Operating Room (OR) Scheduling -- discrete-event simulation with SimPy.
SENG 331 Term Project, Project 11.

Time unit is minutes and t = 0 corresponds to 08:00 (start of the regular OR day).
The regular day ends at t = 600 (18:00).

The same module is used by the Jupyter notebook (analysis) and by animation.py
(2D pygame animation, bonus part).
"""
from dataclasses import dataclass, field, replace
import math

import numpy as np
import simpy
from scipy import stats as st

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
DAY_START_CLOCK = 8 * 60            # 08:00 expressed as minutes after midnight
TYPE_NAMES = ("short", "medium", "long")

# Request priorities (smaller number = served first)
PRIO_EMERGENCY = 0
PRIO_RESUME = 1                     # a preempted elective waiting to continue
PRIO_ELECTIVE = 2

# OR states
IDLE, SURGERY, TURNOVER = 0, 1, 2

POLICIES = ("preempt", "next_gap")


def clock(t):
    """Simulation minute -> 'HH:MM' wall-clock string."""
    m = int(round(DAY_START_CLOCK + t))
    return f"{m // 60:02d}:{m % 60:02d}"


# ----------------------------------------------------------------------------
# Configuration (input parameters + controllable factors)
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    # --- controllable factors -------------------------------------------
    n_ors: int = 4                   # number of operating rooms (factor: 3, 5)
    buffer: float = 15.0             # planned gap between consecutive cases (factor: 15, 30)
    policy: str = "preempt"          # emergency policy (factor: "preempt", "next_gap")
    # --- elective case list ---------------------------------------------
    electives_min: int = 8           # elective cases per day ~ DiscreteUniform(8, 12)
    electives_max: int = 12
    type_probs: tuple = (0.3, 0.4, 0.3)        # P(short), P(medium), P(long)
    type_means: tuple = (60.0, 120.0, 180.0)   # lognormal means (minutes)
    type_cv: float = 0.30                      # coefficient of variation of durations
    # --- turnover / emergencies -----------------------------------------
    turnover: tuple = (15.0, 25.0, 35.0)       # triangular(min, mode, max)
    emerg_interarrival: float = 180.0          # exponential mean (2-4 h -> 3 h)
    emerg_mean: float = 90.0                   # emergency surgery ~ lognormal(90, 45)
    emerg_sd: float = 45.0
    # --- day / cancellation rule ----------------------------------------
    regular_end: float = 600.0                 # 18:00
    overtime_tolerance: float = 30.0           # cancel if expected finish > 18:30

    def __post_init__(self):
        if self.policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}")

    @property
    def cancel_limit(self):
        return self.regular_end + self.overtime_tolerance


# ----------------------------------------------------------------------------
# Entities
# ----------------------------------------------------------------------------
@dataclass
class Case:
    cid: int
    name: str
    kind: str                       # "elective" or "emergency"
    stype: int                      # 0/1/2 = short/medium/long, -1 = emergency
    duration: float                 # actual (sampled) surgery duration
    turnover: float                 # turnover time after this case
    planned_dur: float              # duration assumed by the planner (type mean)
    room: int = -1                  # OR index (planned for electives, actual for emergencies)
    seq: int = -1                   # position in the OR's planned sequence
    planned_start: float = math.nan
    arrival: float = math.nan       # time the patient is ready / arrives
    start: float = math.nan         # first time surgery started
    end: float = math.nan           # time surgery finished
    cancelled: bool = False
    preemptions: int = 0
    suspended: float = 0.0          # total time suspended because of preemptions
    segments: list = field(default_factory=list)   # [(room, start, end), ...]


def lognormal_params(mean, sd):
    """(mu, sigma) of the underlying normal so that the lognormal has the given mean/sd."""
    sigma2 = math.log(1.0 + (sd / mean) ** 2)
    return math.log(mean) - sigma2 / 2.0, math.sqrt(sigma2)


def generate_day(cfg, seed):
    """Sample all random inputs of one day up front.

    Two independent random streams are used (elective list, emergencies) and every
    case gets its own durations at creation, so scenarios that differ only in
    n_ors / buffer / policy see exactly the same patients (common random numbers).
    """
    rng_el, rng_em = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))

    electives = []
    n = int(rng_el.integers(cfg.electives_min, cfg.electives_max + 1))
    for i in range(n):
        stype = int(rng_el.choice(3, p=cfg.type_probs))
        mean = cfg.type_means[stype]
        mu, sigma = lognormal_params(mean, cfg.type_cv * mean)
        electives.append(Case(
            cid=i, name=f"C{i + 1:02d}", kind="elective", stype=stype,
            duration=float(rng_el.lognormal(mu, sigma)),
            turnover=float(rng_el.triangular(*cfg.turnover)),
            planned_dur=mean))

    emergencies = []
    mu, sigma = lognormal_params(cfg.emerg_mean, cfg.emerg_sd)
    t = 0.0
    while True:
        t += float(rng_em.exponential(cfg.emerg_interarrival))
        if t >= cfg.regular_end:           # emergencies arrive during regular hours
            break
        j = len(emergencies)
        emergencies.append(Case(
            cid=100 + j, name=f"E{j + 1}", kind="emergency", stype=-1,
            duration=float(rng_em.lognormal(mu, sigma)),
            turnover=float(rng_em.triangular(*cfg.turnover)),
            planned_dur=cfg.emerg_mean, arrival=t))
    return electives, emergencies


def build_schedule(electives, cfg):
    """Daily elective plan: greedy list scheduling.

    Cases are taken in list order and placed in the OR whose planned sequence ends
    earliest. Inside an OR: planned_start(next) = planned_start(prev) + planned_dur(prev) + buffer.
    The first case of every OR is planned at 08:00.
    """
    free = [0.0] * cfg.n_ors
    count = [0] * cfg.n_ors
    for c in electives:
        k = min(range(cfg.n_ors), key=lambda r: free[r])
        c.room, c.seq, c.planned_start = k, count[k], free[k]
        c.arrival = c.planned_start          # patient is ready at the planned time
        count[k] += 1
        free[k] += c.planned_dur + cfg.buffer
    return electives


# ----------------------------------------------------------------------------
# Statistics: piecewise-constant (time-weighted) monitor
# ----------------------------------------------------------------------------
class StepMonitor:
    """Records X(t) for a piecewise-constant quantity (queue length, OR state, ...)."""

    def __init__(self, env, initial=0):
        self.env = env
        self.t = [0.0]
        self.x = [initial]

    @property
    def value(self):
        return self.x[-1]

    def set(self, value):
        now = self.env.now
        if now == self.t[-1]:
            self.x[-1] = value               # zero-length step: overwrite
        else:
            self.t.append(now)
            self.x.append(value)

    def add(self, delta):
        self.set(self.x[-1] + delta)

    def integral(self, a, b, f=None):
        """Integral of f(X(t)) over [a, b]."""
        t = np.asarray(self.t + [max(b, self.t[-1])])
        x = np.asarray(self.x, dtype=float)
        if f is not None:
            x = f(x)
        lo = np.clip(t[:-1], a, b)
        hi = np.clip(t[1:], a, b)
        return float(np.dot(x, hi - lo))

    def time_average(self, T, f=None):
        return self.integral(0.0, T, f) / T if T > 0 else 0.0

    def max(self):
        return max(self.x)


def _busy(x):
    return (x > 0).astype(float)


def _in_surgery(x):
    return (x == SURGERY).astype(float)


# ----------------------------------------------------------------------------
# SimPy model
# ----------------------------------------------------------------------------
class ORModel:
    """One simulated OR day.

    Resources : one simpy.PreemptiveResource (capacity 1) per operating room.
    Processes : elective(case), emergency(case), emergency_source().
    Queues    : elective queue (per OR), emergency queue, resume queue (preempted electives).
    """

    def __init__(self, cfg=Config(), seed=0, trace=False):
        self.cfg = cfg
        self.seed = seed
        self.env = simpy.Environment()
        env = self.env

        self.rooms = [simpy.PreemptiveResource(env, capacity=1) for _ in range(cfg.n_ors)]
        self.state = [IDLE] * cfg.n_ors
        self.current = [None] * cfg.n_ors      # case occupying each OR

        self.electives, self.emergencies = generate_day(cfg, seed)
        build_schedule(self.electives, cfg)

        # time-weighted monitors
        self.q_elective = StepMonitor(env)
        self.q_elective_room = [StepMonitor(env) for _ in range(cfg.n_ors)]
        self.q_emergency = StepMonitor(env)
        self.q_resume = StepMonitor(env)
        self.in_system = StepMonitor(env)
        self.room_mon = [StepMonitor(env, IDLE) for _ in range(cfg.n_ors)]

        self.resume_waits = []                 # delay of every visit to the resume queue
        self.n_preemptions = 0
        self.trace = [] if trace else None

    # ---- helpers --------------------------------------------------------
    def log(self, ev, case, room=None, **info):
        if self.trace is not None:
            self.trace.append(dict(t=self.env.now, ev=ev, case=case.name, kind=case.kind,
                                   stype=case.stype, room=room, **info))

    def set_room(self, k, state, case=None):
        self.state[k] = state
        self.current[k] = case
        self.room_mon[k].set(state)

    def preempt_target(self):
        """OR an arriving emergency takes under the 'preempt' policy.

        1) an idle OR if there is one, otherwise
        2) the OR running the elective whose surgery started most recently
           (least progress). ORs in turnover or with an emergency are never preempted.
        Returns None if no OR qualifies -> the emergency waits for the next free OR.
        """
        idle = [k for k, r in enumerate(self.rooms) if r.count == 0]
        if idle:
            return idle[0]
        cands = [k for k in range(self.cfg.n_ors)
                 if self.state[k] == SURGERY and self.current[k].kind == "elective"]
        if not cands:
            return None
        return max(cands, key=lambda k: self.current[k].start)

    # ---- processes ------------------------------------------------------
    def elective(self, case):
        env, cfg = self.env, self.cfg
        k = case.room
        room = self.rooms[k]

        # Event: ElectiveReady -- patient is ready at the planned start time
        yield env.timeout(case.planned_start)
        self.q_elective.add(1)
        self.q_elective_room[k].add(1)
        self.in_system.add(1)
        self.log("ready", case, k, planned=case.planned_start)

        req = room.request(priority=PRIO_ELECTIVE, preempt=False)
        yield req                                  # wait until OR k is free
        self.q_elective.add(-1)
        self.q_elective_room[k].add(-1)

        # Event: Cancel -- case would run past the overtime limit
        if env.now + case.planned_dur > cfg.cancel_limit:
            case.cancelled = True
            self.in_system.add(-1)
            self.log("cancel", case, k)
            room.release(req)
            return

        # Event: StartElective
        case.start = env.now
        remaining = case.duration
        while True:
            self.set_room(k, SURGERY, case)
            self.log("start", case, k, end=env.now + remaining, resumed=case.preemptions > 0)
            t0 = env.now
            try:
                yield env.timeout(remaining)       # Event: EndSurgery
                case.segments.append((k, t0, env.now))
                break
            except simpy.Interrupt:
                # Event: Preempt -- an emergency took this OR
                case.segments.append((k, t0, env.now))
                remaining -= env.now - t0
                case.preemptions += 1
                self.n_preemptions += 1
                self.q_resume.add(1)
                self.log("preempted", case, k, remaining=remaining)
                t_wait = env.now
                req = room.request(priority=PRIO_RESUME, preempt=False)
                yield req                          # Event: ResumeElective
                self.q_resume.add(-1)
                self.resume_waits.append(env.now - t_wait)
                case.suspended += env.now - t_wait

        case.end = env.now
        self.in_system.add(-1)
        self.log("end", case, k)

        # Event: EndTurnover -- OR is cleaned, then released to the next case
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

        k = self.preempt_target() if self.cfg.policy == "preempt" else None
        if k is not None:
            # take OR k now; an elective in surgery there is interrupted
            req = self.rooms[k].request(priority=PRIO_EMERGENCY, preempt=True)
            yield req
        else:
            # "next gap": wait for whichever OR becomes free first; the emergency
            # is placed ahead of all electives in every OR queue
            reqs = [r.request(priority=PRIO_EMERGENCY, preempt=False) for r in self.rooms]
            yield env.any_of(reqs)
            k = next(i for i, r in enumerate(reqs) if r.triggered)
            for i, r in enumerate(reqs):
                if i != k:
                    if r.triggered:
                        self.rooms[i].release(r)
                    else:
                        r.cancel()
            req = reqs[k]

        # Event: StartEmergency
        self.q_emergency.add(-1)
        case.room, case.start = k, env.now
        self.set_room(k, SURGERY, case)
        self.log("start", case, k, end=env.now + case.duration, resumed=False)
        yield env.timeout(case.duration)           # Event: EndSurgery
        case.segments.append((k, case.start, env.now))
        case.end = env.now
        self.in_system.add(-1)
        self.log("end", case, k)

        self.set_room(k, TURNOVER, case)
        self.log("turnover", case, k, end=env.now + case.turnover)
        yield env.timeout(case.turnover)           # Event: EndTurnover
        self.set_room(k, IDLE)
        self.log("free", case, k)
        self.rooms[k].release(req)

    def emergency_source(self):
        """Event: EmergencyArrival -- each arrival schedules the next one."""
        for case in self.emergencies:
            yield self.env.timeout(case.arrival - self.env.now)
            self.env.process(self.emergency(case))

    # ---- run ------------------------------------------------------------
    def run(self):
        for case in self.electives:
            self.env.process(self.elective(case))
        self.env.process(self.emergency_source())
        self.env.run()                             # until every case has left
        return self.summary()

    def summary(self):
        cfg = self.cfg
        T = self.env.now                           # end of the OR day (last turnover)
        R = cfg.regular_end
        done_el = [c for c in self.electives if not c.cancelled]
        all_done = done_el + self.emergencies

        def mean(v):
            v = list(v)
            return float(np.mean(v)) if v else math.nan

        res = dict(
            n_elective=len(self.electives),
            n_emergency=len(self.emergencies),
            n_cancelled=sum(c.cancelled for c in self.electives),
            n_preemptions=self.n_preemptions,
            # average delay in each queue
            delay_elective=mean(c.start - c.planned_start for c in done_el),
            delay_emergency=mean(c.start - c.arrival for c in self.emergencies),
            delay_resume=mean(self.resume_waits),
            # average time in system (ready/arrival -> end of surgery)
            tis_elective=mean(c.end - c.arrival for c in done_el),
            tis_emergency=mean(c.end - c.arrival for c in self.emergencies),
            tis_all=mean(c.end - c.arrival for c in all_done),
            # time-average number in each queue / in system over [0, T]
            Lq_elective=self.q_elective.time_average(T),
            Lq_emergency=self.q_emergency.time_average(T),
            Lq_resume=self.q_resume.time_average(T),
            L_system=self.in_system.time_average(T),
            # project-specific outputs
            n_late=sum(c.end > R for c in all_done),
            n_late_elective=sum(c.end > R for c in done_el),
            n_late_emergency=sum(c.end > R for c in self.emergencies),
            pct_delayed_30=mean((c.start - c.planned_start) > 30 for c in done_el),
            # utilisation: OR occupied (surgery or turnover) during 08:00-18:00
            util_regular=sum(m.integral(0, R, _busy) for m in self.room_mon) / (cfg.n_ors * R),
            util_surgery_regular=sum(m.integral(0, R, _in_surgery) for m in self.room_mon) / (cfg.n_ors * R),
            util_day=sum(m.integral(0, T, _busy) for m in self.room_mon) / (cfg.n_ors * T),
            overtime=sum(m.integral(R, max(R, T), _busy) for m in self.room_mon),
            day_end=T,
        )
        for k, m in enumerate(self.room_mon):
            res[f"util_OR{k + 1}"] = m.integral(0, R, _busy) / R
        return res


def run_day(cfg=Config(), seed=0, trace=False):
    """Simulate one day; returns the finished model (cases, monitors, trace, summary)."""
    model = ORModel(cfg, seed, trace)
    model.result = model.run()
    return model


# ----------------------------------------------------------------------------
# Replications and output analysis
# ----------------------------------------------------------------------------
def run_replications(cfg, n, base_seed=2025):
    """n independent days; replication i uses seed base_seed + i (CRN across scenarios)."""
    import pandas as pd
    rows = [run_day(cfg, base_seed + i).result for i in range(n)]
    return pd.DataFrame(rows)


def mean_ci(x, conf=0.95):
    """Sample mean, CI half-width (Student t) and number of non-missing replications."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 2:
        return (float(x.mean()) if n else math.nan), math.nan, n
    h = st.t.ppf(0.5 + conf / 2, n - 1) * x.std(ddof=1) / math.sqrt(n)
    return float(x.mean()), float(h), n


def required_replications(s, beta, n0, conf=0.95, n_max=100_000):
    """Smallest n >= n0 with t_{n-1, 1-a/2} * s / sqrt(n) <= beta (Law & Kelton)."""
    n = max(n0, 2)
    while n < n_max and st.t.ppf(0.5 + conf / 2, n - 1) * s / math.sqrt(n) > beta:
        n += 1
    return n


if __name__ == "__main__":
    m = run_day(Config(), seed=1)
    for key, val in m.result.items():
        print(f"{key:22s} {val:10.3f}" if isinstance(val, float) else f"{key:22s} {val:10d}")
