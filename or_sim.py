# Hospital Operating Room (OR) Scheduling - SimPy model (SENG 331, Project 11)
# Time unit: minutes. t = 0 is 08:00, t = 600 is 18:00.
# Genel fikir: her hasta bir SimPy process'i, her ameliyathane (OR) kapasitesi 1 olan bir resource.
# Bir simülasyon günü = bir replikasyon.
import math
import random

import numpy as np
import pandas as pd
import scipy.stats
import simpy

# ---------- 1. Parameters ----------
SURGERY_TYPES = ["short", "medium", "long"]
TYPE_PROBS = [0.3, 0.4, 0.3]                     # share of short / medium / long cases
MEAN_DURATION = {"short": 60, "medium": 120, "long": 180}
CV = 0.30                                        # std. dev. = 30 % of the mean (assumption)
TURNOVER = (15, 25, 35)                          # Triangular(min, mode, max) cleaning time
EMERGENCY_MEAN, EMERGENCY_SD = 90, 45            # emergency surgery duration (assumption)
DAY_END = 600                                    # 18:00
CANCEL_LIMIT = 630                               # 18:30: a case that would end later is cancelled

# priority of a request on an OR (smaller number = served first)
# OR boşalınca SimPy önce aciliyi, sonra yarım kalan elektifi, en son yeni elektifi alır.
EMERGENCY, RESUME, ELECTIVE = 0, 1, 2


class Config:
    """The factors we change in the experiments."""
    # Deneylerde sadece bu değerler değişir, diğer parametreler sabit kalır.
    def __init__(self, n_ors=4, buffer=15, policy="preempt", emergency_interarrival=180):
        self.n_ors = n_ors                                    # number of ORs (3 / 5)
        self.buffer = buffer                                  # planned gap between two cases (15 / 30 min)
        self.policy = policy                                  # "preempt" or "next_gap"
        self.emergency_interarrival = emergency_interarrival  # mean time between emergencies (2-4 h)


def clock(t):
    """Simulation time -> 'HH:MM'."""
    m = round(8 * 60 + t)
    return f"{m // 60:02d}:{m % 60:02d}"


# ---------- 2. Patients and the daily plan ----------
# Bir ameliyatın bilgileri; start / end / cancelled simülasyon sırasında doldurulur.
class Surgery:
    def __init__(self, name, kind, planned, duration, turnover, arrival=0):
        self.name = name
        self.kind = kind               # short / medium / long / emergency
        self.planned = planned         # planned duration = mean of its type
        self.duration = duration       # real duration (random)
        self.turnover = turnover       # cleaning time after the surgery (random)
        self.arrival = arrival         # elective: planned start, emergency: arrival time
        self.room = -1                 # OR index 0, 1, ...
        self.start = math.nan
        self.end = math.nan
        self.cancelled = False


def lognormal(rng, mean, sd):
    """Lognormal sample with the given mean and standard deviation."""
    # lognormvariate, alttaki normal dağılımın mu ve sigma'sını ister; bunları ortalama ve sd'den hesaplıyoruz.
    sigma = math.sqrt(math.log(1 + (sd / mean) ** 2))
    mu = math.log(mean) - sigma ** 2 / 2
    return rng.lognormvariate(mu, sigma)


def make_day(cfg, seed):
    """All random inputs of one day. Same seed -> same patients in every scenario."""
    # Günün tüm rastgele değerleri baştan çekilir. Faktörlere bağlı olmadıkları için
    # her senaryo aynı hastaları görür (common random numbers).
    rng = random.Random(seed)
    t_min, t_mode, t_max = TURNOVER
    electives = []
    for i in range(rng.randint(8, 12)):                       # 8 to 12 electives
        kind = rng.choices(SURGERY_TYPES, weights=TYPE_PROBS)[0]
        mean = MEAN_DURATION[kind]
        electives.append(Surgery(f"C{i + 1}", kind, mean,
                                 lognormal(rng, mean, CV * mean),
                                 rng.triangular(t_min, t_max, t_mode)))
    emergencies = []
    # Poisson süreci: iki acil arasındaki süre üstel dağılır; 18:00'e kadar acil üretilir.
    t = rng.expovariate(1 / cfg.emergency_interarrival)       # Poisson arrivals
    while t < DAY_END:
        emergencies.append(Surgery(f"E{len(emergencies) + 1}", "emergency", EMERGENCY_MEAN,
                                   lognormal(rng, EMERGENCY_MEAN, EMERGENCY_SD),
                                   rng.triangular(t_min, t_max, t_mode), arrival=t))
        t += rng.expovariate(1 / cfg.emergency_interarrival)
    return electives, emergencies


def make_plan(electives, cfg):
    """Greedy plan: each case goes to the OR whose plan ends first.
    planned start of the next case = planned start + planned duration + buffer."""
    # Plan gerçek süreyi bilmez, türün ortalama süresini kullanır. Gerçek süre uzarsa gecikme oluşur.
    plan_end = [0] * cfg.n_ors
    for s in electives:
        k = plan_end.index(min(plan_end))
        s.room = k
        s.arrival = plan_end[k]
        plan_end[k] += s.planned + cfg.buffer


# ---------- 3. Statistics: a step function X(t) ----------
class Monitor:
    """Records X(t) (a queue length, B(t), ...) every time it changes."""
    # Kuyruk uzunluğu gibi değerler sadece olay anlarında değişir (basamak fonksiyonu).
    # Zaman ortalaması = eğrinin altındaki alan / toplam süre.

    def __init__(self, env):
        self.env = env
        self.times = [0.0]
        self.values = [0]

    def set(self, value):
        if self.env.now == self.times[-1]:
            self.values[-1] = value          # same moment: keep only the last value
        else:
            self.times.append(self.env.now)
            self.values.append(value)

    def add(self, delta):
        self.set(self.values[-1] + delta)

    def area(self, start, end):
        """Integral of X(t) from start to end."""
        total = 0.0
        for i in range(len(self.times)):
            # i. basamak [t0, t1) aralığında sabit; [start, end] ile kesişen kısmı alana eklenir
            t0 = self.times[i]
            t1 = self.times[i + 1] if i + 1 < len(self.times) else end
            overlap = min(t1, end) - max(t0, start)
            if overlap > 0:
                total += self.values[i] * overlap
        return total

    def time_average(self, T):
        return self.area(0, T) / T


# ---------- 4. The SimPy model ----------
class ORSuite:
    def __init__(self, cfg, seed):
        self.cfg = cfg
        self.env = simpy.Environment()
        n = cfg.n_ors
        self.rooms = [simpy.PreemptiveResource(self.env, capacity=1) for _ in range(n)]
        self.electives, self.emergencies = make_day(cfg, seed)
        make_plan(self.electives, cfg)

        # state of each OR
        self.status = ["idle"] * n          # idle / surgery / turnover
        self.patient = [None] * n           # surgery in the OR
        self.since = [0.0] * n              # time of the last status change
        self.periods = []                   # (OR, start, end, status, surgery) -> Gantt chart

        # who is waiting now
        self.waiting_elective = []
        self.waiting_emergency = []
        self.waiting_resume = []

        # statistics
        self.Q_elective = Monitor(self.env)         # electives waiting for their OR
        self.Q_emergency = Monitor(self.env)        # emergencies waiting for any OR
        self.Q_resume = Monitor(self.env)           # preempted electives waiting to continue
        self.L = Monitor(self.env)                  # patients in the system
        self.B = [Monitor(self.env) for _ in range(n)]   # B_k(t) = 1 if OR k is busy
        self.busy_ors = Monitor(self.env)           # number of busy ORs
        self.resume_waits = []
        self.preemptions = 0

        # Her elektif kendi process'i olarak başlar; aciller tek bir "geliş" process'inden üretilir.
        for s in self.electives:
            self.env.process(self.elective(s))
        self.env.process(self.emergency_arrivals())

    # --- helpers ---
    # join / leave: bekleme listesini ve onun Monitor'ünü birlikte günceller.
    def join(self, queue, monitor, s):
        queue.append(s)
        monitor.set(len(queue))

    def leave(self, queue, monitor, s):
        queue.remove(s)
        monitor.set(len(queue))

    def set_status(self, k, status, s=None):
        # OR durumu değişince: biten dönemi Gantt listesine yaz, B_k(t) ve meşgul OR sayısını güncelle.
        now = self.env.now
        if self.status[k] != "idle" and now > self.since[k]:
            self.periods.append((k, self.since[k], now, self.status[k], self.patient[k]))
        self.status[k] = status
        self.patient[k] = s
        self.since[k] = now
        self.B[k].set(0 if status == "idle" else 1)
        self.busy_ors.set(self.cfg.n_ors - self.status.count("idle"))

    def or_to_preempt(self):
        """Preempt policy: an idle OR, else the elective surgery that started last (None if none)."""
        # rooms[k].count == 0: OR'u şu an kullanan istek yok, yani OR boş.
        for k in range(self.cfg.n_ors):
            if self.rooms[k].count == 0:
                return k
        best = None
        for k in range(self.cfg.n_ors):
            s = self.patient[k]
            if self.status[k] == "surgery" and s.kind != "emergency":
                if best is None or s.start > self.patient[best].start:
                    best = k
        return best

    # --- processes ---
    def elective(self, s):
        env = self.env
        room = self.rooms[s.room]
        # ElectiveReady: the patient is ready at the planned start time
        yield env.timeout(s.arrival)
        self.L.add(1)
        self.join(self.waiting_elective, self.Q_elective, s)
        req = room.request(priority=ELECTIVE)
        yield req                                   # the OR is free for this case
        self.leave(self.waiting_elective, self.Q_elective, s)

        # Cancel: the case would end after 18:30
        # Karar planlanan süreyle verilir, çünkü gerçek süre ameliyat bitmeden bilinmez.
        if env.now + s.planned > CANCEL_LIMIT:
            s.cancelled = True
            self.L.add(-1)
            room.release(req)
            return

        # StartElective
        # Ameliyat kesilebilir: kalan süre saklanır, OR tekrar alınınca kalan süre kadar devam edilir.
        s.start = env.now
        remaining = s.duration
        while remaining > 0:
            self.set_status(s.room, "surgery", s)
            t0 = env.now
            try:
                yield env.timeout(remaining)        # EndSurgery
                remaining = 0
            except simpy.Interrupt:                 # Preempt: an emergency took the OR
                remaining -= env.now - t0
                self.preemptions += 1
                stopped = env.now
                # Kesilen istek SimPy tarafından OR'dan çıkarılır, bu yüzden yeni bir istek açılır.
                self.join(self.waiting_resume, self.Q_resume, s)
                req = room.request(priority=RESUME)
                yield req                           # ResumeElective
                self.leave(self.waiting_resume, self.Q_resume, s)
                self.resume_waits.append(env.now - stopped)
        yield from self.end_surgery(s, req)

    def emergency_arrivals(self):
        # EmergencyArrival: start one process per emergency at its arrival time
        for s in self.emergencies:
            yield self.env.timeout(s.arrival - self.env.now)
            self.env.process(self.emergency(s))

    def emergency(self, s):
        env = self.env
        self.L.add(1)
        self.join(self.waiting_emergency, self.Q_emergency, s)
        k = None
        if self.cfg.policy == "preempt":
            k = self.or_to_preempt()
        # preempt politikasında kesilecek elektif yoksa (hepsi acil ya da temizlikte) k = None olur
        # ve acil, next_gap'teki gibi ilk boşalan OR'u bekler.
        if k is not None:
            # preempt: take OR k now (the elective in it gets an Interrupt)
            req = self.rooms[k].request(priority=EMERGENCY, preempt=True)
            yield req
        else:
            # next gap: ask every OR and take the first one that becomes free
            reqs = [room.request(priority=EMERGENCY, preempt=False) for room in self.rooms]
            yield env.any_of(reqs)
            k = 0
            while not reqs[k].triggered:
                k += 1
            for i in range(len(reqs)):              # give back / cancel the other requests
                if i != k:
                    if reqs[i].triggered:
                        self.rooms[i].release(reqs[i])
                    else:
                        reqs[i].cancel()
            req = reqs[k]
        self.leave(self.waiting_emergency, self.Q_emergency, s)

        # StartEmergency
        s.room = k
        s.start = env.now
        self.set_status(k, "surgery", s)
        yield env.timeout(s.duration)               # EndSurgery
        yield from self.end_surgery(s, req)

    def end_surgery(self, s, req):
        """EndSurgery -> turnover -> EndTurnover (same for electives and emergencies)."""
        # Hasta ameliyat bitince sistemden çıkar (L azalır); OR ise temizlik bitene kadar dolu kalır.
        s.end = self.env.now
        self.L.add(-1)
        self.set_status(s.room, "turnover", s)
        yield self.env.timeout(s.turnover)
        self.set_status(s.room, "idle")
        self.rooms[s.room].release(req)             # next request in priority order gets the OR

    # --- one day ---
    def run(self):
        self.env.run()                              # until the last OR is free
        return self.results()

    def results(self):
        # Hocanın istediği tüm çıktılar tek sözlükte; replicate() her gün için bunlardan bir satır yapar.
        T = self.env.now                            # end of the day
        n = self.cfg.n_ors
        done = [s for s in self.electives if not s.cancelled]
        everyone = done + self.emergencies
        busy = [b.area(0, DAY_END) for b in self.B]   # busy minutes 08-18 per OR
        r = {
            # average delay in each queue [min]
            # gecikme = gerçek başlangıç - planlanan başlangıç (acil için: geliş zamanı)
            "delay_elective": mean([s.start - s.arrival for s in done]),
            "delay_emergency": mean([s.start - s.arrival for s in self.emergencies]),
            "delay_resume": mean(self.resume_waits),
            # average time in system [min]
            "tis_elective": mean([s.end - s.arrival for s in done]),
            "tis_emergency": mean([s.end - s.arrival for s in self.emergencies]),
            "tis_all": mean([s.end - s.arrival for s in everyone]),
            # time-average number in each queue and in the system
            "Lq_elective": self.Q_elective.time_average(T),
            "Lq_emergency": self.Q_emergency.time_average(T),
            "Lq_resume": self.Q_resume.time_average(T),
            "L_system": self.L.time_average(T),
            # project outputs
            # kullanım sadece mesai içinde (08-18) ölçülür; 18:00'den sonraki dolu süre overtime'dır
            "late": sum(s.end > DAY_END for s in everyone),          # finished after 18:00
            "cancelled": sum(s.cancelled for s in self.electives),
            "preemptions": self.preemptions,
            "util": sum(busy) / (n * DAY_END),                       # OR utilisation 08-18
            "overtime": sum(b.area(DAY_END, T) for b in self.B),     # busy OR-minutes after 18:00
        }
        for k in range(n):
            r[f"util_OR{k + 1}"] = busy[k] / DAY_END
        return r


def mean(values):
    # O gün o kuyrukta kimse yoksa ortalama tanımsızdır: NaN döner.
    return sum(values) / len(values) if values else math.nan


# ---------- 5. Replications and confidence intervals ----------
def replicate(cfg, n):
    """n independent days (seeds 1..n) -> one row of results per day."""
    seeds = [r + 1 for r in range(n)]
    rows = []
    for seed in seeds:
        rows.append(ORSuite(cfg, seed).run())
    return pd.DataFrame(rows)


def confidence_interval(x, alpha=0.05):
    """Mean and t half-width. Days without a value (NaN) are skipped."""
    # yarı genişlik h = t(n-1, 1-alpha/2) * s / sqrt(n); güven aralığı = ortalama ± h
    x = list(pd.Series(x).dropna())
    n = len(x)
    t_critical_val = scipy.stats.t.ppf(q=1 - alpha / 2, df=n - 1)
    h = t_critical_val * np.std(x, ddof=1) / math.sqrt(n)
    return np.mean(x), h


def replications_needed(x, error_beta, alpha=0.05):
    """n* = min{i >= n0 : t(i-1, 1-alpha/2) * sqrt(S^2(n0) / i) <= beta}, S^2(n0) from the pilot run."""
    # Pilot çalıştırmanın varyansı sabit tutulur, yarı genişlik beta'nın altına inene kadar i birer artırılır.
    x = pd.Series(x).dropna()
    sampl_variance = x.var(ddof=1)
    i = max(len(x), 2)                              # start from the pilot size n0
    while True:
        t_critical_val = scipy.stats.t.ppf(q=1 - alpha / 2, df=i - 1)
        if t_critical_val * math.sqrt(sampl_variance / i) <= error_beta:
            return i
        i += 1


if __name__ == "__main__":
    # Hızlı kontrol: tek bir günü çalıştırıp sonuçları yazdırır.
    for key, value in ORSuite(Config(), seed=1).run().items():
        print(f"{key:16s} {value:8.2f}")
