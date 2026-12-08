import simpy, random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from typing import List

# ----------------------- Параметры ------------------------
RANDOM_SEED = 42
SIM_TIME_DAYS = 60
MIN_PER_DAY = 8 * 60
SIM_TIME = SIM_TIME_DAYS * MIN_PER_DAY
ARRIVALS_PER_DAY = 25                       # заявки в день
MEAN_INTERARRIVAL = MIN_PER_DAY / ARRIVALS_PER_DAY

T_VALIDATION, T_POLICY_CHECK, T_ASSIGN = 5, 15, 5
T_INSPECTION, T_UNDERWRITE = 60, 20
T_DIRECTOR, T_PAYMENT = 40, 2

P_INVALID_POLICY = 0.15
P_OVER_LIMIT     = 0.30

N_MANAGERS, N_INSPECTORS = 2, 4
N_UNDERWRITERS, N_DIRECTORS = 2, 1

STAGE_NAMES = ["manager", "inspector", "underwriter", "director"]
CAPACITY = {"manager": N_MANAGERS, "inspector": N_INSPECTORS,
            "underwriter": N_UNDERWRITERS, "director": N_DIRECTORS}


@dataclass
class Claim:
    id: int
    t_arrival: float
    t_start: float = None
    t_end: float = None
    outcome: str = ""
    over_limit: bool = False
    waits: dict = field(default_factory=dict)


class Model:
    def __init__(self, env: simpy.Environment):
        self.env = env
        self.res = {
            "manager":     simpy.Resource(env, N_MANAGERS),
            "inspector":   simpy.Resource(env, N_INSPECTORS),
            "underwriter": simpy.Resource(env, N_UNDERWRITERS),
            "director":    simpy.Resource(env, N_DIRECTORS),
        }
        self.busy = {k: 0.0 for k in STAGE_NAMES}
        self.claims: List[Claim] = []
        self.queue_log = {k: [] for k in STAGE_NAMES}
        for k, r in self.res.items():
            env.process(self._monitor(k, r))

    def _monitor(self, name, res):
        while True:
            self.queue_log[name].append((self.env.now, len(res.queue)))
            yield self.env.timeout(1)

    def _stage(self, claim: Claim, stage: str, duration: float):
        res = self.res[stage]
        t_before = self.env.now
        with res.request() as req:
            yield req
            claim.waits[stage] = self.env.now - t_before
            self.busy[stage] += duration
            yield self.env.timeout(duration)

    def lifecycle(self, claim: Claim):
        claim.t_start = self.env.now

        yield from self._stage(claim, "manager", T_VALIDATION)
        yield from self._stage(claim, "manager", T_POLICY_CHECK)

        if random.random() < P_INVALID_POLICY:
            claim.outcome = "rejected"
            claim.t_end = self.env.now
            return

        yield from self._stage(claim, "manager", T_ASSIGN)
        yield from self._stage(claim, "inspector", T_INSPECTION)
        yield from self._stage(claim, "underwriter", T_UNDERWRITE)

        claim.over_limit = random.random() < P_OVER_LIMIT
        if claim.over_limit:
            yield from self._stage(claim, "director", T_DIRECTOR)
        else:
            claim.waits["director"] = 0.0

        yield self.env.timeout(T_PAYMENT)   # выплата без ресурса
        claim.outcome = "paid"
        claim.t_end = self.env.now

    def source(self):
        cid = 0
        while True:
            yield self.env.timeout(random.expovariate(1 / MEAN_INTERARRIVAL))
            cid += 1
            c = Claim(id=cid, t_arrival=self.env.now)
            self.claims.append(c)
            self.env.process(self.lifecycle(c))


def run(seed=RANDOM_SEED):
    random.seed(seed); np.random.seed(seed)
    env = simpy.Environment()
    m = Model(env)
    env.process(m.source())
    env.run(until=SIM_TIME)
    return m, env


# ----------------------- Анализ ---------------------------
model, env = run()
df = pd.DataFrame([{
    "id": c.id,
    "arrival": c.t_arrival,
    "start": c.t_start,
    "end": c.t_end,
    "outcome": c.outcome,
    "over_limit": c.over_limit,
    "lead_time": (c.t_end - c.t_arrival) if c.t_end else np.nan,
    "wait_manager": c.waits.get("manager", np.nan),          # только первая (!) запись
    "wait_inspector": c.waits.get("inspector", np.nan),
    "wait_underwriter": c.waits.get("underwriter", np.nan),
    "wait_director": c.waits.get("director", np.nan),
} for c in model.claims if c.t_end is not None])

print("=" * 70)
print(f"Горизонт моделирования: {SIM_TIME_DAYS} дней ({SIM_TIME} мин)")
print(f"Поступило заявок: {len(model.claims)}   Завершено: {len(df)}")
print(f"Оплачено: {(df.outcome=='paid').sum()}  Отказов: {(df.outcome=='rejected').sum()}")
print(f"Доля сверх лимита среди оплаченных: "
      f"{df[df.outcome=='paid'].over_limit.mean():.1%}")

print("\n--- Время в системе (Lead Time), мин ---")
print(df.lead_time.describe().round(1))

print("\n--- Средние времена ожидания по стадиям, мин ---")
for st in ["wait_manager", "wait_inspector", "wait_underwriter", "wait_director"]:
    print(f"{st:>18}: {df[st].mean():6.1f}")

print("\n--- Загрузка (утилизация) ресурсов ---")
print(f"{'Ресурс':<14}{'Экз.':>5}{'Utilization':>14}")
util = {}
for k in STAGE_NAMES:
    u = model.busy[k] / (CAPACITY[k] * SIM_TIME)
    util[k] = u
    print(f"{k:<14}{CAPACITY[k]:>5}{u:>13.1%}")

# ----------------------- Графики --------------------------
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

# 1) Гистограмма Lead Time
axes[0, 0].hist(df.lead_time.dropna(), bins=30, color="steelblue", edgecolor="black")
axes[0, 0].set_title("Распределение Lead Time")
axes[0, 0].set_xlabel("мин"); axes[0, 0].set_ylabel("дел")
axes[0, 0].axvline(df.lead_time.mean(), color="red", ls="--",
                   label=f"Среднее = {df.lead_time.mean():.0f} мин")
axes[0, 0].legend()

# 2) Длина очереди по времени (усреднённая)
for st in STAGE_NAMES:
    log = pd.DataFrame(model.queue_log[st], columns=["t", "q"]).set_index("t")
    axes[0, 1].plot(log.index, log.q, label=st, alpha=0.8)
axes[0, 1].set_title("Длина очереди во времени")
axes[0, 1].set_xlabel("мин"); axes[0, 1].set_ylabel("дел")
axes[0, 1].legend()

# 3) Утилизация — бар-чарт
axes[1, 0].bar(util.keys(), [u * 100 for u in util.values()], color="seagreen")
axes[1, 0].axhline(85, color="red", ls="--", label="порог 85%")
axes[1, 0].set_ylabel("Утилизация, %"); axes[1, 0].set_title("Загрузка ресурсов")
axes[1, 0].set_ylim(0, 110); axes[1, 0].legend()

# 4) Среднее ожидание по стадиям
stages = ["wait_manager", "wait_inspector", "wait_underwriter", "wait_director"]
labels = ["Менеджер", "Оценщик", "Андеррайтер", "Руководитель"]
means = [df[s].mean() for s in stages]
axes[1, 1].bar(labels, means, color="indianred")
axes[1, 1].set_ylabel("Среднее ожидание, мин")
axes[1, 1].set_title("Среднее время ожидания по стадиям")

plt.tight_layout()
plt.savefig("simulation_results.png", dpi=130)
plt.show()