# SENG 331 Term Project — Project 11: Hospital Operating Room (OR) Scheduling

**Group 11** — Alperen Çangılıç (210201008), Azra İdiz (220205051) · SENG 331, Fall 2026

Discrete-event simulation of an OR suite with SimPy: scheduled elective surgeries with uncertain durations,
turnover between cases, random emergencies (preempt vs. next-gap policy), cancellations and overtime.

| File | Content |
|---|---|
| `OR_Scheduling_Simulation.ipynb` | Main deliverable: event graph, SimPy code, results, replications/CIs, experiments, conclusions |
| `or_sim.py` | The SimPy model (same code as in the notebook) |
| `event_graph.py` / `event_graph.png` | Event graph figure |
| `animation.py` | 2D pygame animation of the simulation (bonus) |
| `animation_screenshot.png` | Screenshot of the animation |

## How the code is organised (`or_sim.py`)

1. **Parameters** – input values and `Config` (number of ORs, buffer, emergency policy).
2. **Patients and the daily plan** – `make_day` draws all random values of one day, `make_plan` builds the schedule.
3. **Monitor** – records a step function X(t) (queue length, B(t)) and gives its time average.
4. **ORSuite** – the SimPy model: one process per patient (`elective`, `emergency`), one resource per OR.
5. **Replications** – `replicate`, `confidence_interval`, `replications_needed`.

The animation runs the same model live: every frame it calls `env.run(until=clock)` and draws the model's state.

## Run

```
pip install -r requirements.txt
jupyter notebook OR_Scheduling_Simulation.ipynb      # Kernel > Restart & Run All (about 20 s)
python or_sim.py                                     # results of one day in the console
python animation.py                                  # 2D animation
```

On Python 3.14 there is no `pygame` wheel yet: install the compatible fork with `pip install pygame-ce`
(the code is unchanged, it is still imported as `pygame`).

Animation keys: `SPACE` pause, `UP`/`DOWN` speed, `P` policy, `3` `4` `5` number of ORs, `B` buffer 15/30,
`N` new day, `R` restart, `ESC` quit. Changing a factor restarts the same day, so the alternatives can be compared.
