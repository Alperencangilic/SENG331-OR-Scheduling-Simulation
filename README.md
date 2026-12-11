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
| `animation_summary.png` | End-of-day summary card of the animation |
| `animation_compare.png` | Policy comparison view of the animation (key `C`) |
| `animation_demo.gif` | Short animated excerpt of the animation (10:00–15:00) |
| `or_animation_day.mp4` | Video of the whole base-case day (x20) |
| `or_animation_compare.mp4` | Video of the policy comparison view (x20) |

## Run

```
pip install -r requirements.txt
jupyter notebook OR_Scheduling_Simulation.ipynb      # Kernel > Restart & Run All (about 30 s)
python animation.py                                  # base case: 4 ORs, 15-min buffer, preempt
python animation.py --ors 3 --buffer 30 --policy next_gap --seed 7
python animation.py --compare                        # preempt vs next_gap side by side, same day
python animation.py --speed 4 --record or_animation_day.mp4   # record a video (.mp4 or .gif), needs ffmpeg
```

On Python 3.14 there is no `pygame` wheel yet: install the compatible fork with `pip install pygame-ce`
(the code is unchanged, it is still imported as `pygame`).

Animation keys: `SPACE` pause, `UP`/`DOWN` speed, `P` policy, `C` policy comparison view, `3` `4` `5` number of ORs, `B` buffer 15/30,
`N` new day, `R` restart, `ESC` quit. Changing a factor keeps the same day and the same clock time, so the two
alternatives can be compared directly.
