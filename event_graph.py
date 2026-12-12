# event graph drawing -> event_graph.png
# Schruben olay grafiği: düğüm = olay, ok = olaylar arası zaman gecikmesi ve/veya koşul.
# Bu dosya sadece çizim yapar; simülasyon or_sim.py içinde.
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch

R = 1.0                     # vertex radius
XLIM = (-0.8, 19.8)
YLIM = (-4.6, 16.4)
FIG_W = 16.0
PPU = FIG_W * 72 / (XLIM[1] - XLIM[0])    # points per unit

NODES = {
    # x, y, name, state change
    "run":     (0.5, 5.5, "Run", "S_k = idle\nQ = R = 0"),
    "eready":  (4.6, 8.6, "Elective\nReady", "Q_k += 1"),
    "estart":  (9.0, 8.6, "Start\nElective", "Q_k -= 1\nS_k = surgery"),
    "cancel":  (6.8, 12.9, "Cancel", "Q_k -= 1\ncancelled += 1"),
    "earr":    (4.6, 2.4, "Emergency\nArrival", "Q_E += 1"),
    "eqstart": (9.0, 2.4, "Start\nEmergency", "Q_E -= 1\nS_k = surgery"),
    "preempt": (6.8, -1.2, "Preempt", "R_k += 1\nsave r_i"),
    "esurg":   (13.6, 5.5, "End\nSurgery", "S_k = turnover\nlate += (t>18:00)"),
    "eturn":   (18.2, 5.5, "End\nTurnover", "S_k = idle"),
    "resume":  (13.6, 10.4, "Resume\nElective", "R_k -= 1\nS_k = surgery"),
}
EMERGENCY_NODES = ("earr", "eqstart", "preempt")     # acil olayları pembe çizilir

# from, to, delay, condition, curve, dashed, label pos, label offset
# Kesikli ok (cancelling edge): acil gelince kesilen elektifin planlı EndSurgery olayı iptal edilir.
EDGES = [
    ("run", "eready", "a_i (planned start)", "", 0.0, False, 0.5, (-1.1, 0.3)),
    ("run", "earr", "t_A ~ Exp(180)", "", 0.0, False, 0.5, (-0.9, -0.3)),
    # F_k: fits before 18:30
    ("eready", "estart", "", "(S_k = idle & F_k)", 0.0, False, 0.5, (0, -0.34)),
    ("eready", "cancel", "", "(S_k = idle\n& not F_k)", 0.0, False, 0.5, (-1.05, 0)),
    ("cancel", "estart", "", "(Q_k > 0\n& F_k)", 0.0, False, 0.5, (0.85, 0)),
    ("estart", "esurg", "d_i ~ LN(type)", "", 0.0, False, 0.42, (-1.0, -0.3)),
    ("earr", "eqstart", "", "(some OR idle)", 0.0, False, 0.5, (0, 0.34)),
    ("earr", "preempt", "", "(preempt policy &\nno OR idle &\nelective in surgery)", 0.0, False, 0.5, (-1.9, -0.2)),
    ("preempt", "eqstart", "", "", 0.0, False, 0.5, (0, 0)),
    ("preempt", "esurg", "cancelling edge:\nEndSurgery of the\npreempted elective", "", 0.22, True, 0.5, (2.3, -1.3)),
    ("eqstart", "esurg", "d_E ~ LN(90, 45)", "", 0.0, False, 0.5, (-0.65, 0.35)),
    ("esurg", "eturn", "tau ~ Tri(15,25,35)", "", 0.0, False, 0.5, (0, 0.4)),
    ("eturn", "eqstart", "", "(Q_E > 0)", -0.32, False, 0.5, (0, 0)),
    ("eturn", "resume", "", "(Q_E = 0 &\nR_k > 0)", 0.3, False, 0.5, (0.55, 0.25)),
    ("eturn", "estart", "", "(Q_E = 0 & R_k = 0\n& Q_k > 0 & F_k)", 0.2, False, 0.3, (0.0, 0.9)),
    ("eturn", "cancel", "", "(Q_E = 0 & R_k = 0 & Q_k > 0 & not F_k)", 0.62, False, 0.7, (0.3, 0.42)),
    ("resume", "esurg", "r_i", "", 0.0, False, 0.3, (-0.45, 0)),
]

INK = "#1f3b57"
COND = "#8b1e1e"           # condition color


def _point_on_arc(p0, p1, rad, s):
    # label position on curved edge
    # eğri ok ikinci dereceden Bezier eğrisi; s = 0 başlangıç, s = 1 bitiş noktası
    x0, y0 = p0
    x1, y1 = p1
    cx = (x0 + x1) / 2 + rad * (y1 - y0)
    cy = (y0 + y1) / 2 - rad * (x1 - x0)
    return ((1 - s) ** 2 * x0 + 2 * (1 - s) * s * cx + s ** 2 * x1,
            (1 - s) ** 2 * y0 + 2 * (1 - s) * s * cy + s ** 2 * y1)


def draw(path="event_graph.png", dpi=160):
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_W * (YLIM[1] - YLIM[0]) / (XLIM[1] - XLIM[0])))
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_aspect("equal")
    ax.axis("off")

    # vertices
    for key in NODES:
        x, y, label, change = NODES[key]
        if key in EMERGENCY_NODES:
            fc = "#fde4e4"
        else:
            fc = "#dfeaf6"
        ax.add_patch(Circle((x, y), R, fc=fc, ec=INK, lw=1.8, zorder=3))
        ax.text(x, y + 0.22, label, ha="center", va="bottom", fontsize=10.5, weight="bold", zorder=4,
                linespacing=1.0)
        ax.text(x, y + 0.12, "{" + change + "}", ha="center", va="top", fontsize=7.6, color="#333",
                zorder=4, linespacing=1.05)

    # self loops
    # kendine dönen oklar: bir sonraki acilin gelişi ve kuyruktaki bir sonraki elektifin de iptali
    loops = [("earr", "t_A ~ Exp(180)", "(t + t_A < 18:00)"),
             ("cancel", "", "(Q_k > 0 & not F_k)")]
    for key, delay, cond in loops:
        x, y = NODES[key][:2]
        ax.add_patch(FancyArrowPatch((x - 0.6, y + 0.8), (x + 0.6, y + 0.8),
                                     connectionstyle="arc3,rad=-1.6", arrowstyle="-|>", mutation_scale=16,
                                     lw=1.5, color=INK, zorder=2))
        if delay:
            ax.text(x, y + 2.35, delay, ha="center", va="bottom", fontsize=9, zorder=5,
                    bbox=dict(fc="white", ec="none", pad=0.3))
            ax.text(x, y + 2.33, cond, ha="center", va="top", fontsize=9, color=COND, zorder=5,
                    bbox=dict(fc="white", ec="none", pad=0.3))
        else:
            ax.text(x, y + 2.35, cond, ha="center", va="bottom", fontsize=9, color=COND, zorder=5,
                    bbox=dict(fc="white", ec="none", pad=0.3))

    # edges
    for edge in EDGES:
        a, b, delay, cond, rad, dashed, s, offset = edge
        dx, dy = offset
        p0 = NODES[a][:2]
        p1 = NODES[b][:2]
        if dashed:
            style = "--"          # cancelling edge
        else:
            style = "-"
        ax.add_patch(FancyArrowPatch(p0, p1, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>",
                                     mutation_scale=16, lw=1.5, color=INK, linestyle=style,
                                     shrinkA=R * PPU, shrinkB=R * PPU + 1.5, zorder=2))
        lx, ly = _point_on_arc(p0, p1, rad, s)
        # delay above, condition below
        if delay and cond:
            ax.text(lx + dx, ly + dy + 0.02, delay, ha="center", va="bottom", fontsize=9, zorder=5,
                    bbox=dict(fc="white", ec="none", alpha=0.9, pad=0.3))
            ax.text(lx + dx, ly + dy - 0.02, cond, ha="center", va="top", fontsize=9, color=COND, zorder=5,
                    bbox=dict(fc="white", ec="none", alpha=0.9, pad=0.3))
        elif delay:
            ax.text(lx + dx, ly + dy, delay, ha="center", va="center", fontsize=9, zorder=5,
                    bbox=dict(fc="white", ec="none", alpha=0.9, pad=0.3))
        elif cond:
            ax.text(lx + dx, ly + dy, cond, ha="center", va="center", fontsize=9, color=COND, zorder=5,
                    bbox=dict(fc="white", ec="none", alpha=0.9, pad=0.3))

    # notation
    ax.text(XLIM[0] + 0.1, YLIM[0] + 0.15,
            "Vertex = event, {..} = state change.  Edge: black = time delay, red (..) = condition, "
            "dashed = cancelling edge; an edge without a delay label has delay 0.\n"
            "State: S_k = status of OR k (idle / surgery / turnover), Q_k = electives ready for OR k, "
            "Q_E = waiting emergencies, R_k = preempted electives waiting in OR k.\n"
            "a_i = planned start of elective i, p_k = planned duration (type mean) of the elective at the head of Q_k, "
            "r_i = remaining surgery time of a preempted elective, k = OR of the case.\n"
            "F_k = (t + p_k <= 18:30): the next elective still fits before the overtime limit. It is checked when "
            "OR k becomes available to it; if it does not fit, the case is cancelled.",
            fontsize=9, va="bottom", color="#222")
    ax.set_title("Event Graph - Hospital Operating Room (OR) Scheduling", fontsize=15, weight="bold")
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(draw())
