import circumbinary_triples as ct

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib import animation
from functools import partial
import numpy as np

from datetime import datetime
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.patches import Annulus, Patch

# ============================================================
a_p = 12
m_p = 1e-3
t_max = 1000
points_per_binary_orbit = 50
sz, delta_sz = [1.40, 6.52], 0.01

random_seed = 2

# Animation
n_frames = 500          # nombre d'images
fps = 30                # images par seconde
trail_stride = 10       # 1 point sur 10 pour les traînées (fluidité)
trail_years = None      # None = traînée complète, sinon durée visible en années

system = ct.get("WDS08403+1921", m_p=m_p, a_p=a_p)
case = ct.Case(binary=1, companion=0, planet=1, 
               physical_luminosity=1, megno=0)

P_p = system.period("planet")
N_orbits = t_max / P_p
integrator = "ias15"
resolution_t = 100000

save = 0

# ============================================================
def simulate(system, rng):    
    system = ct.random_phases(system, rng)
    sim = ct.sim_parameters(ct.build_system(system, case=case), n_dt=100, integrator = integrator)
    dt_max = sim.dt                          # P_short / n_dt, fixé par sim_parameters
    dt_out = t_max / (resolution_t - 1)      # intervalle entre deux sorties
    sim.dt = dt_out / np.ceil(dt_out / dt_max)
    return ct.trajectory(sim=sim, system=system, n_orbits=N_orbits, resolution_t=resolution_t, case=case)

axis = ct.SweepAxis.explicit("planet.orbit.a", [a_p])
observables = {
    "t": partial(ct.t, case=case),
    "pos": partial (ct.pos, case=case),
}

results = ct.sweep(system, axis, simulate=simulate, observables=observables,
                   n_realizations=1, seed=random_seed)

t = results.array("t")[0, 0]
pos = results.array("pos")[0, 0]

names = ["A"]
if case.binary:
    names.append("B")
if case.planet:
    names.append("p")
if case.companion:
    names.append("C")

styles = {
    "A": ("red", "Star A"),
    "B": ("orange", "Star B"),
    "p": ("royalblue", "Planet"),
    "C": ("gold", "Star C"),
}

# ============================================================
fig, axes = plt.subplot_mosaic(
    [["info",   ".", "."],
     ["orbit",  "zoom", "param"],
     ["legend", ".", "."]],
    figsize=(15, 8),
    gridspec_kw={"width_ratios": [5, 5, 1], "height_ratios": [1, 14, 3],
                 "hspace": 0, "wspace": 0},
    layout="constrained",
    )

ax_orbit, ax_zoom = axes["orbit"], axes["zoom"]
for key in ("info", "legend", "param"):
    axes[key].axis("off")

axes["info"].text(
    0, 0.2, f"{system.name} system\n"
    rf"Earth-like planet  $m_p={ct.sci(system.planet.m_p)}\,\mathrm{{M}}_\odot$  ;  $a_p = {a_p:.2f}\,\mathrm{{AU}}$  ;  $P_p = {P_p:.2f}\,\mathrm{{yr}}$  ;  $A=0.3$",
    ha="left", va="bottom", fontsize=10,
)

# ============================================================
a_hw_in, a_hw_out = system.Holman_Wiegert()
hw = []

if case.binary:
    hw.append((a_hw_in, "green", rf"H&W stability limit (S-type) : {a_hw_in:.2f} AU"))
if case.companion:
    hw.append((a_hw_out, "green", rf"H&W stability limit (P-type) : {a_hw_out:.2f} AU"))

trails, heads = [], []   # objets mis à jour à chaque image
for ax in (ax_orbit, ax_zoom):
    if case.companion and case.binary:
        ax.add_patch(Annulus((0, 0), r=sz[1], width=sz[1] - sz[0],
                             color="green", alpha=0.15, lw=0))
    for radius, color, _ in hw:
        ax.add_patch(plt.Circle((0, 0), radius, fill=False, ls="--",
                                color=color, lw=1))
    for i, name in enumerate(names):
        color = styles[name][0]
        trail = LineCollection([], linewidths=0.2)
        ax.add_collection(trail)
        head, = ax.plot([], [], "o", color=color, ms=3, zorder=5)
        trails.append((trail, i, color))
        heads.append((head, i))
    ax.set_xlabel("x (AU)")
    ax.set_ylabel("y (AU)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.2)

if case.companion:
    lim = system.companion.orbit.a * (1 + system.companion.orbit.e) * 1.15
else:
    lim = max(sz[1], a_p) * 1.15
ax_orbit.set(xlim=(-lim, lim), ylim=(-lim, lim), title="Global view")

lim_zoom = max(sz[1], a_p) * 1.15
ax_zoom.set(xlim=(-lim_zoom, lim_zoom), ylim=(-lim_zoom, lim_zoom),
            title="Zoom view")

time_text = ax_orbit.text(0.02, 0.97, "", transform=ax_orbit.transAxes,
                          ha="left", va="top", fontsize=10)

# ============================================================

points = [
    Line2D([], [], color=styles[n][0], marker="o", label=styles[n][1])
    for n in names
]

# Zones
zones_lines = []
if case.binary and case.companion:
    zones_lines.append(Patch(
        facecolor="green", alpha=0.15,
        label=(
            rf"Stability Zone (SZ)" "\n"
            rf"$a_\mathrm{{in}}={sz[0]:.2f}\pm{delta_sz:.2f}$ AU  ;  $a_\mathrm{{out}}={sz[1]:.2f}\pm{delta_sz:.2f}$ AU"),
    ))
    zones_lines.append( Line2D([], [], color="green", linestyle="--", label=rf"H&W limit" "\n" rf"$a_{{HW,in}}={a_hw_in:.2f}\,\mathrm{{AU}}$  ;  $a_{{HW,out}}= {a_hw_out:.2f}\,\mathrm{{AU}}$"))
elif case.companion:
    zones_lines.append( Line2D([], [], color="green", linestyle="--", label=rf"H&W limit" "\n" rf"$a_{{HW}}={a_hw_in:.2f}\,\mathrm{{AU}}$"))
elif case.binary:
    zones_lines.append( Line2D([], [], color="green", linestyle="--", label=rf"H&W limit" "\n" rf"$a_{{HW}}={a_hw_out:.2f}\,\mathrm{{AU}}$"))


# Three separate legends
axes["legend"].axis("off")

for handles, x in zip([points, zones_lines], [0.8, 1.3]):
    if not handles:
        continue
    legend = axes["legend"].legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(x, 1),
        frameon=False
    )
    axes["legend"].add_artist(legend)

# ============================================================
simulation_parameter = "\n".join([
rf"$a_p = {a_p}\,\mathrm{{AU}}$",
rf"$t = {t_max}\,\mathrm{{yr}}$",
rf"$N_{{\mathrm{{orbits}}}}$ = {N_orbits:.2f}",
rf"$N_t$ = {resolution_t}",
rf"random phase seed = {random_seed}",
    rf"integrator = {integrator}",
f"binary: {case.binary}",
f"companion: {case.companion}",
f"planet: {case.planet}",
f"MEGNO: {case.megno}",
])

axes["param"].text(
    0.1, 0.5, simulation_parameter,
    ha="left", va="bottom", fontsize=10,
)

# ============================================================
# Indices des instants affichés (le dernier point est toujours inclus)
frames = np.linspace(1, len(t) - 1, n_frames).astype(int)

def update(k):
    start = 0 if trail_years is None else np.searchsorted(t, t[k] - trail_years)

    for trail, i, color in trails:
        xy = np.vstack([pos[start:k:trail_stride, i, :2], pos[k, i, :2]])
        segments = np.stack([xy[:-1], xy[1:]], axis=1)
        rgba = np.tile(plt.matplotlib.colors.to_rgba(color), (len(segments), 1))
        rgba[:, 3] = np.linspace(0.5, 0.9, len(segments))
        trail.set_segments(segments)
        trail.set_color(rgba)

    for head, i in heads:
        head.set_data([pos[k, i, 0]], [pos[k, i, 1]])

    time_text.set_text(f"t = {t[k]:.1f} yr")

# Fige la mise en page pour éviter que les axes bougent entre les images
update(frames[0])
fig.canvas.draw()
fig.set_layout_engine("none")

ani = animation.FuncAnimation(fig, update, frames=frames,
                              interval=1000 / fps, blit=False)

# ============================================================
stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
outdir = Path(f"/Users/loic/repository/circumbinary_triples/data/{system.name}") / f"trajectory_{stamp}"

if save:
    outdir.mkdir(parents=True, exist_ok=True)
    suffix = "c" if case.companion and not case.binary else "f"
    if animation.writers.is_available("ffmpeg"):
        ani.save(outdir / f"trajectory_{suffix}.mp4", writer="ffmpeg", fps=fps, dpi=150)
    else:
        ani.save(outdir / f"trajectory_{suffix}.gif", writer="pillow", fps=fps, dpi=100)
else:
    plt.show()