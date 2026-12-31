import circumbinary_triples as ct
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from datetime import datetime
from pathlib import Path
from functools import partial

# ============================================================
system = ct.get("WDS08403+1921", m_p=1e-6)

a_AB = system.binary.orbit.a
a_C = system.companion.orbit.a
a_p = system.planet.orbit.a

m_A = system.binary.m_A
m_B = system.binary.m_B
m_C = system.companion.m_C

e_AB = system.binary.orbit.e
e_C = system.companion.orbit.e

# ============================================================
r_max_A, r_max_B, r_min_C = system.muB * system.binary.orbit.a * (1 + system.binary.orbit.e), system.muA * system.binary.orbit.a * (1 + system.binary.orbit.e), system.companion.orbit.a * (1 - system.companion.orbit.e)
a_S_A, a_S_B, a_S_C = system.binary.orbit.a * (0.464 - 0.380*system.muB - 0.631*system.binary.orbit.e + 0.586*system.muB*system.binary.orbit.e + 0.150*system.binary.orbit.e**2 - 0.198*system.muB*system.binary.orbit.e**2), system.binary.orbit.a * (0.464 - 0.380*system.muA - 0.631*system.binary.orbit.e + 0.586*system.muA*system.binary.orbit.e + 0.150*system.binary.orbit.e**2 - 0.198*system.muA*system.binary.orbit.e**2), system.companion.orbit.a * (0.464 - 0.380*(1 - system.muC) - 0.631*system.companion.orbit.e + 0.586*(1 - system.muC)*system.companion.orbit.e + 0.150*system.companion.orbit.e**2 - 0.198*(1 - system.muC)*system.companion.orbit.e**2) 

#a_p_min, a_p_max, N = max(r_max_A + a_S_A, r_max_B + a_S_B), r_min_C - a_S_C, 30
a_p_min, a_p_max, N = 1, 2, 30
step = (a_p_max - a_p_min) / (N-1)

N_orbits, resolution_t, N_random_realization = 10000, 10000, 2
random_seed = 2

save = 0

# ============================================================
case = ct.Case(binary=True, companion=False, planet=True, megno=False)

def simulate(system, rng):    
    system = ct.random_phases(system, rng)
    sim = ct.sim_parameters(ct.build_system(system, case=case), integrator = "whfast")
    dt_max = sim.dt
    dt_out = N_orbits * system.period("planet") / (resolution_t - 1)
    sim.dt = dt_out / np.ceil(dt_out / dt_max)
    return ct.trajectory(sim=sim, system=system, n_orbits=N_orbits, resolution_t=resolution_t, case=case)

observables = {
    "Stability": partial(ct.is_stable, case=case),
}

axis = ct.SweepAxis.lin("planet.orbit.a", a_p_min, a_p_max, N)
grid = np.array(axis.values) #(N)

results = ct.sweep(system, axis, simulate=simulate, observables=observables, n_realizations=N_random_realization, seed=random_seed)
stability = results.array("Stability") #(N, N_random_real)
f_stable = stability.mean(axis=1)

names = ["A"]
if case.binary:
    names.append("B")
if case.planet:
    names.append("p")
if case.companion:
    names.append("C")

# ============================================================
stable = f_stable == 1

edges = np.diff(np.r_[0, stable.astype(int), 0])
starts = np.flatnonzero(edges == 1)        # premier indice de chaque bloc
ends = np.flatnonzero(edges == -1) - 1     # dernier indice (inclus)

sz = None
if starts.size:
    k = np.argmax(grid[ends] - grid[starts])
    sz = (grid[starts[k]], grid[ends[k]])

# ============================================================
fig_s, axd = plt.subplot_mosaic(
    [["info",   "."],
     ["s",      "."],
     ["legend", "param"]],
    figsize=(12, 8),
    gridspec_kw={"height_ratios": [2, 14, 3], "width_ratios": [8, 1],
                 "hspace": 0.1, "wspace": 0.05},
)
ax_info, ax_s = axd["info"], axd["s"]
ax_legend, ax_simu_param = axd["legend"], axd["param"]

ax_info.axis("off")
ax_legend.axis("off")

ax_info.text(
    0, 0, f"{system.name} system\n"
    rf"Earth-like planet  $m_p={ct.sci(system.planet.m_p)}\,\mathrm{{M}}_\odot$  ;  Bond albedo $A=0.3$",
    transform=ax_info.transAxes, ha="left", va="bottom", fontsize=10,
)

ax_s.bar(grid, f_stable, width=np.gradient(grid),
         color="steelblue", edgecolor="white", linewidth=0.7)

if sz is not None:
    if case.binary and case.companion:
        ax_s.axvspan(sz[0], sz[1], 0.84, 0.94, color="green", alpha=0.20, zorder=0)
    elif case.binary:
        ax_s.axvspan(sz[0], a_C * (1 + e_C) + 2, 0.84, 0.94, color="green", alpha=0.20, zorder=0)
    elif case.companion:
        ax_s.axvspan(0, sz[1] + 2, 0.84, 0.94, color="green", alpha=0.20, zorder=0)

# Lignes verticales
HW_in, HW_out = system.Holman_Wiegert()
if case.binary:
    ax_s.axvline(HW_in, 0.84, 0.94, color="green", linestyle="--")
if case.companion:
    ax_s.axvline(HW_out, 0.84, 0.94, color="green", linestyle="--")
    

# Étoiles, dans un bandeau au-dessus des barres
y_star = 1.12
if case.companion:
    ax_s.hlines(y_star, a_C * (1 - e_C), a_C * (1 + e_C), color="gold", lw=3)

positions = {
    "A": (-system.muB * a_AB, "red"),
    "B": (system.muA * a_AB, "orange"),
    "C": (a_C, "gold"),
}

for name in names:
    if name in positions:
        x, color = positions[name]
        ax_s.plot(x, y_star, "o", color=color, markersize=9)
        ax_s.text(x, y_star + 0.05, name, ha="center", va="bottom")

ax_s.set_xlabel(r"Initial $a_p$ from binary's barycenter (AU)")
ax_s.set_ylabel("Stable orbit fraction")
if case.companion:
    ax_s.set_xlim(-1, a_C * (1 + e_C) + 2)
else:
    ax_s.set_xlim(-0.5, a_p_max)
ax_s.set_ylim(0, 1.25)
ax_s.set_yticks(np.linspace(0, 1, 6))
ax_s.spines[["top", "right"]].set_visible(False)

# ============================================================
labels = {
    "A": rf"$m_A={m_A}\,\mathrm{{M}}_\odot$",
    "B": rf"$m_B={m_B}\,\mathrm{{M}}_\odot$  ;  $a_{{AB}}={a_AB:.2f}\,\mathrm{{AU}}$  ;  $e_{{AB}}={e_AB:.2f}$",
    "C": rf"$m_C={m_C}\,\mathrm{{M}}_\odot$  ;  $a_C={a_C:.2f}\,\mathrm{{AU}}$  ;  $e_C={e_C:.2f}$",
}

points = [
    Line2D([], [], marker="o", linestyle="None",
           color=positions[name][1], label=labels[name])
    for name in names
    if name in positions
]

precision = "3"
zones = []
if sz is not None:
    zones.append(Patch(facecolor="green", alpha=0.20,
                       label="Stability Zone (SZ)\n"
                             rf"$a_{{SZ,in}} = {sz[0]:.{precision}f}\pm{step:.{precision}f}$  ;  $a_{{SZ,out}} = {sz[1]:.{precision}f}\pm{step:.{precision}f}\,\mathrm{{AU}}$"))

if case.companion and case.binary:
    vlines = [
        Line2D([], [], color="green", linestyle="--",
        label="H&W limit\n" rf"$a_{{HW,in}}={HW_in:.{precision}f}\,\mathrm{{AU}}$  ;  $a_{{HW,out}}={HW_out:.{precision}f}\,\mathrm{{AU}}$")
    ]
elif case.companion:
    vlines = [
        Line2D([], [], color="green", linestyle="--",
        label="H&W limit\n" rf" $a_{{HW,out}}={HW_out:.{precision}f}\,\mathrm{{AU}}$")
        ]
elif case.binary:
    vlines = [
        Line2D([], [], color="green", linestyle="--",
        label="H&W limit\n" rf"$a_{{HW,in}}={HW_in:.{precision}f}\,\mathrm{{AU}}$")
    ]

for handles, x, y in zip((points, zones, vlines), (-0.05, 0.5, 0.5), (0.7, 0.7, 0.2)):
    ax_legend.add_artist(ax_legend.legend(
        handles=handles, loc="upper left",
        bbox_to_anchor=(x, y), frameon=False,
    ))

# ============================================================

simulation_parameter = "\n".join([
    rf"$N_{{\mathrm{{orbits}}}}$ = {N_orbits}",
    rf"$N_t$ = {resolution_t}",
    rf"$N_{{\mathrm{{realizations}}}}$ = {N_random_realization}",
    rf"random phase seed = {random_seed}",
    f"binary: {case.binary}",
    f"companion: {case.companion}",
    f"planet: {case.planet}",
    f"MEGNO: {case.megno}",
    f"$a_{{p,min}}: {a_p_min:.2f}",
    f"$a_{{p,max}}: {a_p_max:.2f}",
    f"step = {step}"
])

ax_simu_param.axis("off")
ax_simu_param.text(
    0, -0.15, simulation_parameter,
    transform=ax_simu_param.transAxes, ha="left", va="bottom", fontsize=10,
)

# ============================================================

stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

outdir = (
    Path(f"/Users/loic/repository/circumbinary_triples/data/{system.name}")
    / f"sz_{stamp}"
)

if save:
    outdir.mkdir(parents=True, exist_ok=True)
    fig_s.savefig(outdir / "sz.png", dpi=300,bbox_inches="tight")
else:
    plt.show()