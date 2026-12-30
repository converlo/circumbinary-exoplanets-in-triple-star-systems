import circumbinary_triples as ct
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from datetime import datetime
from pathlib import Path
from functools import partial

# ============================================================
a_p = 10
m_p = 1e-6  
system = ct.get("WDS08403+1921", m_p=m_p, a_p=a_p)

a_AB, a_C = system.binary.orbit.a, system.companion.orbit.a
e_AB, e_C = system.binary.orbit.e, system.companion.orbit.e

sz, delta_sz = (1.40, 6.52), 0.01
HW_in, HW_out = system.Holman_Wiegert()

N_random_realization = 50
random_seed = 2

case = ct.Case(binary=True, companion=True, planet=True,
               physical_luminosity=True, megno=True)

r_max_A, r_max_B, r_min_C = system.muB * system.binary.orbit.a * (1 + system.binary.orbit.e), system.muA * system.binary.orbit.a * (1 + system.binary.orbit.e), system.companion.orbit.a * (1 - system.companion.orbit.e)
a_S_A, a_S_B, a_S_C = system.binary.orbit.a * (0.464 - 0.380*system.muB - 0.631*system.binary.orbit.e + 0.586*system.muB*system.binary.orbit.e + 0.150*system.binary.orbit.e**2 - 0.198*system.muB*system.binary.orbit.e**2), system.binary.orbit.a * (0.464 - 0.380*system.muA - 0.631*system.binary.orbit.e + 0.586*system.muA*system.binary.orbit.e + 0.150*system.binary.orbit.e**2 - 0.198*system.muA*system.binary.orbit.e**2), system.companion.orbit.a * (0.464 - 0.380*(1 - system.muC) - 0.631*system.companion.orbit.e + 0.586*(1 - system.muC)*system.companion.orbit.e + 0.150*system.companion.orbit.e**2 - 0.198*(1 - system.muC)*system.companion.orbit.e**2) 
a_p_min, a_p_max, N_a_p = max(r_max_A + a_S_A, r_max_B + a_S_B), r_min_C - a_S_C, 30

t_max = 1e5
resolution_t = 10000
points_per_orbit = 50
integrator = "IAS15"

# ============================================================
def simulate(system, rng):
    system = ct.random_phases(system, rng)
    sim = ct.sim_parameters(ct.build_system(system, case=case), integrator=integrator)
    dt_max = sim.dt                          # P_short / n_dt, fixé par sim_parameters
    dt_out = t_max / (resolution_t - 1)      # intervalle entre deux sorties
    sim.dt = dt_out / np.ceil(dt_out / dt_max)
    n_orbits = t_max / system.period("planet")
    return ct.trajectory(sim=sim, system=system, n_orbits=n_orbits,
                         resolution_t=resolution_t, case=case)

"""
axis = ct.SweepAxis.lin("planet.orbit.a", a_p_min, a_p_max, N_a_p)
grid = np.array(axis.values)
step = grid[1] - grid[0]

results_megno = ct.sweep(
    system, axis, simulate=simulate,
    observables={
        "final MEGNO": partial(ct.final_megno, case=case),
    },
    n_realizations=N_random_realization, seed=random_seed,
)
final_megno_mean = np.mean(results_megno.array("final MEGNO"), axis=1)
"""
results_megno_t = ct.sweep(
    system, ct.SweepAxis.explicit("planet.orbit.a", [a_p]), simulate=simulate,
    observables={
        "t": partial(ct.t, case=case),
        "MEGNO": partial(ct.megno, case=case),
    },
    n_realizations=1, seed=random_seed,
)

t = results_megno_t.array("t")[0, 0]
megno = results_megno_t.array("MEGNO")[0, 0]

# ============================================================
def sci(x):
    """Format LaTeX : 10^k, ou m × 10^k (à utiliser entre des $)."""
    m, k = f"{x:e}".split("e")
    m, k = float(m), int(k)
    if m == 1:
        return rf"10^{{{k}}}"
    return rf"{m:g}\times 10^{{{k}}}"

# ============================================================
header = (f"{system.name} system\n"
          r"Earth-like planet  $m_p=10^{-6}\,\mathrm{M}_\odot$")

parameters = [
    rf"$t_{{\mathrm{{max}}}}$ = {sci(t_max)} yr",
    rf"$N_t$ = {int(resolution_t)}",
    rf"integrator = {integrator}",
    rf"random phase seed = {random_seed}",
    f"binary: {case.binary}",
    f"companion: {case.companion}",
    f"planet: {case.planet}",
    f"MEGNO: {case.megno}",
]

# ============================================================
def make_figure(header):
    fig, axd = plt.subplot_mosaic(
        [["info",   "."],
         ["main",   "."],
         ["legend", "param"]],
        figsize=(12, 8),
        gridspec_kw={"height_ratios": [2, 14, 3], "width_ratios": [8, 1],
                     "hspace": 0.1, "wspace": 0.05},
    )
    for key in ("info", "legend", "param"):
        axd[key].axis("off")
    axd["info"].text(0, 0, header, transform=axd["info"].transAxes,
                     ha="left", va="bottom", fontsize=10)
    axd["main"].spines[["top", "right"]].set_visible(False)
    return fig, axd

def param_panel(ax, lines):
    ax.text(0, -0.15, "\n".join(lines), transform=ax.transAxes,
            ha="left", va="bottom", fontsize=10)

"""
# --- Figure 1 : MEGNO final en fonction de a_p ---------------
fig_a, axd = make_figure(header)
ax = axd["main"]

all_values = results_megno.array("final MEGNO")          # (N_a_p, N_real)
ax.plot(np.repeat(grid, all_values.shape[1]), all_values.ravel(),
        ".", color="grey", alpha=0.4, ms=4)
ax.plot(grid, final_megno_mean, color="steelblue", lw=1)
ax.axhline(2, color="black", linestyle=":", lw=1)

# échelle log, en laissant libre le haut du cadre pour le bandeau
ax.set_yscale("log")
y_data_max = max(np.nanmax(all_values), 10)
ax.set_ylim(1, y_data_max ** (1 / 0.78))

# bandeau : x en UA, y en fraction du cadre
band = ax.get_xaxis_transform()
ax.axvspan(sz[0], sz[1], 0.84, 0.94, color="green", alpha=0.20, zorder=0)
ax.axvline(HW_in, 0.84, 0.94, color="green", linestyle="--")
ax.axvline(HW_out, 0.84, 0.94, color="green", linestyle="--")

y_star = 0.89
ax.hlines(y_star, a_C * (1 - e_C), a_C * (1 + e_C), color="gold", lw=3,
          transform=band)
stars = {
    "A": (-system.muB * a_AB, "red"),
    "B": (system.muA * a_AB, "orange"),
    "C": (a_C, "gold"),
}
for name, (x, color) in stars.items():
    ax.plot(x, y_star, "o", color=color, markersize=9, transform=band)
    ax.text(x, y_star + 0.04, name, ha="center", va="bottom", transform=band)

ax.set_xlim(-1, a_C * (1 + e_C) + 2)
ax.set_xlabel(r"$a_p$ (AU)")
ax.set_ylabel(rf"$\langle Y \rangle (t = {sci(t_max)}$ yr)")

star_labels = {
    "A": rf"$m_A={system.binary.m_A}\,\mathrm{{M}}_\odot$",
    "B": rf"$m_B={system.binary.m_B}\,\mathrm{{M}}_\odot$  ;  $a_{{AB}}={a_AB:.2f}$ AU  ;  $e_{{AB}}={e_AB:.2f}$",
    "C": rf"$m_C={system.companion.m_C}\,\mathrm{{M}}_\odot$  ;  $a_C={a_C:.2f}$ AU  ;  $e_C={e_C:.2f}$",
}
points = [Line2D([], [], marker="o", linestyle="None", color=stars[n][1],
                 label=star_labels[n]) for n in stars]
zones = [
    Patch(facecolor="green", alpha=0.20,
          label="Stability Zone (SZ)\n"
                rf"$a_{{SZ,in}}={sz[0]:.2f}\pm{delta_sz:.2f}$  ;  $a_{{SZ,out}}={sz[1]:.2f}\pm{delta_sz:.2f}$ AU"),
    Line2D([], [], color="green", linestyle="--",
           label="H&W limit\n"
                 rf"$a_{{HW,in}}={HW_in:.2f}$ AU  ;  $a_{{HW,out}}={HW_out:.2f}$ AU"),
]
curves = [
    Line2D([], [], color="grey", marker=".", linestyle="None", label="Realizations"),
    Line2D([], [], color="black", linestyle=":", label=r"$\langle Y \rangle = 2$"),
]
ax.legend(handles=curves, loc="center right", frameon=False)

for handles, x in zip((points, zones), (-0.05, 0.5)):
    axd["legend"].add_artist(axd["legend"].legend(
        handles=handles, loc="upper left", bbox_to_anchor=(x, 0.7),
        frameon=False))

param_panel(axd["param"], [
    rf"$a_{{p,min}}$ = {grid[0]:.2f} AU",
    rf"$a_{{p,max}}$ = {grid[-1]:.2f} AU",
    f"step = {step:.3f} AU",
    rf"$N_{{\mathrm{{realizations}}}}$ = {N_random_realization}",
    *parameters,
])
"""
# --- Figure 2 : MEGNO en fonction du temps -------------------
fig_t, axd = make_figure(header + rf"  ;  $a_p={a_p:.2f}$ AU")
ax = axd["main"]
ax.plot(t[1:], megno[1:], color="steelblue", lw=1)        # <Y>(0) = 0 exclu
ax.axhline(2, color="black", linestyle=":", lw=1)
ax.set_xscale("log")
ax.set_xlabel("t (yr)")
ax.set_ylabel(r"$\langle Y \rangle (t)$")
ax.grid(True, alpha=0.3)

axd["legend"].legend(handles=[
    Line2D([], [], color="black", linestyle=":", label=r"$\langle Y \rangle = 2$"),
], loc="center", frameon=False, bbox_to_anchor=(0.5, 0.3))
param_panel(axd["param"], ["realization 0", *parameters])


# ============================================================
suffix = {(True, True): "f", (False, True): "b", (True, False): "c"}[
    (case.binary, case.companion)]

stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
outdir = (
    Path(f"/Users/loic/repository/circumbinary_triples/data/{system.name}")
    / f"megno_{stamp}"
)

save = True
if save:
    outdir.mkdir(parents=True, exist_ok=True)
    #fig_a.savefig(outdir / f"megno_a_p_{suffix}.png", dpi=300, bbox_inches="tight")
    fig_t.savefig(outdir / f"megno_t_{suffix}.png", dpi=300, bbox_inches="tight")
else :
    plt.show()









