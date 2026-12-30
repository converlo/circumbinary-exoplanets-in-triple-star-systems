import circumbinary_triples as ct
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from datetime import datetime
from pathlib import Path
from matplotlib.collections import LineCollection
from functools import partial
from matplotlib.ticker import FormatStrFormatter

# ============================================================
a_p = 2
system = ct.get("WDS08403+1921", m_p=1e-6, a_p=a_p)

t_max = 100000
resolution_t, N_random_realization = 100000, 2 #3142453
random_seed = 2

save = 1

# ============================================================
case1 = ct.Case(binary=True, companion=True, planet=True, physical_luminosity=True, megno=False)
case2 = ct.Case(binary=False, companion=True, planet=True, physical_luminosity=True, megno=False)
case3 = ct.Case(binary=True, companion=False, planet=True, physical_luminosity=True, megno=False)

axis = ct.SweepAxis.explicit("planet.orbit.a", [a_p])

for case in (case2,):
    print(f"{case}:")
    def simulate(system, rng):    
        system = ct.random_phases(system, rng)
        N_orbits = t_max / system.period("planet")
        sim = ct.sim_parameters(ct.build_system(system, case=case), n_dt=100, integrator = "whfast")
        dt_max = sim.dt                          # P_short / n_dt, fixé par sim_parameters
        dt_out = t_max / (resolution_t - 1)      # intervalle entre deux sorties
        sim.dt = dt_out / np.ceil(dt_out / dt_max)
        return ct.trajectory(sim=sim, system=system, n_orbits=N_orbits, resolution_t=resolution_t, case=case)

    observables = {
        "t": ct.t,
        "T": partial(ct.temperature, case=case),
        "T_mean": partial(ct.mean_temperature, case=case),
        "T_std": partial(ct.std_temperature, case=case),
    }

    results = ct.sweep(system, axis, simulate=simulate, observables=observables,
                   n_realizations=N_random_realization, seed=random_seed)

    t = results.array("t")[0, 0]
    T = results.array("T")[0, 0]  - 273.15        # K -> °C, 1re réalisation
    T_mean_j = results.array("T_mean")[0] - 273.15 # moyenne temporelle de la réalisation j
    T_mean = results.mean("T_mean")[0]  - 273.15 # moyenne sur les réalisations
    err_T_mean = np.std(T_mean_j, ddof=1) / np.sqrt(N_random_realization)
    T_std = results.mean("T_std")[0]

# ============================================================
    fig_s, axd = plt.subplot_mosaic(
    [["info",   "."],
     ["s",      "."],
     ["legend", "param"]],
    figsize=(12, 8),
    gridspec_kw={"height_ratios": [2, 14, 3], "width_ratios": [8, 1],
                 "hspace": 0, "wspace": 0.2},
    )
    ax_info, ax_T_t = axd["info"], axd["s"]
    ax_legend, ax_simu_param = axd["legend"], axd["param"]

    ax_info.axis("off")
    ax_legend.axis("off")

    ax_info.text(
    0, 0.8, f"{system.name} system\n"
    rf"Earth-like planet  $m_p=10^{{-6}}\,\mathrm{{M}}_\odot$  ;  $a_p = {a_p:.2f}\,\mathrm{{AU}}$  ;  $P_p = {system.period("planet"):.2f}\,\mathrm{{yr}}$  ;  $A=0.3$",
    transform=ax_info.transAxes, ha="left", va="bottom", fontsize=10
    )

# ============================================================
    points = np.column_stack((t, T))
    segments = np.stack([points[:-1], points[1:]], axis=1)
    lc = LineCollection(segments, cmap='RdYlBu_r', linewidth=0.7)
    lc.set_array(0.5 * (T[:-1] + T[1:]))   # couleur selon T
    ax_T_t.add_collection(lc)
    ax_T_t.autoscale_view()

    cax = ax_T_t.inset_axes([1.02, 0, 0.02, 1])
    cbar = fig_s.colorbar(lc, cax=cax, label="T (°C)")
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))

    ax_T_t.axhspan(0, 100, color="deepskyblue", alpha=0.1, zorder=0)
    ax_T_t.axhline(T_mean, color="black", linestyle="--", alpha=0.5)

    ax_T_t.set_xlabel("t (yr)")
    ax_top = ax_T_t.secondary_xaxis(
    "top",
    functions=(lambda x: x / system.period("planet"),     # années -> périodes planétaires
               lambda n: n * system.period("planet")),    # périodes -> années
    )
    ax_top.set_xlabel(r"$t / P_p$")

    ax_T_t.set_ylabel(r"$T_\mathrm{eq}$ (°C)")
    lim = 2 * T_std
    ax_T_t.set_ylim(T_mean - 8, T_mean + 8)
    ax_T_t.spines[["top", "right"]].set_visible(False)

    # ============================================================
    zones = [Patch(facecolor="deepskyblue", alpha=0.10,
               label="Liquid water temperature\nT = 0–100 °C")]

    hlines = [Line2D([], [], color="black", linestyle="--", alpha=0.5,
                 label=f"Mean equilibrium temperature\n${T_mean:.2f}\pm {err_T_mean:.2f}$ °C")]

    ax_legend.legend(handles=zones + hlines, loc="upper center", ncols=2,
                 frameon=False, columnspacing=5, bbox_to_anchor=(0.5, 0.6))

    # ============================================================
    simulation_parameter = "\n".join([
    rf"$a_p = {a_p}\,\mathrm{{AU}}$",
    rf"$N_{{\mathrm{{orbits}}}}$ = {t_max/system.period("planet"):.2f}",
    rf"$N_t$ = {resolution_t}",
    rf"$N_{{\mathrm{{realizations}}}}$ = {N_random_realization}",
    rf"random phase seed = {random_seed}",
    f"binary: {case.binary}",
    f"companion: {case.companion}",
    f"planet: {case.planet}",
    f"MEGNO: {case.megno}",
    ])

    ax_simu_param.axis("off")
    ax_simu_param.text(
    0, -0, simulation_parameter,
    transform=ax_simu_param.transAxes, ha="left", va="bottom", fontsize=10,
    )

    # ============================================================
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    outdir = (
    Path(f"/Users/loic/repository/circumbinary_triples/data/{system.name}")
    / f"T_t_{case}_{stamp}"
    )
    if save:
        outdir.mkdir(parents=True, exist_ok=True)
        fig_s.savefig(outdir / f"T_t_{case}.png", dpi=300, bbox_inches="tight")
    else:
        plt.show()