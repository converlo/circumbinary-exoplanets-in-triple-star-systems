import circumbinary_triples as ct
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from datetime import datetime
from pathlib import Path
from functools import partial

# ============================================================
a_p = 2                                  # AU, a_p de la figure temporelle
m_p = 1e-6                               # M_sun
t_max = 1000                            # yr
points_per_orbit = 50                    # par période la plus courte

sz, delta_sz = (1.40, 6.52), 0.01        # AU, bornes de la SZ


N_a_p = 50
N_random_realization = 1
random_seed = 2

system = ct.get("WDS08403+1921", m_p=m_p, a_p=a_p)
case = ct.Case(binary=True      , companion=True, planet=True,
               physical_luminosity=True, megno=False)

def period(a, mass):
    return np.sqrt(a**3 / mass) 

P_planet = period(system.planet.orbit.a, system.mAB + system.planet.m_p)
P_short = period(system.binary.orbit.a, system.mAB) if case.binary else P_planet
resolution_t = int(np.ceil(t_max / P_short * points_per_orbit)) + 1
N_orbits = t_max / P_planet

# ============================================================
def simulate(system, rng):
    system = ct.random_phases(system, rng)
    sim = ct.sim_parameters(ct.build_system(system, case=case), integrator="whfast")
    return ct.trajectory(sim=sim, system=system, n_orbits=N_orbits,
                         resolution_t=resolution_t, case=case)

# Balayage : seuls les scalaires sont gardés en mémoire
axis_sz = ct.SweepAxis.lin("planet.orbit.a", sz[0], sz[1], N_a_p)

results_sz = ct.sweep(
    system, axis_sz, simulate=simulate,
    observables={
        "Delta_a_p": partial(ct.Delta_a_p, case=case),
        "Delta_e_p": partial(ct.Delta_e_p, case=case),
    },
    n_realizations=N_random_realization, seed=random_seed,
)

# Série temporelle : mêmes phases que la réalisation 0 du balayage
results_t = ct.sweep(
    system, ct.SweepAxis.explicit("planet.orbit.a", [a_p]), simulate=simulate,
    observables={
        "t": partial(ct.t, case=case),
        "a_p": partial(ct.a_p, case=case),
        "e_p": partial(ct.e_p, case=case),
    },
    n_realizations=1, seed=random_seed,
)

# --- Données ------------------------------------------------
grid = np.array(axis_sz.values)

Delta_a_p = results_sz.array("Delta_a_p")    # (N_a_p, N_random_realization)
Delta_e_p = results_sz.array("Delta_e_p")

Delta_a_mean = Delta_a_p.mean(axis=1)
Delta_e_mean = Delta_e_p.mean(axis=1)
Delta_a_err = Delta_a_p.std(axis=1, ddof=1) / np.sqrt(N_random_realization)
Delta_e_err = Delta_e_p.std(axis=1, ddof=1) / np.sqrt(N_random_realization)

t = results_t.array("t")[0, 0]
a_t = results_t.array("a_p")[0, 0]
e_t = results_t.array("e_p")[0, 0]

P_p = period(a_p, system.mAB + m_p)

idx_min = np.argmin(Delta_e_mean)
a_MER = grid[idx_min]
a_MER_Gianuzzi = system.Gianuzzi()

# ============================================================
def make_figure(header):
    """Mise en page commune : titre, 2 panneaux, colonne de droite."""
    fig, axd = plt.subplot_mosaic(
        [["info", "."],
         ["top", "side"],
         ["bottom", "side"]],
        figsize=(14, 9),
        gridspec_kw={"width_ratios": [8, 2], "height_ratios": [1, 7, 7],
                     "hspace": 0.05, "wspace": 0.02},
        layout="constrained",
    )
    axd["info"].axis("off")
    axd["side"].axis("off")
    axd["info"].text(0, 0, header, transform=axd["info"].transAxes,
                     ha="left", va="bottom", fontsize=10)
    axd["bottom"].sharex(axd["top"])
    for key in ("top", "bottom"):
        axd[key].grid(True, alpha=0.3)
        axd[key].spines[["top", "right"]].set_visible(False)
    return fig, axd


def side_panel(ax, handles, parameters):
    ax.legend(handles=handles, loc="upper left", frameon=False)
    ax.text(0.03, 0, "\n".join(parameters), transform=ax.transAxes,
            ha="left", va="bottom", fontsize=10)


common_parameters = [
    rf"$t_{{\mathrm{{max}}}}$ = {t_max} yr",
    f"points per orbit = {points_per_orbit}",
    rf"random phase seed = {random_seed}",
    f"binary: {case.binary}",
    f"companion: {case.companion}",
    f"planet: {case.planet}",
    f"MEGNO: {case.megno}",
]

planet_line = rf"Earth-like planet  $m_p=10^{{-6}}\,\mathrm{{M}}_\odot$"


# --- Figure 1 : Delta a_p et Delta e_p en fonction de a_p ----
fig_sz, axd = make_figure(f"{system.name} system\n{planet_line}")

for key, mean, err, label in (
    ("top", Delta_a_mean, Delta_a_err, r"$\langle\Delta a_p\rangle$ (AU)"),
    ("bottom", Delta_e_mean, Delta_e_err, r"$\langle\Delta e_p\rangle$"),
):
    axd[key].errorbar(grid, mean, yerr=err, fmt="o-", color="steelblue",
                      ms=4, lw=1, capsize=3)
    axd[key].axvline(a_MER, color="blue", linestyle="--", label="MER")
    axd[key].axvline(a_MER_Gianuzzi, color="red", linestyle="--", label="MER_Gianuzzi")
    axd[key].set_ylabel(label)

axd["bottom"].set_xlabel(r"Initial $a_p$ (AU)")

side_panel(
    axd["side"],
    handles=[
        Line2D([], [], color="blue", linestyle="--", label="Minimum Eccentricity variation Region (MER)\n" 
                rf"$a_{{ME}} = 2.40\,\mathrm{{AU}}$"),
        Line2D([], [], color="red", linestyle="--", label="Predicted MER (Gianuzzi et al. 2026)\n" 
                rf"$a_{{\mathrm{{ME, Gianuzzi}}}} = {a_MER_Gianuzzi:.2f}\,\mathrm{{AU}}$"),
    ],
    parameters=[
        rf"$a_{{SZ,in}} = {sz[0]:.2f}\pm{delta_sz:.2f}$ AU",
        rf"$a_{{SZ,out}} = {sz[1]:.2f}\pm{delta_sz:.2f}$ AU",
        rf"$N_{{a_p}}$ = {N_a_p}",
        rf"$N_{{\mathrm{{realizations}}}}$ = {N_random_realization}",
        *common_parameters,
    ],
)


# --- Figure 2 : a_p(t) et e_p(t) -----------------------------
fig_t, axd = make_figure(
    f"{system.name} system\n{planet_line}"
    rf"  ;  $a_p = {a_p:.2f}\,\mathrm{{AU}}$  ;  $P_p = {P_p:.2f}\,\mathrm{{yr}}$"
)

axd["top"].plot(t, a_t, color="steelblue", lw=0.6)
axd["top"].set_ylabel(r"$a_p$ (AU)")
axd["bottom"].plot(t, e_t, color="darkorange", lw=0.6)
axd["bottom"].set_ylabel(r"$e_p$")
axd["bottom"].set_xlabel("t (yr)")

ax_top = axd["top"].secondary_xaxis(
    "top",
    functions=(lambda x: x / P_p,        # années -> périodes planétaires
               lambda n: n * P_p),       # périodes -> années
)
ax_top.set_xlabel(r"$t / P_p$")

side_panel(
    axd["side"],
    handles=[
        Line2D([], [], color="steelblue",
               label=rf"$a_p(t)$, $\Delta a_p$ = {np.ptp(a_t):.3g} AU"),
        Line2D([], [], color="darkorange",
               label=rf"$e_p(t)$, $\Delta e_p$ = {np.ptp(e_t):.3g}"),
    ],
    parameters=[
        rf"$a_p$ = {a_p} AU",
        rf"$N_t$ = {len(t)}",
        "realization 0",
        *common_parameters,
    ],
)


# ============================================================
suffix = {(True, True): "f", (False, True): "b", (True, False): "c"}[
    (case.binary, case.companion)]

stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
outdir = (
    Path(f"/Users/loic/repository/circumbinary_triples/data/{system.name}")
    / f"e_p-a_p_{stamp}"
)

save = True
if save:
    outdir.mkdir(parents=True, exist_ok=True)
    fig_sz.savefig(outdir / f"Delta_sz_{suffix}.png", dpi=300, bbox_inches="tight")
    fig_t.savefig(outdir / f"a_e_t_{suffix}.png", dpi=300, bbox_inches="tight")
else :
    plt.show()
