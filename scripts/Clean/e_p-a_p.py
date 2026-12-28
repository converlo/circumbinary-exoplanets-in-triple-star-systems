"""
2 figures:
- une avec 2 plot de la moyenne sur les tirages de phases aélatoires des variation de a_p et e_p en fonction de a_p initial et erreur bar lié au moyenne
- une avec 2 plot de variation de a et e au cours du temps pour un a donné
à chaque fois system ... planet ..., légende et simulation_parameter à droite
"""


import circumbinary_triples as ct

import numpy as np
import matplotlib.pyplot as plt
from functools import partial

from datetime import datetime
from pathlib import Path

# ============================================================
a_p = 2
m_p = 1e-6
t_max = 10000 # yr
points_per_binary_orbit = 50
sz, delta_sz = [1.40, 6.52], 0.01

random_seed = 2

system = ct.get("WDS08403+1921", m_p=m_p, a_p=a_p)
case = ct.Case(binary=False, companion=True, planet=True, 
               physical_luminosity=True, megno=False)

P_p = np.sqrt(a_p**3 / (system.mAB + m_p))
P_bin = np.sqrt(system.binary.orbit.a**3 / system.mAB)

N_orbits, N_random_realization = t_max / P_p, 30
P_short = P_bin if case.binary else P_p
resolution_t = int(np.ceil(t_max / P_short * points_per_binary_orbit)) + 1


# ============================================================
def simulate(system, rng):    
    system = ct.random_phases(system, rng)
    sim = ct.sim_parameters(ct.build_system(system, case=case), integrator = "whfast")
    return ct.trajectory(sim=sim, system=system, n_orbits=N_orbits, resolution_t=resolution_t, case=case)

axis = ct.SweepAxis.explicit("planet.orbit.a", [system.planet.orbit.a])
grid = np.array(axis.values) 
observables = {
    "t":  ct.t,
    "e_p": partial(ct.e_p, case=case),
    "a_p": partial(ct.a_p, case=case),
    "Delta_e_p": partial(ct.Delta_e_p, case=case),
    "Delta_a_p": partial(ct.Delta_a_p, case=case),
}

results = ct.sweep(system, axis, simulate=simulate, observables=observables,
                   n_realizations=N_random_realization, seed=random_seed)

t = results.array("t")[0, 0]

# ============================================================
stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
outdir = Path(f"/Users/loic/repository/circumbinary_triples/data/{system.name}") / f"e_p-a_p_{stamp}"
save = True

simulation_parameter = "\n".join([
rf"$a_p = {a_p}\,\mathrm{{AU}}$",
rf"$t = {t_max}\,\mathrm{{yr}}$",
rf"$N_{{\mathrm{{orbits}}}}$ = {N_orbits:.2f}",
rf"$N_t$ = {resolution_t}",
rf"random phase seed = {random_seed}",
f"binary: {case.binary}",
f"companion: {case.companion}",
f"planet: {case.planet}",
f"MEGNO: {case.megno}",
])

# ============================================================
for fig, axes, name, var in (fig_e_t, fig_a_t), (axes_e_t, axes_a_t), ("e_p", "a_p"), (e_p, a_p):

    e_p = results.array("e_p")[0, 0] #choisir indice a_p = a_p
    Delta_e_p = results.array("Delta_e_p")[0, 0] 
    Delta_e_mean = np.mean(Delta_e_p) # median sur les réalisations
    err_Delta_e_mean = np.std(Delta_e_p, ddof=1) / np.sqrt(N_random_realization)

    fig, axes = plt.subplot_mosaic(
        [["info", "."],
        ["plot", "param"],
        ["legend", "."]],
        figsize=(15, 8),
        gridspec_kw={"width_ratios": [8, 1], "height_ratios": [1, 14, 3],
                 "hspace": 0, "wspace": 0},
        layout="constrained",
        )

    for key in ("info", "legend", "param"):
        axes[key].axis("off")

    axes["info"].text(
        0, 0.2, f"{system.name} system\n"
        rf"Earth-like planet  $m_p=10^{{-6}}\,\mathrm{{M}}_\odot$  ;  $a_p = {a_p:.2f}\,\mathrm{{AU}}$  ;  $P_p = {P_p:.2f}\,\mathrm{{yr}}$  ;  $A=0.3$",
        ha="left", va="bottom", fontsize=10,
    )

    axes["plot"].grid(True, alpha=0.3)
    axes["plot"].set(xlabel="t (yr)", ylabel="$e_p$")
    axes["plot"].secondary_xaxis(
        "top",
        functions=(lambda x: x / P_p,     # années -> périodes planétaires
               lambda n: n * P_p),    # périodes -> années
        )
    axes["plot"].secondary_xaxis.set_xlabel(r"$t / P_p$")
    axes["plot"].plot(t, e_p, )
    
    axes["param"].text(
            0.1, 0.5, simulation_parameter,
            ha="left", va="bottom", fontsize=10,
        )

    



    if save:
        outdir.mkdir(parents=True, exist_ok=True)
        if case.binary and case.companion :
            fig.savefig(outdir / "{name}_f.png", dpi=300, bbox_inches="tight")
        elif case.companion :
            fig.savefig(outdir / "{name}_b.png", dpi=300, bbox_inches="tight")        
        elif case.binary :
            fig.savefig(outdir / "{name}_c.png", dpi=300, bbox_inches="tight")


# ============================================================
