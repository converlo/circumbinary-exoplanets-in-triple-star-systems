import circumbinary_triples as ct

import matplotlib.pyplot as plt
import numpy as np

from datetime import datetime
from pathlib import Path

from matplotlib.lines import Line2D

# ============================================================
m_p = 1e-6

N_orbits = 100          # périodes planétaires intégrées, converge après 1000 périodes pour la température moyenne et les variations moyennes sur l'orbite planétaire
resolution_t = 5000     # instantanés par intégration, facteur 5 suffisant pour échantillonner la température et les variations moyennes sur l'orbite planétaire
N_real = 5             # réalisations de phases par a_p
seed = 2
integrator = "whfast"

N = 30
a_min, a_max = 1.5, 6                     # from stability simulation
albedo_min, albedo_max = 0.1, 0.7    # Bond albedo from highly absorbing ocean planet (0.1) to highly reflective icy/cloudy planet (0.7)

T_freeze, T_boil = 273.15, 373.15

save = 0

system = ct.get("WDS08403+1921", m_p=m_p)
case = ct.Case()

# ============================================================
def simulate(system, rng):
    system = ct.random_phases(system, rng)
    sim = ct.sim_parameters(ct.build_system(system, case=case), integrator=integrator)

    # WHFast : dt = fraction entière de l'intervalle de sortie, sans dépasser le dt par défaut
    dt_max = sim.dt
    dt_out = N_orbits * system.period("planet") / (resolution_t - 1)
    sim.dt = dt_out / np.ceil(dt_out / dt_max)

    return ct.trajectory(sim=sim, system=system, n_orbits=N_orbits,
                         resolution_t=resolution_t, case=case)

observables = {
    "T_mean": ct.mean_temperature,
    "T_std": ct.std_temperature,
    "T_min": ct.min_temperature,
    "T_max": ct.max_temperature,
}

axis_a = ct.SweepAxis.lin("planet.orbit.a", a_min, a_max, N)

results = ct.sweep(system, axis_a, simulate=simulate, observables=observables,
                   n_realizations=N_real, seed=seed)

# ============================================================
# Tableaux (N_a, N_real)
T_mean_real = results.array("T_mean")
T_std_real = results.array("T_std")
T_min_real = results.array("T_min")
T_max_real = results.array("T_max")

# Moyenne et dispersion sur les phases aléatoires, pour chaque a_p
T_mean_a = np.nanmean(T_mean_real, axis=1)
T_std_a = np.nanmean(T_std_real, axis=1)
T_mean_phase = np.nanstd(T_mean_real, axis=1)
T_std_phase = np.nanstd(T_std_real, axis=1)

# Mise à l'échelle en albédo : T ∝ (1 - A)^(1/4)
albedo_values = np.linspace(albedo_min, albedo_max, N)
albedo_correction = ((1 - albedo_values) / (1 - system.planet.albedo))**0.25

# Cartes (N_albedo, N_a)
T_mean_grid = np.outer(albedo_correction, T_mean_a)
T_std_grid = np.outer(albedo_correction, T_std_a)
T_min_grid = np.outer(albedo_correction, np.nanmin(T_min_real, axis=1))
T_max_grid = np.outer(albedo_correction, np.nanmax(T_max_real, axis=1))

# Zones habitables
#mask_AHZ = (T_mean_grid >= T_freeze) & (T_mean_grid <= T_boil)
mask_PHZ = (T_min_grid >= T_freeze) & (T_max_grid <= T_boil)

zones = [
    (mask_PHZ, "dashed", "PHZ"),
]

# ============================================================
# Figure 1 : temperature map
fig1, axes1 = plt.subplots(1, 2, figsize=(20, 5), sharey=True)

maps = [
    (T_mean_grid - T_freeze, "RdYlBu_r", "Mean Temperature"),
    (T_std_grid, "inferno", "Std Temperature"),
]

handles = [
    Line2D([], [], color="deepskyblue", lw=1, linestyle=style, label=label)
    for _, style, label in zones
]

for ax, (data, cmap, title) in zip(axes1, maps):
    mesh = ax.pcolormesh(axis_a.values, albedo_values, data, shading="auto", cmap=cmap)
    fig1.colorbar(mesh, ax=ax, label=f"{title} (°C)")

    for mask, style, _ in zones:
        ax.contour(axis_a.values, albedo_values, mask.astype(float), levels=[0.5],
                   colors="deepskyblue", linewidths=1, linestyles=style)

    ax.set_title(title)
    ax.set_xlabel(r"Planet semi-major axis $a_p$ (au)")
    ax.set_ylabel("Bond albedo $A$")
    ax.set_box_aspect(1)
    ax.legend(handles=handles, loc="upper right")

# ============================================================
info = "\n".join([
    f"system : {system.name}",
    "no greenhouse effect",
    rf"$N_{{\mathrm{{orbits}}}}$ = {N_orbits}",
    rf"$N_t$ = {resolution_t}",
    rf"$N_{{\mathrm{{realizations}}}}$ = {N_real}",
    rf"random phase seed = {seed}",
    f"integrator = {integrator}",
    rf"$m_p$ = {system.planet.m_p:.6e} M_sun",
])

for fig in (fig1,): #fig2
    fig.subplots_adjust(right=0.7)
    fig.text(0.80, 0.5, info, va="center", ha="left", fontsize=10,
             bbox=dict(facecolor="white", edgecolor="black"))

# ============================================================
stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
outdir = Path(f"/Users/loic/repository/circumbinary_triples/data/{system.name}") / f"2D_Tmap_{stamp}"

if save:
    outdir.mkdir(parents=True, exist_ok=True)
    for fig, label in ((fig1, "T_maps"),): # (fig2, "T_phase_std")
        fig.savefig(outdir / f"{label}.png", dpi=300, bbox_inches="tight")
else:
    plt.show()
