import warnings
import numpy as np
import circumbinary_triples as ct
import matplotlib.pyplot as plt
from datetime import datetime
from pathlib import Path
from matplotlib.lines import Line2D

system = ct.get("WDS08403+1921", m_p=1e-6)

N_orbits = 100                             # périodes planétaires intégrées, converge après 1000 périodes pour la température moyenne et les variations moyennes sur l'orbite planétaire
Resolution_t = 5000                          # instantanés par intégration, facteur 5 suffisant pour échantillonner la température et les variations moyennes sur l'orbite planétaire
N_real = 30                   # réalisations de phases par a_p   

def simulate(system, rng):
    system = ct.random_phases(system, rng)
    sim = ct.sim_parameters(ct.build_system(system), integrator = "whfast")
    return ct.trajectory(sim, system, n_orbits=N_orbits, resolution_t=Resolution_t, case=ct.Case)

observables = {
    "T_mean": ct.mean_temperature,
    "T_std": ct.std_temperature,
    "T_min": ct.min_temperature,
    "T_max": ct.max_temperature,
}

a_min, a_max, N_a = 1.5, 6, 30    # from stability simulation
albedo_min, albedo_max, N_albedo = 0.1, 0.7, 30   # Bond albedo from highly absorbing ocean planet (0.1) to highly reflective icy/cloudy planet (0.7)

axis_a = ct.SweepAxis.lin("planet.orbit.a", a_min, a_max, N_a)

seed = 1
results = ct.sweep(system, axis_a, simulate=simulate, observables=observables,
                   n_realizations=N_real, seed=seed)

T_mean = results.array("T_mean")
T_std = results.array("T_std")
T_min = results.array("T_min")
T_max = results.array("T_max")

# moyenne sur les phases aléatoires pour chaque a_p
T_mean_a = np.nanmean(T_mean, axis=1)
T_std_a = np.nanmean(T_std, axis=1)

# Phase variation
T_mean_phase = np.nanstd(results.array("T_mean"), axis=1)
T_std_phase = np.nanstd(results.array("T_std"), axis=1)

albedo_values = np.linspace(albedo_min, albedo_max, N_albedo)
albedo_correction = np.power((1 - albedo_values) / (1 - system.planet.albedo), 1/4)

T_mean = np.outer(T_mean_a, albedo_correction)
T_std = np.outer(T_std_a, albedo_correction)
T_min_map = (T_min[None, :, :] * albedo_correction[:, None, None])
T_max_map = (T_max[None, :, :] * albedo_correction[:, None, None])

mask_AHZ = (
    (T_mean.T >= 273.15) &
    (T_mean.T <= 373.15)
)
mask_PHZ = (
    (np.nanmin(T_min_map, axis=2) >= 273.15)
    & (np.nanmax(T_max_map, axis=2) <= 373.15)
)

fig1, (ax1_1, ax1_2) = plt.subplots(1, 2, figsize=(20, 5), sharey=True)
T_mean_map = ax1_1.pcolormesh(axis_a.values, albedo_values, (T_mean - 273.15).T, shading='auto', cmap='RdYlBu_r')
fig1.colorbar(T_mean_map, ax=ax1_1, label='Mean Temperature (°C)')
T_std_map = ax1_2.pcolormesh(axis_a.values, albedo_values, T_std.T, shading='auto', cmap='inferno')
fig1.colorbar(T_std_map, ax=ax1_2, label='Std Temperature (°C)')
ax1_1.set_title(f'Mean Temperature')
ax1_2.set_title(f'Std Temperature')


handles = [
    Line2D([0], [0], color='black', lw=1.8,
           linestyle='solid', label='AHZ'),

    Line2D([0], [0], color='black', lw=1.8,
           linestyle='dashed', label='PHZ')
]

for ax in (ax1_1, ax1_2):
    ax.set_xlabel(r'Planet semi-major axis $a_p$ (au)')
    ax.set_ylabel('Bond albedo $A$')
    ax.set_box_aspect(N_albedo / N_a)

    # AHZ : contour blanc continu
    ax.contour(
        axis_a.values, albedo_values,
        mask_AHZ.astype(float),
        levels=[0.5],
        colors='green',
        linewidths=1.8,
        linestyles='solid'
    )

    # PHZ : contour noir pointillé
    ax.contour(
        axis_a.values, albedo_values,
        mask_PHZ.astype(float),
        levels=[0.5],
        colors='green',
        linewidths=1.8,
        linestyles='dashed'
    )

    ax.legend(handles=handles, loc="upper right")


fig2, (ax2_1, ax2_2) = plt.subplots(1, 2, figsize=(15, 5))
ax2_1.plot(axis_a.values, T_mean_phase, 'o-')
ax2_2.plot(axis_a.values, T_std_phase, 'o-')
ax2_1.set_ylabel(r'Phase dispersion of $\langle T \rangle$ (°C)')
ax2_2.set_ylabel(r'Phase dispersion of $\sigma_T$ (°C)')
ax2_1.set_title(r'Phase std of $\langle T \rangle$ ($A = 0.30$)')
ax2_2.set_title(r'Phase std of $\sigma_T$ ($A = 0.30$)')

for ax in (ax2_1, ax2_2):
    ax.set_xlabel(r'Planet semi-major axis $a_p$ (au)')

info = "\n".join([
    f"system : {system.name}",
    "no greenhouse effect",
    rf"$N_{{\mathrm{{orbits}}}}$ = {N_orbits}",
    rf"$N_t$ = {Resolution_t}",
    rf"$N_{{\mathrm{{realizations}}}}$ = {N_real}",
    rf"random phase seed = {seed}",
    rf"$m_p$ = {system.planet.m_p:.6e} M_sun"
])

for i in (fig1, fig2):
    i.subplots_adjust(right=0.7)
    i.text(0.80, 0.5, info, va="center", ha="left", fontsize=10,
           bbox=dict(facecolor="white", edgecolor="black"))

stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
outdir = Path(f"/Users/loic/repository/circumbinary_triples/data/{system.name}") / f"2D_Tmap_{stamp}"
outdir.mkdir(parents=True, exist_ok=True)

for fig, label in ((fig1, "T_maps"), (fig2, "T_phase_std")):
    fig.savefig(outdir / f"{label}.png", dpi=300, bbox_inches="tight")

