import circumbinary_triples as ct

import matplotlib.pyplot as plt
import numpy as np

from datetime import datetime
from pathlib import Path

from matplotlib.lines import Line2D
import matplotlib.patheffects as pe

# ============================================================
m_p = 1e-6

t_max = 5000
resolution_t = 20000     # instantanés par intégration, facteur 5 suffisant pour échantillonner la température et les variations moyennes sur l'orbite planétaire
N_real = 5            # réalisations de phases par a_p
seed = 2
integrator = "whfast"

N = 50
a_min, a_max = 1.40, 6.52                     # from stability simulation
albedo_min, albedo_max = 0.1, 0.7    # Bond albedo from highly absorbing ocean planet (0.1) to highly reflective icy/cloudy planet (0.7)

T_freeze, T_boil = 273.15, 373.15

save = 0

system = ct.get("WDS08403+1921", m_p=m_p)
case = ct.Case()

a_MER_Gianuzzi = system.Gianuzzi()
a_MER = 2.4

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

# ============================================================
# Figure 1 : temperature map
fig1, axes1 = plt.subplots(1, 2, figsize=(20, 5), sharey=True)

maps = [
    (T_mean_grid - T_freeze, "RdYlBu_r", "Mean Equilibrium Temperature", r"<T> (°C)"),
    (T_std_grid, "inferno", "Temperature Variation", r"$\sigma_T$ (°C)"),
]

handles = [
    #Line2D([], [], color="deepskyblue", lw=1, linestyle="dashed", label="PHZ"),
    Line2D([], [], color="red", lw=1, linestyle="dashed", label="Predicted MER (Gianuzzi et al. 2026)\n" rf"$a_{{\mathrm{{ME, Gianuzzi}}}} = {a_MER_Gianuzzi:.2f}\,\mathrm{{AU}}$"),
    Line2D([], [], color="deepskyblue", lw=1, linestyle="dashed", label="MER" "\n" rf"$a_{{\mathrm{{ME}}}} = 2.40\,\mathrm{{AU}}$"),
    Line2D([], [], color="black", lw=1, label=""),
    Line2D([], [], color="white", lw=1, label="PHZ", path_effects=[pe.withStroke(linewidth=2, foreground="black")]),
]

phz_colors = ["black", "white"]

for ax, (data, cmap, title, label), phz_color in zip(axes1, maps, phz_colors):
    mesh = ax.pcolormesh(axis_a.values, albedo_values, data, shading="auto", cmap=cmap)
    fig1.colorbar(mesh, ax=ax, label=label)

    for grid, level, text in [(T_min_grid, T_freeze, r"$T_{min}$ = 0 °C"),
                              (T_max_grid, T_boil, r"$T_{max}$ = 100 °C")]:
        cs = ax.contour(axis_a.values, albedo_values, grid, levels=[level],
                        colors=[phz_color], linewidths=1)
        ax.clabel(cs, fmt={level: text}, fontsize=8, inline_spacing=50)
    
    #ax.contour(axis_a.values, albedo_values, mask_PHZ, levels=[0.5], colors="deepskyblue", linewidths=1, linestyles="dashed")
    ax.vlines(a_MER_Gianuzzi, ymin=0.1, ymax=0.7, color="red", linewidths=1, linestyles="--", label="MER_Gianuzzi")
    ax.vlines(a_MER, ymin=0.1, ymax=0.7, color="deepskyblue", linewidths=1, linestyles="--", label="MER")

    ax.set_title(title)
    ax.set_xlabel(r"$a_p$ (au)")
    ax.set_ylabel("Bond albedo $A$")
    ax.set_box_aspect(1)

fig1.subplots_adjust(bottom=0.30)
fig1.legend(handles=handles, loc="lower center",
            bbox_to_anchor=(0.41, 0.02), ncol=2, frameon=False)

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

fig1.subplots_adjust(right=0.7)
fig1.text(0.80, 0.5, info, va="center", ha="left", fontsize=10)

fig1.subplots_adjust(top=0.82)

fig1.text(
    0.125, 0.98,
    f"{system.name} system\n"
    rf"$m_p={ct.sci(system.planet.m_p)}\,\mathrm{{M}}_\odot$  ;  "
    rf"$a_p = {a_min}$–${a_max}\,\mathrm{{AU}}$  ;  "
    rf"$A = {albedo_min}$–${albedo_max}$",
    ha="left", va="top", fontsize=10,
)

# ============================================================
stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
outdir = Path(f"/Users/loic/repository/circumbinary_triples/data/{system.name}") / f"2D_Tmap_{stamp}"

if save:
    outdir.mkdir(parents=True, exist_ok=True)
    fig1.savefig(outdir / f"T_maps.png", dpi=300, bbox_inches="tight")
else:
    plt.show()