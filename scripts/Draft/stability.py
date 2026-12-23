import warnings
import numpy as np
import circumbinary_triples as ct
import matplotlib.pyplot as plt
from datetime import datetime
from pathlib import Path



system = ct.get("WDS08403+1921", m_p=1e-6, a_p=3)

# --- Réglages du balayage ---------------------------------------------------
a_p_MIN, a_p_MAX, N_a_p = 1, 10, 30     # a_p (AU)
N_orbits = 100                           # périodes planétaires intégrées
Resolution_t = 1000                         # instantanés par intégration
N_real = 30                                 # réalisations de phases par a_p
# -----------------------------------------------------------------------------


def simulate(system, rng):
    system = ct.random_phases(system, rng)
    sim = ct.sim_parameters(ct.build_system(system), integrator = "whfast")
    return ct.trajectory(sim=sim, system=system, n_orbits=N_orbits, resolution_t=Resolution_t)

observables = {
    "t": lambda system, traj: traj.t,
    "T": lambda system, traj: ct.temperature(system, traj),
    "T_mean": lambda system, traj: ct.mean_temperature(system, traj),
    "T_std": lambda system, traj: ct.std_temperature(system, traj),
    "Stability": lambda system, traj: ct.is_stable(system, traj),
    "e_p": lambda system, traj: ct.e_p(system, traj),
    "a_p": lambda system, traj: ct.a_p(system, traj),
    "Delta_a": lambda system, traj: ct.Delta_a(system, traj),
    "Delta_e": lambda system, traj: ct.Delta_e(system, traj),
    "megno": lambda system, traj: traj.megno,
}

if N_a_p > 1:
    axis = ct.SweepAxis.lin("planet.orbit.a", a_p_MIN, a_p_MAX, N_a_p)
else:
    axis = ct.SweepAxis.explicit("planet.orbit.a", [system.planet.orbit.a]) 

seed = 2
results = ct.sweep(system, axis, simulate=simulate, observables=observables,
                   n_realizations=N_real, seed=seed)


grid = np.array(axis.values)                 # (n_points)
stability = results.array("Stability")           # (n_points, n_real), valeur 0 ou 1
f_stable = stability.mean(axis=1)                # (n_points)fraction stable par a_p
stable = f_stable > 0.95                # (n_points_stable)


# --- Données ------------------------------------------------------------

Delta_a = results.array("Delta_a")
Delta_e = results.array("Delta_e")
megno = results.array("megno")

# --- Initialisation -----------------------------------------------------

Delta_a_med = np.zeros(N_a_p)
Delta_e_med = np.zeros(N_a_p)

Delta_a_std = np.zeros(N_a_p)
Delta_e_std = np.zeros(N_a_p)

# Masques booléens
has_stable = np.zeros(N_a_p, dtype=bool)
has_multiple_stable = np.zeros(N_a_p, dtype=bool)

# --- Statistiques sur les réalisations stables -------------------------

for i in range(N_a_p):

    mask = stability[i] == 1

    da = Delta_a[i, mask]
    de = Delta_e[i, mask]

    n = len(da)

    if n >= 1:
        has_stable[i] = True

        Delta_a_med[i] = np.median(da)
        Delta_e_med[i] = np.median(de)

    if n >= 2:
        has_multiple_stable[i] = True

        Delta_a_std[i] = np.std(da, ddof=1)
        Delta_e_std[i] = np.std(de, ddof=1)



# MER : point stable avec Delta_e minimal
idx_min = np.nanargmin(Delta_e_med)
a_p_MER = grid[idx_min]

# a_p, e_p, T, t : (n_points, n_real, n_times)
a_p = results.array("a_p")[:, 0, :]
e_p = results.array("e_p")[:, 0, :]

T = results.array("T")[:, 0, :]
t = results.array("t")[:, 0, :]


colors = plt.cm.tab20(np.linspace(0, 1, len(grid)))




# --- 1. Fraction stable -------------------------------------------------------
a_min, a_max = system.holman_wiegert()

fig_s, ax_s = plt.subplots(figsize=(12, 8))
if len(grid) > 1:
    width = 0.8 * np.min(np.diff(grid))
else:
    width = 0.01 * max(grid[0], 1e-3)   # largeur arbitraire pour un point unique
ax_s.bar(grid, f_stable, width=width, color="steelblue", edgecolor="white", linewidth=0.7)
ax_s.axhline(0.95, color="black", linestyle="--", linewidth=1.5,
             label=r"$f_{\rm stable}=0.95$")

ax_s.axvline(a_min, color="red", linestyle="--", linewidth=1.5, label=f"$a_{{\mathrm{{HW,min}}}} = {a_min:.2f}$ AU")
ax_s.axvline(a_max, color="darkorange", linestyle="--", linewidth=1.5, label=f"$a_{{\mathrm{{HW,max}}}} = {a_max:.2f}$ AU")

ax_s.set_xlabel(r"$a_p$ initial (AU)")
ax_s.set_ylabel("Fraction stable")
ax_s.set_ylim(0, 1.05)
ax_s.set_xlim(grid.min() - width, grid.max() + width)
ax_s.grid(axis="y", alpha=0.25)
ax_s.set_axisbelow(True)
ax_s.legend(frameon=False)
fig_s.tight_layout()

#plt.show()


# --- 2. et 3. Eccentricity and semimajor axis variation -------------------------------------------------------
fig_Delta_a_p, ax_Delta_a_p = plt.subplots(figsize=(12, 8))
ax_Delta_a_p.errorbar(
    grid[has_multiple_stable], Delta_a_med[has_multiple_stable],
    yerr=Delta_a_std[has_multiple_stable],
    fmt="o-", capsize=3
)
ax_Delta_a_p.set_xlabel(r"$a_p$ initial (AU)")
ax_Delta_a_p.set_ylabel(r"Moyenne de $\Delta a_p$ (AU), réalisations stables")
ax_Delta_a_p.set_title(r"$\Delta a_p$ moyen pour les points avec $f_{\rm stable} > 0.95$")
ax_Delta_a_p.grid(True, alpha=0.3)

fig_Delta_e_p, ax_Delta_e_p = plt.subplots(figsize=(12, 8))
ax_Delta_e_p.errorbar(
    grid[has_multiple_stable], Delta_e_med[has_multiple_stable],
    yerr=Delta_e_std[has_multiple_stable],
    fmt="o-", capsize=3
)
ax_Delta_e_p.set_xlabel(r"$a_p$ initial (AU)")
ax_Delta_e_p.set_ylabel(r"Moyenne de $\Delta e_p$, réalisations stables")
ax_Delta_e_p.set_title(r"$\Delta e_p$ moyen pour les points avec $f_{\rm stable} > 0.95$")
ax_Delta_e_p.grid(True, alpha=0.3)

stable_idx = np.where(stable)[0]

fig_a, ax_a = plt.subplots(figsize=(14, 8))
for k in stable_idx[::-1]:
    ax_a.plot(t[k], a_p[k], color=colors[k], lw=0.8, label=f"a_p = {grid[k]:.3f} AU")
    ax_a.legend(bbox_to_anchor=(1.02, 1), loc="best", borderaxespad=0)
ax_a.set_xlabel("Time (yr)")
ax_a.set_ylabel("a_p (AU)")

fig_e, ax_e = plt.subplots(figsize=(14, 8))
for k in stable_idx[::-1]:
    ax_e.plot(t[k], e_p[k], color=colors[k], lw=0.8, label=f"a_p = {grid[k]:.3f} AU")
    ax_e.legend(bbox_to_anchor=(1.02, 1), loc="best", borderaxespad=0)
ax_e.set_xlabel("Time (yr)")
ax_e.set_ylabel("e_p")

#plt.show()

# --- 4. MEGNO pour les orbites stables --------------------------
megno_med = np.median(megno, axis=1)
bad = ~np.isfinite(megno_med)

fig_MEGNO, ax_MEGNO = plt.subplots(figsize=(12, 8))

ax_MEGNO.plot(grid, megno_med, "o-", color="steelblue", lw=1.2, label="median")
ax_MEGNO.plot(grid[bad], np.full(bad.sum(), 0.97), "rx",
              transform=ax_MEGNO.get_xaxis_transform(), label="inf / NaN")

if N_a_p > 1 :
    ax_MEGNO.set_xlim(a_p_MIN, a_p_MAX)
ax_MEGNO.axhline(2, color="black", linestyle="--", linewidth=1.5, label=r"$\langle Y \rangle = 2$")
ax_MEGNO.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)
ax_MEGNO.set_yscale("log")
ax_MEGNO.set_xlabel("a_p initial (AU)")
ax_MEGNO.set_ylabel("MEGNO <Y>")



# --- 4. T(t) pour les orbites stables (réalisation 0) --------------------------
T_mean = np.where(stability == 1, results.array("T_mean"), np.nan)
T_std = np.where(stability == 1, results.array("T_std"), np.nan)

with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)   # points sans aucune réalisation stable
    T_mean_a = np.nanmean(T_mean, axis=1) - 273.15
    T_std_a = np.nanmean(T_std, axis=1)

fig_T, ax_T = plt.subplots(figsize=(13, 8))

for k in stable_idx[::-1]:
    ax_T.plot(t[k], T[k] - 273.15, color=colors[k], lw=0.8, label=f"a_p = {grid[k]:.2f} AU")
    ax_T.axhspan(0, 100, color="deepskyblue", alpha=0.2, label="HZ (0-100 °C)")
    ax_T.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)

ax_T.axhline(y=T_mean_a[0], color="black", ls="--", label=f"<T> = {T_mean_a[0]:.1f} K")

#T_mean = results.array("T_mean")
#T_std = results.array("T_std")

ax_T.set_xlabel("Time (yr)")
ax_T.set_ylabel("Temperature (°C)")

P_p = np.sqrt(system.planet.orbit.a**3 / (system.binary.m_A + system.binary.m_B))   # yr

for ax in (ax_T, ax_Delta_a_p, ax_Delta_e_p):
    secax = ax.secondary_xaxis("top", functions=(lambda t: t / P_p, lambda n: n * P_p))
    secax.set_xlabel("Number of planetary orbits")



# --- 5. et 6. T_mean et T_std, uniquement sur les réalisations stables ---------

fig_meanT, ax_meanT = plt.subplots(figsize=(6, 4))
ax_meanT.plot(grid, T_mean_a, lw=1, color="blue", marker="+", markersize=5)
ax_meanT.axhspan(0, 100, color="deepskyblue", alpha=0.2)
ax_meanT.set_xlabel("a_p (AU)")
ax_meanT.set_ylabel("Mean Temperature (°C)")
 
fig_stdT, ax_stdT = plt.subplots(figsize=(6, 4))
ax_stdT.plot(grid, T_std_a, lw=1, color="red", marker="+", markersize=5)
ax_stdT.set_xlabel("a_p (AU)")
ax_stdT.set_ylabel("Temperature standard deviation (K)")


# ----- Legend and save -------
info = "\n".join([
    f"system : {system.name}",
    "no greenhouse effect",
    rf"$N_{{\mathrm{{orbits}}}}$ = {N_orbits}",
    rf"$N_t$ = {Resolution_t}",
    rf"$N_{{\mathrm{{realizations}}}}$ = {N_real}",
    rf"random phase seed = {seed}",
    rf"$m_p$ = {system.planet.m_p:.6e} M_sun",
    rf"$a_p$ = {system.planet.orbit.a} AU"
])

for i in (fig_Delta_a_p, 
          fig_Delta_e_p, 
          fig_a, 
          fig_e, 
          fig_T,
          fig_s, 
          fig_MEGNO, 
          fig_meanT, 
          fig_stdT):  
    i.subplots_adjust(right=0.7)
    i.text(0.80, 0.5, info, va="center", ha="left", fontsize=10,
         bbox=dict(facecolor="white", edgecolor="black"))

stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
outdir = Path(f"/Users/loic/repository/circumbinary_triples/data/{system.name}") / f"stability_{stamp}"
outdir.mkdir(parents=True, exist_ok=True)

save = True
if save :
    for fig, label in (
    (fig_s, "f_stable"),
    (fig_Delta_a_p, "Delta_a_p"),
    (fig_Delta_e_p, "Delta_e_p"),
    (fig_a, "a_p_t"),
    (fig_e, "e_p_t"),
    (fig_MEGNO, "MEGNO"),
    (fig_T, "T_t"),
    (fig_meanT, "T_mean"),
    (fig_stdT, "T_std")
    ):
        fig.savefig(outdir / f"{label}.png", dpi=300, bbox_inches="tight")

plt.show()
