import warnings
import numpy as np
import circumbinary_triples as ct
import matplotlib.pyplot as plt
from datetime import datetime
from pathlib import Path

a_p = 2.2
m_p = 1e-3
system = ct.get("WDS08403+1921", m_p=m_p, a_p=a_p)

P_p = np.sqrt(a_p**3 / (system.binary.m_A)) # + system.binary.m_B
print(P_p) 
t = 10

# --- Réglages du balayage ---------------------------------------------------
N_orbits =  t / P_p                         # périodes planétaires intégrées
Resolution_t = 100000                          # instantanés par intégration

def simulate(system, rng):
    system = ct.random_phases(system, rng)
    case = ct.Case(companion=False, planet=True, binary=False)
    sim = ct.sim_parameters(ct.build_system(system, case), integrator = "whfast")
    return ct.trajectory(sim, n_orbits=N_orbits, resolution_t=Resolution_t, case=case, system=system)

seed = 2

# --- Position dans le référentiel barycentrique AB ----------------------------
position = simulate(system, rng=seed).pos

# Positions absolues
x_A, y_A = position[:, 0, 0], position[:, 0, 1]
#x_B, y_B = position[:, 1, 0], position[:, 1, 1]
x_p, y_p = position[:, 1, 0], position[:, 1, 1]
#x_C, y_C = position[:, 2, 0], position[:, 2, 1]

# Barycentre instantané de la binaire AB
m_A = system.binary.m_A
#m_B = system.binary.m_B

#x_AB = (m_A * x_A + m_B * x_B) / (m_A + m_B)
#y_AB = (m_A * y_A + m_B * y_B) / (m_A + m_B)



# Positions relatives au barycentre AB
x_A_rel, y_A_rel = x_A - x_A, y_A - y_A
#x_B_rel, y_B_rel = x_B - x_A, y_B - y_A
x_p_rel, y_p_rel = x_p - x_A, y_p - y_A
#x_C_rel, y_C_rel = x_C - x_A, y_C - y_A

# Figure
fig_orbit, ax_orbit = plt.subplots(figsize=(12, 7))

ax_orbit.plot(x_A_rel, y_A_rel, lw=0.8, label="Star A")
#ax_orbit.plot(x_B_rel, y_B_rel, lw=0.8, label="Star B")
ax_orbit.plot(x_p_rel, y_p_rel, lw=0.8, label="Planet")
#ax_orbit.plot(x_C_rel, y_C_rel, lw=0.8, label="Star C")

ax_orbit.scatter(x_A, y_A, color="red", s=5)

ax_orbit.set_xlabel("x (AU)")
ax_orbit.set_xlim(-30, 30)
ax_orbit.set_ylabel("y (AU)")
ax_orbit.set_ylim(-30, 30)
ax_orbit.set_title(f"Trajectory")

ax_orbit.set_aspect("equal", adjustable="box")
ax_orbit.grid(True, alpha=0.3)
ax_orbit.legend(frameon=False)

info = "\n".join([
    f"system : {system.name}",
    rf"$N_{{\mathrm{{orbits}}}}$ = {N_orbits:.1f}",
    rf"$N_t$ = {Resolution_t}",
    rf"random phase seed = {seed}",
    rf"$a_p$ = {a_p:.3f} AU",
    rf"$m_p$ = {m_p:.0e} M_sun",
    rf"$t$ = {t:.0f} years"
])

fig_orbit.subplots_adjust(right=0.7)
fig_orbit.text(0.80, 0.5, info, va="center", ha="left", fontsize=10,
         bbox=dict(facecolor="white", edgecolor="black"))

stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
outdir = Path(f"/Users/loic/repository/circumbinary_triples/data/{system.name}") / f"trajectory_{stamp}"
outdir.mkdir(parents=True, exist_ok=True)

fig_orbit.savefig(outdir / f"full.png", dpi=300, bbox_inches="tight")

plt.show()