import warnings
import numpy as np
import circumbinary_triples as ct
import matplotlib.pyplot as plt

name = "WDS08403+1921"
system = ct.SystemConfig(
    binary=ct.BinaryConfig(
        m_A=1.65, m_B=1.51, R_A=2.0, R_B=1.0,
        orbit=ct.OrbitConfig(a=0.384, e=0.11, i=0.0),
    ),
    planet=ct.PlanetConfig(
        m_p=1e-6, R_p=0.1,
        albedo=0.30, greenhouse_factor=1.13,
        orbit=ct.OrbitConfig(a=1.5, e=0.0, i=0.0),
    ),
    companion=ct.CompanionConfig(
        m_C=2.26, R_C=1.0,
        orbit=ct.OrbitConfig(a=26.17, e=0.169, i=0.0),
    ),
)

N_orbits = 1000                              # périodes planétaires intégrées
Resolution_t = 20000                           # instantanés par intégration
N_real = 1                   # réalisations de phases par a_p   

def simulate(system, rng):
    system = ct.random_phases(system, rng)
    sim = ct.sim_parameters(ct.build_system(system), integrator = "whfast")
    return ct.trajectory(sim, n_orbits=N_orbits, resolution_t=Resolution_t)

observables = {
    "T_mean": ct.mean_temperature,
    "T_std": ct.std_temperature,
}

a_min, a_max, N_a = 1.5, 6, 20    # from stability simulation
albedo_min, albedo_max, N_albedo = 0.1, 0.7, 20   # Bond albedo from highly absorbing ocean planet (0.1) to highly reflective icy/cloudy planet (0.7)

axis_a = ct.SweepAxis.lin("planet.orbit.a", a_min, a_max, N_a)

results = ct.sweep(system, axis_a, simulate=simulate, observables=observables,
                   n_realizations=N_real, seed=12345)

T_mean = results.array("T_mean")
T_std = results.array("T_std")

# moyenne sur les phases aléatoires pour chaque a_p
T_mean_a = np.nanmean(T_mean, axis=1)
T_std_a = np.nanmean(T_std, axis=1) 

albedo_values = np.linspace(albedo_min, albedo_max, N_albedo)
albedo_correction = np.power((1 - albedo_values) / (1 - system.planet.albedo), 1/4)

T_mean = np.outer(T_mean_a, albedo_correction)
T_std = np.outer(T_std_a, albedo_correction)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
T_mean_map = ax1.pcolormesh(albedo_values, axis_a.values, T_mean - 273.15, shading='auto', cmap='RdYlBu_r')
fig.colorbar(T_mean_map, ax=ax1, label='Mean Temperature (°C)')

T_std_map = ax2.pcolormesh(albedo_values, axis_a.values, T_std, shading='auto', cmap='RdYlBu_r')
fig.colorbar(T_std_map, ax=ax2, label='Std Temperature (°C)')

ax1.set_title(f'Mean Temperature, {name}')
ax2.set_title(f'Std Temperature, {name}')

for ax in (ax1, ax2):
    ax.set_xlabel('Bond Albedo')
    ax.set_ylabel('Planet Semi-Major Axis (AU)')

plt.show()