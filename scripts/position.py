import warnings
import numpy as np
import circumbinary_triples as ct
import matplotlib.pyplot as plt
from datetime import datetime
from pathlib import Path


name = "WDS17137-3304"
system = ct.SystemConfig(
    binary=ct.BinaryConfig(
        m_A=2.03, m_B=1.78, R_A=2.0, R_B=1.0,
        orbit=ct.OrbitConfig(a=0.0345, e=0.002, i=0.0),
    ),
    planet=ct.PlanetConfig(
        m_p=1e-6, R_p=0.1,
        albedo=0.30, greenhouse_factor=1,
        orbit=ct.OrbitConfig(a=1.5, e=0.0, i=0.0),
    ),
    companion=ct.CompanionConfig(
        m_C=2.11, R_C=1.0,
        orbit=ct.OrbitConfig(a=1.53, e=0.48, i=0.0),
    ),
)

# --- Réglages du balayage ---------------------------------------------------
N_orbits = 300                           # périodes planétaires intégrées
Resolution_t = 10000                           # instantanés par intégration
# -----------------------------------------------------------------------------

def simulate(system, rng):
    system = ct.random_phases(system, rng)
    sim = ct.sim_parameters(ct.build_system(system), integrator = "whfast")
    return ct.trajectory(sim, n_orbits=N_orbits, resolution_t=Resolution_t)

trajectory = simulate(system, rng=2)


