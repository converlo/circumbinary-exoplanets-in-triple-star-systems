import rebound
import numpy as np
from circumbinary_triples.config import Trajectory, Case

CASES = {
    "full":         Case(),
    "no_companion": Case(companion=False),
    "no_planet":    Case(planet=False),
    "single_star+C": Case(binary=False),                  # étoile unique + compagnon
}

def build_system(system, case: Case = Case()) -> rebound.Simulation:
    sim = rebound.Simulation()
    sim.units = ("AU", "msun", "year")
    b, p, c = system.binary, system.planet, system.companion

    if case.binary:
        sim.add(name="A", m=b.m_A)
        sim.add(name="B", m=b.m_B, a=b.orbit.a, e=b.orbit.e, inc=b.orbit.i, omega=b.phases.omega, Omega=b.phases.Omega, M=b.phases.M)
    else:
        sim.add(name="A",m=b.m_A + b.m_B)

    if case.planet:
        sim.add(name="p", m=p.m_p, a=p.orbit.a, e=p.orbit.e, inc=p.orbit.i, omega=p.phases.omega, Omega=p.phases.Omega, M=p.phases.M)

    if case.companion:
        sim.add(name="C", m=c.m_C, a=c.orbit.a, e=c.orbit.e, inc=c.orbit.i, omega=c.phases.omega, Omega=c.phases.Omega, M=c.phases.M,)

    sim.move_to_com()

    if case.megno:
        sim.init_megno()
        
    return sim

def sim_parameters(sim, n_dt=None, integrator="whfast"):
    sim.integrator = integrator
    if n_dt==None :
        sim.dt = min(sim.particles[i].P for i in range(1, sim.N)) / 20
    else:
        sim.dt = min(sim.particles[i].P for i in range(1, sim.N)) / n_dt
    return sim

def trajectory(sim, system, n_orbits=10, resolution_t=100, case: Case = Case()) -> Trajectory:
    P = 2 * np.pi * np.sqrt(system.planet.orbit.a**3 / (sim.G * (system.binary.m_A + system.binary.m_B + system.planet.m_p)))
    times = np.linspace(sim.t, sim.t + n_orbits*P, resolution_t)
    
    pos = np.zeros((len(times), sim.N, 3))
    v = np.zeros((len(times), sim.N, 3))
    e = np.zeros((len(times), sim.N, 1))
    a = np.zeros((len(times), sim.N, 1))
    megno = np.zeros((len(times)))

    t_real = np.zeros(len(times))

    n_central = 2 if case.binary else 1

    for k, t in enumerate(times):
        if str(sim.integrator) == "ias15":
            sim.integrate(t, exact_finish_time=1)
        else:
            sim.integrate(t, exact_finish_time=0)
            
        t_real[k] = sim.t

        com = sim.com(0, n_central)

        pos[k] = np.array([[i.x, i.y, i.z] for i in sim.particles]) - np.array([com.x, com.y, com.z])
        v[k] = np.array([[i.vx, i.vy, i.vz] for i in sim.particles]) - np.array([com.vx, com.vy, com.vz])
        for j in range(1, sim.N):
            e[k, j, 0] = sim.particles[j].e
            a[k, j, 0] = sim.particles[j].a

        if case.megno:
            megno[k] = sim.megno()

    if case.megno:
        return Trajectory(t=t_real, pos=pos, v=v, e=e, a=a, megno=megno)
    else:
        return Trajectory(t=t_real, pos=pos, v=v, e=e, a=a)



