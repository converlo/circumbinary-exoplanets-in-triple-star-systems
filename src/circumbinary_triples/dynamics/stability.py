import numpy as np
from circumbinary_triples.config import Case

def is_stable(system, trajectory, case: Case = Case()):
    if not case.planet:
        raise ValueError("Cannot evaluate stability without a planet.")
        
    G = 4 * np.pi**2
    if case.binary:
        m_central = system.binary.m_A + system.binary.m_B
        i_p = 2
    else:
        m_central = system.binary.m_A
        i_p = 1

    r_p = trajectory.pos[:, i_p, :]
    v_p = trajectory.v[:, i_p, :]        
    mu = G * (m_central + system.planet.m_p)

    energy = 0.5 * np.sum(v_p**2, axis=1) - mu / np.linalg.norm(r_p, axis=1)

    if not np.all(np.isfinite(energy)) or np.any(energy >= 0):
        return 0
     
    a_C = system.companion.orbit.a
    if case.companion:
        if np.any(- mu / (2 * energy) > a_C):
            return 0 

    return 1

def e_p(system, trajectory, case: Case = Case()):
    if case.binary:
        e_p = trajectory.e[:, 2, 0]
    else:
        e_p = trajectory.e[:, 1, 0]
    return e_p

def a_p(system, trajectory, case: Case = Case()):
    if case.binary:
        a_p = trajectory.a[:, 2, 0]
    else:
        a_p = trajectory.a[:, 1, 0]
    return a_p

def Delta_a_p(system, trajectory, case: Case = Case()):
    if case.binary:
        a_p = trajectory.a[:, 2, 0]
    else:
        a_p = trajectory.a[:, 1, 0]
    Delta_a_p = np.max(a_p) - np.min(a_p)
    return Delta_a_p

def Delta_e_p(system, trajectory, case: Case = Case()):
    if case.binary:
        e_p = trajectory.e[:, 2, 0]
    else:
        e_p = trajectory.e[:, 1, 0]
    Delta_e_p = np.max(e_p) - np.min(e_p)
    return Delta_e_p

def t(system, trajectory, case: Case = Case()):
    return trajectory.t

def pos(system, trajectory, case: Case = Case()):
    return trajectory.pos

def megno(system, trajectory, case: Case = Case()):
    if not case.megno:
        raise ValueError("MEGNO requires Case(megno=True).")
    return trajectory.megno

def final_megno(system, trajectory, case: Case = Case()):
    if not case.megno:
        raise ValueError("MEGNO requires Case(megno=True).")
    return trajectory.megno[-1]