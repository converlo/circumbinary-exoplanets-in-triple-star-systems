from circumbinary_triples.constants import (L_SUN, SIGMA, AU)
from circumbinary_triples.config import Case
from circumbinary_triples.radiation.luminosity import luminosity 

import numpy as np

def temperature(system, position, case: Case = Case()):
    if not case.planet:
        raise ValueError("Ce cas ne contient pas de planète.")
    
    L_A, L_B, L_C = system.luminosities()  # (L_A, L_B, L_C) in solar units

    names = ["A"]
    L = [L_A]
    if case.binary:
        names.append("B")
        L.append(L_B)
    elif case.physical_luminosity:
        L = [luminosity(system.binary.m_A + system.binary.m_B)]
    else:
        L = [L_A + L_B]
    names.append("p")
    if case.companion:
        names.append("C")
        L.append(L_C)

    i_planet = names.index("p")
    i_stars = [i for i, name in enumerate(names) if name != "p"]

    stars = position.pos[:, i_stars, :]
    planet = position.pos[:, [i_planet], :]
    distances = np.linalg.norm(stars - planet, axis=-1)

    flux = np.sum(np.array(L) / distances**2, axis=1) * L_SUN / AU**2

    T_eq = system.planet.greenhouse_factor * (
        (1 - system.planet.albedo) * flux / (16 * np.pi * SIGMA)
    )**(1/4)

    return T_eq
    
def mean_temperature(system, position, case: Case = Case()):
    return np.nanmean(temperature(system, position, case))

def std_temperature(system, position, case: Case = Case()):
    return np.nanstd(temperature(system, position, case))

def ahz(system, position, case: Case = Case()):
    T_mean = mean_temperature(system, position, case)
    return (T_mean >= 273.15) & (T_mean <= 373.15)

def phz(system, position, case: Case = Case()):
    T_eq = temperature(system, position, case)
    return np.all((T_eq >= 273.15) & (T_eq <= 373.15), axis=0)

def min_temperature(system, position, case: Case = Case()):
    return np.nanmin(temperature(system, position, case))

def max_temperature(system, position, case: Case = Case()):
    return np.nanmax(temperature(system, position, case))

