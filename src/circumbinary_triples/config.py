"""
Configuration objects for circumbinary planets in hierarchical triple-star systems.

All objects are frozen dataclasses: they cannot be modified in place, so a
parameter sweep is done by building copies with ``dataclasses.replace``.

Units: masses in solar masses, distances in AU, angles in radians.

Example
-------
>>> from dataclasses import replace
>>> base = SystemConfig(
...     binary=BinaryConfig(
...         m_A=2.0, m_B=1.0, R_A=2.0, R_B=1.0,
...         orbit=OrbitConfig(a=0.1),
...     ),
...     companion=CompanionConfig(
...         m_C=1.0, R_C=1.0,
...         orbit=OrbitConfig(a=15.0),
...     ),
...     planet=PlanetConfig(
...         m_p=0.001, R_p=0.1,
...         albedo=0.30, greenhouse_factor=1.13,
...         orbit=OrbitConfig(a=2.0),
...     ),
... )
>>> variant = replace(
...     base,
...     companion=replace(
...         base.companion,
...         orbit=replace(base.companion.orbit, e=0.4),
...     ),
... )
"""

from __future__ import annotations
from dataclasses import dataclass, field, replace
import numpy as np
from typing import Any, Callable, Mapping, Sequence


@dataclass(frozen=True)
class OrbitConfig:
    a: float
    e: float = 0.0
    i: float = 0.0

def __post_init__(self):
    if self.a <= 0:
        raise ValueError("Semi-major axis must be strictly positive.")
    if not 0 <= self.e < 1:
        raise ValueError("Eccentricity must satisfy 0 <= e < 1.")
    if not 0 <= self.i <= np.pi:
        raise ValueError("Inclination must satisfy 0 <= i <= pi.")

@dataclass(frozen=True)
class PhaseConfig:
    omega: float = 0.0
    Omega: float = 0.0
    M: float = 0.0


@dataclass(frozen=True)
class SpinConfig:
    period: float
    obliquity: float = 0.0
    azimuth: float = 0.0

def __post_init__(self):
    if self.period <= 0:
        raise ValueError("Spin period must be strictly positive.")
    if not 0 <= self.obliquity <= np.pi:
        raise ValueError("Obliquity must satisfy 0 <= obliquity <= pi.")
    if not 0 <= self.azimuth < 2 * np.pi:
        raise ValueError("Azimuth must satisfy 0 <= azimuth < 2*pi.")



@dataclass(frozen=True)
class BinaryConfig:
    m_A: float
    m_B: float
    R_A: float
    R_B: float
    orbit: OrbitConfig
    phases: PhaseConfig = PhaseConfig()

def __post_init__(self):
    if self.m_A <= 0 or self.m_B <= 0:
        raise ValueError("Stellar masses must be positive.")
    if self.R_A <= 0 or self.R_B <= 0:
        raise ValueError("Stellar radii must be positive.")


@dataclass(frozen=True)
class CompanionConfig:
    m_C: float
    R_C: float
    orbit: OrbitConfig
    phases: PhaseConfig = PhaseConfig()

def __post_init__(self):
    if self.m_C <= 0:
        raise ValueError("Companion mass must be positive.")
    if self.R_C <= 0:
        raise ValueError("Companion radius must be positive.")


@dataclass(frozen=True)
class PlanetConfig:
    m_p: float
    R_p: float
    albedo: float
    greenhouse_factor: float
    orbit: OrbitConfig
    phases: PhaseConfig = PhaseConfig()
    spin: SpinConfig | None = None

def __post_init__(self):
    if self.m_p <= 0:
        raise ValueError("Planetary mass must be positive.")
    if self.R_p <= 0:
        raise ValueError("Planetary radius must be positive.")
    if not 0 <= self.albedo < 1:
        raise ValueError("albedo must satisfy 0 <= A < 1.")
    if self.greenhouse_factor <= 0:
        raise ValueError("greenhouse_factor must be positive.")


@dataclass(frozen=True)
class SystemConfig:
    name: str
    binary: BinaryConfig
    planet: PlanetConfig
    companion: CompanionConfig

    @property
    def mAB(self) -> float:
        return self.binary.m_A + self.binary.m_B

    @property
    def muA(self) -> float:
        return self.binary.m_A / self.mAB

    @property
    def muB(self) -> float:
        return self.binary.m_B / self.mAB

    @property
    def muC(self) -> float:
        return self.companion.m_C / (self.mAB + self.companion.m_C)

    def luminosities(self) -> tuple[float, float, float]:
        """Return luminosities of the three stars in solar units."""
        from circumbinary_triples.radiation.luminosity import luminosity

        return np.array([
            luminosity(self.binary.m_A),
            luminosity(self.binary.m_B),
            luminosity(self.companion.m_C),
        ])

    def Holman_Wiegert(self) -> tuple[float, float]:
        """Return approximate inner and outer stability limits (AU).

        Returns
        -------
        a_min : float
            Inner P-type stability limit around binary AB.
        a_max : float
            Outer S-type stability limit around AB.
        """

        # Inner P-type stability limit: AB + planet
        aAB = self.binary.orbit.a
        eAB = self.binary.orbit.e

        # Holman & Wiegert convention: mass of the lighter star / total mass
        mu = min(self.muA, self.muB)

        a_min = aAB * (
            1.60
            + 5.10 * eAB
            - 2.22 * eAB**2
            + 4.12 * mu
            - 4.27 * eAB * mu
            - 5.09 * mu**2
            + 4.61 * eAB**2 * mu**2
        )

        # Outer S-type stability limit: AB + C
        aC = self.companion.orbit.a
        eC = self.companion.orbit.e
        muC = self.muC

        a_max = aC * (
            0.464
            - 0.380 * muC
            - 0.631 * eC
            + 0.586 * muC * eC
            + 0.150 * eC**2
            - 0.198 * muC * eC**2
        )

        return a_min, a_max

    def Gianuzzi(self) -> float:
        """Return Minimum Eccentricity variation Region (MER) predicted by Giazunni et al.(2026)

        Returns
        -------
            a_MER_Gianuzzi : float
        """
        binary, companion = self.binary, self.companion
        e_AB, e_C = binary.orbit.e, companion.orbit.e

        if e_AB == 0 or e_C == 0:
            raise ValueError("Eq. (2) requires non-zero e_AB and e_C.")

        mass_term = binary.m_A * binary.m_B / (self.mAB * companion.m_C)

        return float(np.sqrt(binary.orbit.a * companion.orbit.a)
                     * (mass_term * e_AB / e_C) ** (1 / 6))

    def period(self, body: str = "planet") -> float:
        """Return the Keplerian orbital period (years) of one orbit.

        Parameters
        ----------
        body : {"planet", "binary", "companion"}
            Orbit to consider. Masses follow the Jacobi hierarchy
            ((A, B), planet), companion.
        """
        if body == "binary":
            a, mass = self.binary.orbit.a, self.mAB
        elif body == "planet":
            a, mass = self.planet.orbit.a, self.mAB + self.planet.m_p
        elif body == "companion":
            a = self.companion.orbit.a
            mass = self.mAB + self.planet.m_p + self.companion.m_C
        else:
            raise ValueError(f"Unknown body: {body!r}")

        return float(np.sqrt(a**3 / mass))

@dataclass(frozen=True)
class Trajectory:
    t: np.ndarray      # (n_times,) temps réels atteints, en années
    pos: np.ndarray
    v: np.ndarray
    e: np.ndarray
    a: np.ndarray
    megno: np.ndarray | None = None


@dataclass(frozen=True)
class SweepAxis:
    """Valeurs d'un paramètre balayé. `name` peut être un chemin pointé ("companion.m_C")."""

    name: str
    values: Sequence[Any]

    @classmethod
    def lin(cls, name: str, start: float, stop: float, count: int) -> "SweepAxis":
        if count < 1:
            raise ValueError("count doit être >= 1")
        return cls(name=name, values=np.linspace(start, stop, count))

    @classmethod
    def log(cls, name: str, start: float, stop: float, count: int) -> "SweepAxis":
        if count < 1:
            raise ValueError("count doit être >= 1")
        if start <= 0 or stop <= 0:
            raise ValueError("start et stop doivent être > 0 pour une grille log")
        return cls(name=name, values=np.geomspace(start, stop, count))

    @classmethod
    def explicit(cls, name: str, values: Sequence[Any]) -> "SweepAxis":
        if len(values) == 0:
            raise ValueError("values ne peut pas être vide")
        return cls(name=name, values=values)


@dataclass
class SweepResult:
    """Résultats : data[nom_observable][index_point][index_realisation]."""

    axis: SweepAxis
    observable_names: tuple[str, ...]
    data: dict[str, list[list[Any]]]
    entropy: int
    meta: dict = field(default_factory=dict)

    def array(self, name: str) -> np.ndarray:
        """Observable scalaire -> tableau (n_points, n_realisations). None -> NaN."""
        return np.array(self.data[name], dtype=float)

    def mean(self, name: str) -> np.ndarray:
        return np.nanmean(self.array(name), axis=1)

    def std(self, name: str) -> np.ndarray:
        return np.nanstd(self.array(name), axis=1)

@dataclass(frozen=True)
class Case:
    binary: bool = True      # False -> étoile unique de masse m_A + m_B
    planet: bool = True      # False -> pas de planète
    companion: bool = True      # False -> pas de compagnon
    physical_luminosity: bool = True     # False -> L(A)+L(B)
    megno: bool = False