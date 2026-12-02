"""Air properties and flow conditions, defined exactly as the AirfRANS benchmark defines them.

Every number the platform produces has to be comparable with AirfRANS, so the
property correlations below are copied from the benchmark's own generator
(Extrality/NACA_simulation, simulation_generator.py) and its reader
(airfrans.Simulation). Air at 1 atm, chord 1 m, incompressible.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MOLAR_MASS = 28.965338e-3      # kg/mol, dry air
P_REF = 1.01325e5              # Pa
R_GAS = 8.3144621              # J/(mol K)
T_DEFAULT = 298.15             # K, the benchmark's temperature
CHORD = 1.0                    # m, every AirfRANS section has unit chord


def kinematic_viscosity(temperature: float = T_DEFAULT) -> float:
    """Cubic fit for the kinematic viscosity of air used by AirfRANS (m^2/s)."""
    t = temperature
    return (-3.400747e-6 + 3.452139e-8 * t + 1.00881778e-10 * t ** 2
            - 1.363528e-14 * t ** 3)


def density(temperature: float = T_DEFAULT) -> float:
    """Ideal gas density of air at 1 atm (kg/m^3)."""
    return P_REF * MOLAR_MASS / (R_GAS * temperature)


def speed_of_sound(temperature: float = T_DEFAULT) -> float:
    return 20.05 * math.sqrt(temperature)


@dataclass(frozen=True)
class FlowCondition:
    """A free stream condition. AirfRANS stores the inlet speed rounded to 1 mm/s,
    and the simulation is run at that rounded speed, so the speed is the primary
    quantity and the Reynolds number is derived from it."""

    inlet_speed: float            # m/s, rounded to 3 decimals as in the benchmark
    aoa_deg: float                # degrees, rounded to 3 decimals as in the benchmark
    temperature: float = T_DEFAULT

    @classmethod
    def from_reynolds(cls, reynolds: float, aoa_deg: float,
                      temperature: float = T_DEFAULT) -> "FlowCondition":
        nu = kinematic_viscosity(temperature)
        return cls(round(reynolds * nu, 3), round(float(aoa_deg), 3), temperature)

    @property
    def nu(self) -> float:
        return kinematic_viscosity(self.temperature)

    @property
    def rho(self) -> float:
        return density(self.temperature)

    @property
    def reynolds(self) -> float:
        return self.inlet_speed * CHORD / self.nu

    @property
    def mach(self) -> float:
        return self.inlet_speed / speed_of_sound(self.temperature)

    @property
    def aoa_rad(self) -> float:
        return math.radians(self.aoa_deg)

    @property
    def velocity(self) -> tuple[float, float]:
        a = self.aoa_rad
        return (self.inlet_speed * math.cos(a), self.inlet_speed * math.sin(a))

    def validate(self) -> None:
        """The benchmark's envelope: Reynolds 2 to 6 million, incidence -5 to 15 degrees.
        Outside it the surrogate is extrapolating, which the platform must flag."""
        if not (1.9e6 <= self.reynolds <= 6.1e6):
            raise ValueError(f"Reynolds number {self.reynolds:.3e} is outside 2e6 to 6e6")
        if not (-5.0 <= self.aoa_deg <= 15.0):
            raise ValueError(f"angle of attack {self.aoa_deg} is outside -5 to 15 degrees")
