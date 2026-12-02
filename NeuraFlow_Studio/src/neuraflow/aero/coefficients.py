"""Lift and drag, integrated with the AirfRANS library's own routine.

Keeping one integration routine for everything (benchmark fields, our CFD
fields and surrogate fields) is what makes the numbers comparable. The routine
computes wall shear from the velocity gradient at the wall nodes and pressure
force from the surface pressure, both on the exported 2D mesh.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from neuraflow.geometry.design_space import lift_to_drag


@dataclass
class Coefficients:
    cl: float
    cd: float
    cl_pressure: float
    cl_viscous: float
    cd_pressure: float
    cd_viscous: float

    @property
    def ld(self) -> float:
        return lift_to_drag(self.cl, self.cd)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ld"] = self.ld
        return d


def _pack(result) -> Coefficients:
    (cd, cdp, cdv), (cl, clp, clv) = result
    return Coefficients(cl=float(cl), cd=float(cd), cl_pressure=float(clp), cl_viscous=float(clv),
                        cd_pressure=float(cdp), cd_viscous=float(cdv))


def reference_coefficients(sim) -> Coefficients:
    """Coefficients of the fields stored in the exported case (a CFD solution)."""
    return _pack(sim.force_coefficient(reference=True))


def predicted_coefficients(sim, fields) -> Coefficients:
    """Coefficients of predicted fields (N, 4: u, v, p/rho, nu_t) on the same nodes."""
    import numpy as np

    f = np.asarray(fields, dtype=np.float64)
    sim.velocity = f[:, 0:2]
    sim.pressure = f[:, 2:3]
    sim.nu_t = f[:, 3:4]
    return _pack(sim.force_coefficient(reference=False))
