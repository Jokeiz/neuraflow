"""The wrapper round the benchmark's force routine: which number is lift, which is drag, and where a model's fields
go. The routine itself belongs to the airfrans library and is checked against our CFD on Modal."""
import numpy as np
import pytest

from neuraflow.aero.coefficients import predicted_coefficients, reference_coefficients


class StandIn:
    """airfrans.Simulation as far as the wrapper sees it: force_coefficient gives (drag, its pressure and viscous
    parts), then (lift, its parts). For a model's fields the answer is built from them, so a mixed up column shows."""

    def __init__(self):
        self.velocity = self.pressure = self.nu_t = None

    def force_coefficient(self, reference=False):
        if reference:
            return (0.0120, 0.0040, 0.0080), (0.90, 0.901, -0.001)
        assert self.velocity.shape == (3, 2) and self.pressure.shape == (3, 1) and self.nu_t.shape == (3, 1)
        u, v = self.velocity.sum(0)
        return (u, v, self.nu_t.sum()), (self.pressure.sum(), 0.5, 0.25)


def test_reference_coefficients_keep_lift_and_drag_apart():
    c = reference_coefficients(StandIn())
    assert (c.cl, c.cd) == (0.90, 0.0120)
    assert (c.cd_pressure, c.cd_viscous) == (0.0040, 0.0080)
    assert (c.cl_pressure, c.cl_viscous) == (0.901, -0.001)
    assert c.ld == pytest.approx(75.0)
    assert c.to_dict()["ld"] == c.ld and c.to_dict()["cd"] == c.cd


def test_predicted_fields_go_to_the_right_places():
    fields = np.array([[1.0, 10.0, 100.0, 1000.0]] * 3, dtype=np.float32)       # u, v, p / rho, nu_t
    c = predicted_coefficients(StandIn(), fields)
    assert (c.cd, c.cd_pressure, c.cd_viscous) == (3.0, 30.0, 3000.0)
    assert (c.cl, c.cl_pressure, c.cl_viscous) == (300.0, 0.5, 0.25)
