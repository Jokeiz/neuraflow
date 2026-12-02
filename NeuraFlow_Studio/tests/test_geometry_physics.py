import math

import numpy as np
import pytest

from neuraflow.geometry.naca import NacaSection, coordinates
from neuraflow.physics import FlowCondition, density, kinematic_viscosity


def test_air_properties_match_benchmark():
    # AirfRANS: Reynolds = inlet speed / 1.5498e-5 at 298.15 K, chord 1 m
    assert kinematic_viscosity() == pytest.approx(1.5498e-5, rel=1e-3)
    assert density() == pytest.approx(1.184, rel=2e-3)


def test_reynolds_from_benchmark_name():
    # airFoil2D_SST_31.812_1.334_... has Reynolds 2,052,632.31 in the Phase 3 rows
    f = FlowCondition(31.812, 1.334)
    assert f.reynolds == pytest.approx(2052632.3146356954, rel=1e-9)


def test_flow_condition_rounds_like_the_benchmark():
    f = FlowCondition.from_reynolds(3.0e6, 4.12345)
    assert f.aoa_deg == 4.123
    assert f.inlet_speed == round(3.0e6 * kinematic_viscosity(), 3)
    f.validate()
    with pytest.raises(ValueError):
        FlowCondition.from_reynolds(8e6, 4).validate()
    with pytest.raises(ValueError):
        FlowCondition.from_reynolds(3e6, 20).validate()


def test_naca_0012_is_symmetric_and_closed():
    pts = coordinates((0, 0, 12), nb_samples=2000)
    assert pts.shape == (4001, 2)
    assert tuple(pts[0]) == (1.0, 0.0) and tuple(pts[-1]) == (1.0, 0.0)
    upper, lower = pts[:2001][::-1], pts[2000:]
    assert np.allclose(upper[:, 1], -lower[:, 1], atol=1e-12)
    assert NacaSection.parse("0012").max_thickness() == pytest.approx(0.12, rel=1e-2)


@pytest.mark.parametrize("spec,digits", [
    ("2412", (2.0, 4.0, 12.0)),
    ("NACA 23012", (2.0, 3.0, 0.0, 12.0)),
    ([2.123, 3.832, 1, 9.902], (2.123, 3.832, 1.0, 9.902)),
    ("0.382 6.715 8.448", (0.382, 6.715, 8.448)),
])
def test_parse(spec, digits):
    s = NacaSection.parse(spec)
    assert s.digits == digits
    assert s.family == (4 if len(digits) == 3 else 5)


def test_five_digit_q_digit_has_no_effect_in_benchmark_generator():
    """A quirk of the AirfRANS generator, kept for parity: its reflex branch uses the
    normal camber root m, for which k2/k1 = (3 (m - xf)^2 - m^3) / (1 - m)^3 is exactly
    zero, so Q = 1 draws the same section as Q = 0. Searches therefore fix Q = 0."""
    a = NacaSection((2, 3, 0, 12)).coordinates(400)
    b = NacaSection((2, 3, 1, 12)).coordinates(400)
    assert np.abs(a - b).max() < 1e-12


def test_thickness_ratio():
    assert NacaSection.parse("4415").thickness_ratio == pytest.approx(0.15)
    assert math.isclose(NacaSection.parse("4415").max_thickness(), 0.15, rel_tol=0.02)
