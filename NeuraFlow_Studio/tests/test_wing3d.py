"""Finite wings: geometry, the vortex lattice against textbook results, and its coupling with section polars."""
import math

import numpy as np
import pytest

from neuraflow.wing3d import VLM, FiniteWing, SectionPolars, ThinPolars, Wing, build_lattice, zero_lift_angle_thin


def test_planform_area_aspect_ratio_and_mac():
    w = Wing(span=12.0, root_chord=1.6, taper=0.5)
    assert w.area == pytest.approx(14.4)
    assert w.aspect_ratio == pytest.approx(10.0)
    # mean aerodynamic chord of a trapezoid: 2/3 c_r (1 + l + l^2) / (1 + l)
    assert w.mean_aerodynamic_chord == pytest.approx(2 / 3 * 1.6 * (1 + 0.5 + 0.25) / 1.5, rel=1e-5)
    e = Wing(span=8.0, root_chord=1.0, planform="elliptic")
    assert e.area == pytest.approx(math.pi * 8.0 / 4.0)
    with pytest.raises(ValueError):
        Wing(span=8.0, root_chord=1.0, root_section=(2, 4, 12), tip_section=(2, 3, 0, 12))


def test_thin_aerofoil_zero_lift_angle_of_naca_2412():
    # the classic textbook value: -2.08 degrees
    assert math.degrees(zero_lift_angle_thin((2, 4, 12))) == pytest.approx(-2.08, abs=0.01)
    assert zero_lift_angle_thin((0, 0, 12)) == 0.0


def test_textbook_swept_wing_of_bertin_and_cummings():
    # aspect ratio 5, 45 degree sweep, no taper, four horseshoes per semi span: CL_alpha = 3.443 per radian
    w = Wing(span=5.0, root_chord=1.0, sweep_deg=45.0)
    v = VLM(build_lattice(w, n_span=8, n_chord=1, spacing="uniform"))
    assert v.lift_slope() == pytest.approx(3.443, abs=0.005)


def test_elliptic_wing_has_elliptic_loading():
    w = Wing(span=8.0, root_chord=4 / math.pi, planform="elliptic")
    v = VLM(build_lattice(w, n_span=40, n_chord=4))
    s = v.solve(5.0)
    assert v.efficiency(s) == pytest.approx(1.0, abs=2e-3)
    assert s.CDi == pytest.approx(s.CL ** 2 / (math.pi * w.aspect_ratio), rel=3e-3)
    # lift slope within 2.5 percent of the lifting surface estimate with Jones' edge correction (4.89 per rad)
    assert v.lift_slope() == pytest.approx(4.89, rel=0.025)
    # the near field forces agree with the far field
    assert s.CL_near == pytest.approx(s.CL, rel=5e-3)


def test_planar_lattice_stays_well_conditioned_with_camber():
    # with vortices on the curved camber surface this case blew up at 80 strips (16 November 2026)
    w = Wing(span=8.0, root_chord=1.0, root_section=(4, 4, 15))
    out = []
    for n in (40, 80):
        v = VLM(build_lattice(w, n_span=n, n_chord=6))
        assert np.linalg.cond(v.aic) < 2e3
        out.append(v.solve(4.0))
    assert out[1].CL == pytest.approx(out[0].CL, rel=1e-2)
    # induced drag converges more slowly on a rectangular wing (square root loading at the tips)
    assert out[1].CDi == pytest.approx(out[0].CDi, rel=3e-2)
    assert out[0].CL > 0.55                      # camber adds lift at four degrees


def test_coupling_with_thin_aerofoil_polars_gives_back_the_lattice():
    w = Wing(span=12.0, root_chord=1.6, taper=0.5, twist_tip_deg=-2.0, root_section=(0, 0, 12))
    fw = FiniteWing(w, polars=ThinPolars(), speed=50.0, n_span=30, n_chord=4)
    for a in (0.0, 4.0):
        r, s = fw.solve(a), fw.vlm.solve(a)
        assert r.converged and r.iterations == 1
        assert r.CL == pytest.approx(s.CL, abs=1e-9)
        assert r.CDi == pytest.approx(s.CDi, abs=1e-12)


def test_coupled_wing_with_the_emulators_polars():
    w = Wing(span=12.0, root_chord=1.6, taper=0.5, twist_tip_deg=-2.0, root_section=(2, 4, 12))
    fw = FiniteWing(w, polars=SectionPolars(), speed=50.0, n_span=30, n_chord=4)
    r0, r4 = fw.solve(0.0), fw.solve(4.0)
    for r in (r0, r4):
        assert r.converged and r.all_in_range
        assert r.CD == pytest.approx(r.CDi + r.CDp)
        assert 0.006 < r.CDp < 0.012                 # section drag of a 12 percent section at 2.6 to 5 million
    # the real lift slope is below thin aerofoil theory's: about 5 per radian for this aspect ratio 10 wing
    slope = (r4.CL - r0.CL) / math.radians(4.0)
    assert 4.5 < slope < 5.5
    # a required lift is met
    r = fw.at_lift(0.5)
    assert r.CL == pytest.approx(0.5, abs=1e-4) and r.LD > 20
    # strips report their own Reynolds number U c / nu
    assert min(r.strips["reynolds"]) == pytest.approx(50.0 * min(r.strips["chord"]) / 1.56e-5)


def test_strips_outside_the_benchmarks_range_are_flagged():
    # a 0.3 m tip chord at 50 m/s is a Reynolds number of about 1 million, below the data
    w = Wing(span=8.0, root_chord=1.2, taper=0.25, root_section=(2, 4, 12))
    r = FiniteWing(w, speed=50.0, n_span=30, n_chord=2).solve(2.0)
    assert not r.all_in_range
    assert not all(r.strips["in_range"]) and any(r.strips["in_range"])
