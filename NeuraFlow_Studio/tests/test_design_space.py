import random

import pytest

from neuraflow.geometry.design_space import (
    Constraint,
    Design,
    SearchSpace,
    design_in_distribution,
    lift_to_drag,
    section_in_distribution,
)
from neuraflow.geometry.naca import NacaSection


def test_in_distribution_four_digit():
    assert section_in_distribution(NacaSection((2, 4, 12)))
    assert section_in_distribution(NacaSection((0, 0, 12)))           # symmetric: P = 0 allowed
    assert not section_in_distribution(NacaSection((2, 1, 12)))       # P between 0 and 1.5 is not
    assert not section_in_distribution(NacaSection((8, 4, 12)))       # camber above 7 percent
    assert not section_in_distribution(NacaSection((2, 4, 25)))       # too thick


def test_in_distribution_five_digit():
    assert section_in_distribution(NacaSection((2, 3, 0, 12)))
    assert section_in_distribution(NacaSection((2, 3, 1, 12)))
    assert not section_in_distribution(NacaSection((2, 2, 0, 12)))    # P below 3
    assert not section_in_distribution(NacaSection((5, 3, 0, 12)))    # L above 4


def test_design_flags_flow_envelope():
    assert design_in_distribution(Design.make("2412", 3e6, 4))
    assert not design_in_distribution(Design.make("2412", 1e6, 4))
    assert not design_in_distribution(Design.make("2412", 3e6, 16))


def test_design_dict_round_trip():
    d = Design.make([2.1, 4.2, 11.7], 4.2e6, 3.3)
    e = Design.from_dict(d.to_dict())
    assert e == d


def test_search_space_validation_and_sampling():
    s = SearchSpace(family=4, m=(1, 5), p4=(2, 6), xx=(9, 15), reynolds=(3e6, 3e6), aoa=(2, 6),
                    constraints=[Constraint("thickness", "min", 0.10)])
    s.validate()
    rng = random.Random(0)
    for _ in range(50):
        d = s.sample(rng)
        m, p, xx = d.section.digits
        assert 1 <= m <= 5 and 2 <= p <= 6 and 9 <= xx <= 15
        assert 2 <= d.flow.aoa_deg <= 6
        assert design_in_distribution(d)
    t = SearchSpace.from_dict(s.to_dict())
    assert t.constraints[0].bound == 0.10 and t.xx == (9, 15)


@pytest.mark.parametrize("bad", [dict(xx=(3, 12)), dict(reynolds=(1e6, 3e6)), dict(aoa=(-8, 4)),
                                 dict(m=(5, 2))])
def test_search_space_rejects_bad_ranges(bad):
    with pytest.raises(ValueError):
        SearchSpace(**bad).validate()


def test_constraint_violation_convention():
    c = Constraint("cl", "min", 0.5)
    assert c.violation(0.6) == 0 and c.satisfied(0.6)
    assert c.violation(0.4) == pytest.approx(0.1) and not c.satisfied(0.4)
    d = Constraint("cd", "max", 0.012)
    assert d.violation(0.013) == pytest.approx(0.001)


def test_lift_to_drag():
    assert lift_to_drag(0.8, 0.01) == pytest.approx(80)
    assert lift_to_drag(0.8, 0.0) != lift_to_drag(0.8, 0.0)   # nan
