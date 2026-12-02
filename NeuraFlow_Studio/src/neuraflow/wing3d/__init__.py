"""Finite wings: planform geometry from NACA sections, a vortex lattice method, and its coupling with the
coefficient emulator's section polars (16 November 2026)."""
from neuraflow.wing3d.coupled import FiniteWing, SectionPolars, ThinPolars, WingResult  # noqa: F401
from neuraflow.wing3d.geometry import Wing, build_lattice, zero_lift_angle_thin  # noqa: F401
from neuraflow.wing3d.vlm import VLM, VLMSolution  # noqa: F401
