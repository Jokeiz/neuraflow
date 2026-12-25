"""Cost model. Rates from `modal billing rates` on 1 October 2026; per operation
resource use from our measurements (docs/results). Every study shows its estimate
before it runs, and the platform refuses work that would exceed the budget."""
from __future__ import annotations

from dataclasses import dataclass

RATES = {               # USD per unit hour
    "cpu_core": 0.0473,
    "memory_gib": 0.008,
    "t4": 0.59,
    "a10g": 1.10,
}


@dataclass(frozen=True)
class OperationProfile:
    cores: float
    memory_gib: float
    seconds: float
    gpu: str | None = None
    gpu_seconds: float = 0.0

    def cost(self) -> float:
        h = self.seconds / 3600
        c = self.cores * h * RATES["cpu_core"] + self.memory_gib * h * RATES["memory_gib"]
        if self.gpu:
            c += self.gpu_seconds / 3600 * RATES[self.gpu]
        return c


# measured on Modal (docs/results): screening after the fast export, 28 s median per design,
# 40 s allowed for container start; studies of 43 to 48 screened designs billed about $0.11.
# Verification: 20 to 31 minutes on 16 cores, one slow host at 43.
SCREEN = OperationProfile(cores=2, memory_gib=8, seconds=40, gpu="t4", gpu_seconds=1.0)
VERIFY = OperationProfile(cores=16, memory_gib=16, seconds=30 * 60)
GPU_IDLE_WINDOW = OperationProfile(cores=0, memory_gib=0, seconds=0, gpu="t4", gpu_seconds=120)


def emulator_study(max_evaluations: int) -> OperationProfile:
    """A study screened by the coefficient emulator: only the optimiser's own time on two cores (26 December
    2026: 12 s for 1,000 designs and 62 s for 3,000), doubled for a slower host, and 20 s for the container."""
    n = max_evaluations
    return OperationProfile(cores=2, memory_gib=2, seconds=20 + 2 * (0.008 * n + 4.2e-6 * n * n))


def estimate_study(max_evaluations: int, verifications: int, batch_size: int = 8, screening: str = "field") -> dict:
    if screening == "emulator":
        screen, gpu_windows, digits = emulator_study(max_evaluations).cost(), 0.0, 4
    else:
        screen, digits = max_evaluations * SCREEN.cost(), 3
        gpu_windows = (max_evaluations / max(batch_size, 1)) * GPU_IDLE_WINDOW.cost() * 0.25
    verify = verifications * VERIFY.cost()
    return {"screening_usd": round(screen + gpu_windows, digits), "verification_usd": round(verify, 3),
            "total_usd": round(screen + gpu_windows + verify, digits)}
