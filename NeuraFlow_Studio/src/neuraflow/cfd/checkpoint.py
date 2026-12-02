"""Checkpoint and resume for long OpenFOAM solves on pre emptible containers.

Modal may pre empt a CPU container and restart the function with the same input.
Without checkpoints a 20,000 iteration solve then starts again from zero. With them
the solver writes its state every `every` iterations, in binary so nothing is lost to
the ascii precision of the benchmark's own writes, and the decomposed state is copied
to persistent storage. A restarted function finds the checkpoint and continues from it.

Writing more often and in binary changes what is written to disk, not the solution:
SIMPLE iterates the same equations whatever the write settings. The benchmark's case
files stay byte identical; only the copy that runs is edited.

Layout in the store:

    <root>/<case name>/ckpt/t<time>/{processorN/constant, processorN/<time>, postProcessing, complete}

Each checkpoint lives in its own folder and the small `complete` file is written last,
so a folder without it is a copy that was cut short. Restore takes the newest complete
folder. Older folders are retired only after a newer one is complete and committed, and
their `complete` file goes first, so a folder half way through deletion is never used.
Nothing is renamed, which keeps the scheme safe on network volumes.
"""
from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


def enable_periodic_writes(case_dir: Path, every: int) -> None:
    cd = Path(case_dir) / "system" / "controlDict"
    text = cd.read_text()
    text, n1 = re.subn(r"(?m)^writeInterval\s+[^;]+;", f"writeInterval   {every};", text)
    text, n2 = re.subn(r"(?m)^writeFormat\s+[^;]+;", "writeFormat     binary;", text)
    text, n3 = re.subn(r"(?m)^purgeWrite\s+[^;]+;", "purgeWrite      2;", text)
    if (n1, n2, n3) != (1, 1, 1):
        raise RuntimeError("controlDict does not have the expected write entries")
    cd.write_text(text)


def set_start_from_latest(case_dir: Path) -> None:
    cd = Path(case_dir) / "system" / "controlDict"
    text, n = re.subn(r"(?m)^startFrom\s+[^;]+;", "startFrom       latestTime;", cd.read_text())
    if n != 1:
        raise RuntimeError("controlDict has no startFrom entry")
    cd.write_text(text)


def numeric_dirs(path: Path) -> list[int]:
    out = []
    for p in Path(path).iterdir() if Path(path).exists() else []:
        if p.is_dir() and p.name.isdigit():
            out.append(int(p.name))
    return sorted(out)


def last_logged_iteration(log: Path) -> int:
    last = 0
    try:
        with open(log, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - 200_000))
            tail = fh.read().decode(errors="replace")
        for m in re.finditer(r"(?m)^Time = (\d+)", tail):
            last = int(m.group(1))
    except OSError:
        pass
    return last


@dataclass
class Checkpointer:
    root: Path                         # persistent directory, for example on a Modal volume
    case_name: str
    commit: Callable[[], None] = lambda: None
    every: int = 2500

    @property
    def dir(self) -> Path:
        return Path(self.root) / self.case_name / "ckpt"

    def _complete(self) -> list[tuple[int, Path, dict]]:
        out = []
        for d in self.dir.glob("t*") if self.dir.exists() else []:
            try:
                m = json.loads((d / "complete").read_text())
                out.append((int(m["time"]), d, m))
            except (OSError, ValueError, KeyError):
                continue                       # cut short, or being retired
        return sorted(out, key=lambda x: x[0])

    def meta(self) -> dict | None:
        done = self._complete()
        if not done:
            return None
        _, d, m = done[-1]
        return {**m, "_dir": str(d)}

    def save(self, case_dir: Path, time: int, n_proc: int) -> None:
        case_dir = Path(case_dir)
        new = self.dir / f"t{time}"
        if new.exists():
            shutil.rmtree(new)
        for i in range(n_proc):
            src = case_dir / f"processor{i}"
            dst = new / f"processor{i}"
            shutil.copytree(src / "constant", dst / "constant")
            shutil.copytree(src / str(time), dst / str(time))
        if (case_dir / "postProcessing").exists():
            shutil.copytree(case_dir / "postProcessing", new / "postProcessing")
        (new / "complete").write_text(json.dumps({"time": time, "n_proc": n_proc}))
        self.commit()
        for t, d, _ in self._complete():
            if t < time:
                (d / "complete").unlink(missing_ok=True)
                shutil.rmtree(d, ignore_errors=True)
        for d in self.dir.glob("t*"):          # copies that were cut short earlier
            if d != new and not (d / "complete").exists():
                shutil.rmtree(d, ignore_errors=True)
        self.commit()

    def restore(self, case_dir: Path, n_proc: int) -> int | None:
        """Copy the latest checkpoint into a freshly built case. Returns its time, or None."""
        m = self.meta()
        if not m or m.get("n_proc") != n_proc:
            return None
        src = Path(m["_dir"])
        case_dir = Path(case_dir)
        for i in range(n_proc):
            dst = case_dir / f"processor{i}"
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src / f"processor{i}", dst)
        if (src / "postProcessing").exists():
            if (case_dir / "postProcessing").exists():
                shutil.rmtree(case_dir / "postProcessing")
            shutil.copytree(src / "postProcessing", case_dir / "postProcessing")
        return int(m["time"])

    def clear(self) -> None:
        if self.dir.exists():
            for _, d, _ in self._complete():
                (d / "complete").unlink(missing_ok=True)
            shutil.rmtree(self.dir, ignore_errors=True)
        self.commit()
