from pathlib import Path

from neuraflow.cfd.case import AirfoilCase, build_case
from neuraflow.cfd.checkpoint import (
    Checkpointer,
    enable_periodic_writes,
    last_logged_iteration,
    numeric_dirs,
    set_start_from_latest,
)

NAME = "airFoil2D_SST_85.752_6.341_0.382_6.715_8.448"


def test_controldict_edits_only_touch_top_level_entries(tmp_path):
    case = tmp_path / "case"
    build_case(AirfoilCase.from_name(NAME), case)
    before = (case / "system" / "controlDict").read_text()
    enable_periodic_writes(case, 2500)
    set_start_from_latest(case)
    after = (case / "system" / "controlDict").read_text()
    assert "writeInterval   2500;" in after and "writeFormat     binary;" in after
    assert "purgeWrite      2;" in after and "startFrom       latestTime;" in after
    # function objects keep their own write settings
    import re
    nested = re.compile(r"(?m)^[ \t]+writeInterval[ \t]+\$endTime;")   # indented lines only
    assert len(nested.findall(after)) == len(nested.findall(before)) == 2
    assert "endTime\t20000;" in after


def fake_processors(case: Path, n: int, times):
    for i in range(n):
        (case / f"processor{i}" / "constant" / "polyMesh").mkdir(parents=True)
        (case / f"processor{i}" / "constant" / "polyMesh" / "points").write_text(f"mesh {i}")
        for t in times:
            (case / f"processor{i}" / str(t)).mkdir()
            (case / f"processor{i}" / str(t) / "U").write_text(f"U {i} {t}")
    (case / "postProcessing" / "forceCoeffs1" / "0").mkdir(parents=True)
    (case / "postProcessing" / "forceCoeffs1" / "0" / "coefficient.dat").write_text("# Time Cd Cl\n1 0.1 0.2\n")


def test_save_and_restore_round_trip(tmp_path):
    commits = []
    ck = Checkpointer(root=tmp_path / "store", case_name=NAME, commit=lambda: commits.append(1), every=2500)
    case = tmp_path / "case"
    fake_processors(case, 4, [2500, 5000])
    assert numeric_dirs(case / "processor0") == [2500, 5000]
    ck.save(case, 2500, 4)
    ck.save(case, 5000, 4)
    assert ck.meta()["time"] == 5000 and len(commits) == 4
    assert [p.name for p in ck.dir.iterdir()] == ["t5000"]       # the older one is retired
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    assert ck.restore(fresh, 4) == 5000
    assert (fresh / "processor3" / "5000" / "U").read_text() == "U 3 5000"
    assert not (fresh / "processor3" / "2500").exists()
    assert (fresh / "postProcessing" / "forceCoeffs1" / "0" / "coefficient.dat").exists()
    assert ck.restore(fresh, 8) is None              # a different decomposition cannot resume
    ck.clear()
    assert ck.meta() is None


def test_cut_short_copy_is_ignored_and_old_ones_retired(tmp_path):
    ck = Checkpointer(root=tmp_path / "store", case_name=NAME, every=2500)
    case = tmp_path / "case"
    fake_processors(case, 2, [2500, 5000])
    ck.save(case, 2500, 2)
    # a newer copy pre empted before its `complete` file was written
    partial = ck.dir / "t5000" / "processor0" / "5000"
    partial.mkdir(parents=True)
    (partial / "U").write_text("half")
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    assert ck.restore(fresh, 2) == 2500
    assert (fresh / "processor1" / "2500" / "U").read_text() == "U 1 2500"
    # a later save completes, retires the older checkpoint and any cut short copies
    (case / "processor0" / "7500").mkdir()
    (case / "processor1" / "7500").mkdir()
    ck.save(case, 7500, 2)
    assert sorted(p.name for p in ck.dir.iterdir()) == ["t7500"]
    assert ck.meta()["time"] == 7500
    # a checkpoint half way through retirement (marker already gone) is never used
    (ck.dir / "t7500" / "complete").unlink()
    assert ck.meta() is None and ck.restore(fresh, 2) is None


def test_last_logged_iteration(tmp_path):
    log = tmp_path / "log.simpleFoam"
    log.write_text("Time = 1\n\nfoo\nTime = 2\n\nTime = 2501\n\nbar\n")
    assert last_logged_iteration(log) == 2501
    assert last_logged_iteration(tmp_path / "missing") == 0
