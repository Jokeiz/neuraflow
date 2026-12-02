"""Lab check 2B, the comparison: the deployed heat and wave networks against the two retrained designs, on the same
held out fields (lab_check2_fields.py).

    python 7_Code/lab_validation/lab_check2_compare.py <folder with the Kaggle outputs of Lab check 2B>

The folder must hold results.json and the exported fno_heat.onnx, fno_wave.onnx (new design) and
fno_heat_deployed_design.onnx, fno_wave_deployed_design.onnx. The ONNX files are scored again here with onnxruntime
on the CPU, so the numbers in the summary are those of the files the page would load, not only those reported by the
notebook. Writes docs/results/evals/lab_check2_summary.json and docs/results/figures/lab_check2_heat_wave.png.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lab_check2_fields as L  # noqa: E402
from lab_check2_old_networks import onnx_predict  # noqa: E402

ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
EVALS = os.path.join(ROOT, "NeuraFlow_Studio", "docs", "results", "evals")
FIGS = os.path.join(ROOT, "NeuraFlow_Studio", "docs", "results", "figures")
LABELS = {"deployed": "deployed network", "retrained_deployed_design": "deployed design, retrained",
          "new_design": "new design"}


def robustness(eq, predict, n=12, seed=7):
    """Checks outside every training family: white noise (all wavenumbers at once), very small and very large
    amplitudes (the schemes are linear, so the forecast must scale with the field), a shifted copy (the schemes are
    periodic, so shifting the input must shift the forecast) and a constant field (it must stay constant, apart from
    the wave scheme's damping)."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((n, L.N, L.N))
    base = L.test_sets(n=4, seed=99)[0]["mixtures on an offset"]
    out = {"white noise": L.summarise(L.score(eq, predict, noise))}
    p0 = predict(base.astype(np.float32)).astype(np.float64)
    for lam in (1e-3, 10.0, 100.0):
        pl = predict((lam * base).astype(np.float32)).astype(np.float64) / lam
        out[f"scale x{lam:g}, change in the forecast"] = float(max(L.rel(a, b) for a, b in zip(pl, p0)))
    sh = predict(np.roll(base, (11, -23), axis=(1, 2)).astype(np.float32)).astype(np.float64)
    out["shift by (11, -23) cells, mismatch"] = float(max(L.rel(a, np.roll(b, (11, -23), axis=(0, 1)))
                                                         for a, b in zip(sh, p0)))
    const = np.full((1, L.N, L.N), 0.7)
    pc = predict(const.astype(np.float32)).astype(np.float64)[0]
    out["constant 0.7, forecast mean and spread"] = [float(pc.mean()), float(pc.std())]
    out["constant 0.7, solver mean"] = float(L.SOLVER[eq](const[0]).mean())
    return out


def main():
    src = sys.argv[1]
    kaggle = json.load(open(os.path.join(src, "results.json")))
    old = json.load(open(os.path.join(EVALS, "lab_check2_deployed.json")))
    sets, names = L.test_sets()
    cs = L.checksum(sets)
    assert abs(cs - kaggle["test_checksum"]) < 1e-6 * cs, "the test fields differ from the notebook's"
    out = {"test_checksum": cs, "kaggle": {k: kaggle[k] for k in ("started", "finished", "hours", "device", "torch")
                                           if k in kaggle}, "export": kaggle.get("export", {}), "scores": {}}
    files = {"retrained_deployed_design": "fno_{eq}_deployed_design.onnx", "new_design": "fno_{eq}.onnx"}
    for eq in ("heat", "wave"):
        out["scores"][eq] = {"deployed": old[eq]}
        for key, pat in files.items():
            path = os.path.join(src, pat.format(eq=eq))
            nb = kaggle["networks"][f"{eq}_{'new_design' if key == 'new_design' else 'deployed_design'}"]["scores"]
            if not os.path.exists(path):
                # not downloaded: keep the notebook's own scores for this design
                out["scores"][eq][key] = nb
                out.setdefault("source", {})[f"{eq}_{key}"] = "notebook (ONNX file not downloaded)"
                continue
            out["scores"][eq][key] = L.score_all(eq, onnx_predict(path), sets, names)
            out.setdefault("source", {})[f"{eq}_{key}"] = f"{os.path.basename(path)} scored again on this computer"
            # the file must score as the notebook's torch model did
            gap = max(abs(out["scores"][eq][key][f]["net_vs_solver_mean"] - nb[f]["net_vs_solver_mean"]) for f in nb)
            out.setdefault("onnx_vs_notebook_max_gap", {})[f"{eq}_{key}"] = gap
        new = out["scores"][eq]["new_design"]
        out.setdefault("robustness", {})[eq] = {
            "new_design": robustness(eq, onnx_predict(os.path.join(src, files["new_design"].format(eq=eq)))),
            "deployed": robustness(eq, onnx_predict(os.path.join(ROOT, "6_Models", "lab_networks_old_2026-06",
                                                                 f"fno_{eq}.onnx")))}
        out.setdefault("passes", {})[eq] = {
            "below_a_fifth_of_the_change_everywhere": all(r["net_vs_solver_mean"] < r["change_mean"] / 5
                                                          for r in new.values()),
            "better_than_deployed_everywhere": all(new[f]["net_vs_solver_mean"] < old[eq][f]["net_vs_solver_mean"]
                                                   for f in new)}
    with open(os.path.join(EVALS, "lab_check2_summary.json"), "w") as f:
        json.dump(out, f, indent=1)

    for eq in ("heat", "wave"):
        print(f"\n{eq}: mean error against the solver (true change in brackets)")
        print(f"  {'family':38s} " + "  ".join(f"{LABELS[k]:>26s}" for k in LABELS))
        for fam, r0 in out["scores"][eq]["deployed"].items():
            vals = "  ".join(f"{out['scores'][eq][k][fam]['net_vs_solver_mean'] * 100:25.3f}%" for k in LABELS)
            print(f"  {fam:38s} {vals}   ({r0['change_mean'] * 100:.2f}%)")
        print("  passes:", out["passes"][eq])
        for who, r in out["robustness"][eq].items():
            print(f"  robustness, {who}: white noise {r['white noise']['net_vs_solver_mean'] * 100:.3f}% "
                  f"(change {r['white noise']['change_mean'] * 100:.1f}%), " +
                  ", ".join(f"{k} {v:.2e}" for k, v in r.items() if isinstance(v, float)))
    print("ONNX against the notebook:", out["onnx_vs_notebook_max_gap"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fams = list(out["scores"]["heat"]["deployed"].keys())
    fig, ax = plt.subplots(1, 2, figsize=(14, 6.2), sharey=True)
    colors = {"deployed": "#c44e52", "retrained_deployed_design": "#dd8452", "new_design": "#4c72b0"}
    for a, eq in zip(ax, ("heat", "wave")):
        y = np.arange(len(fams))
        ch = [out["scores"][eq]["deployed"][f]["change_mean"] for f in fams]
        a.barh(y - 0.3, ch, 0.2, color="0.75", label="true change (repeating the input)")
        for i, k in enumerate(LABELS):
            a.barh(y - 0.1 + 0.2 * i, [out["scores"][eq][k][f]["net_vs_solver_mean"] for f in fams], 0.2,
                   color=colors[k], label=LABELS[k])
        a.set_xscale("log")
        a.set_yticks(y)
        a.set_yticklabels(fams, fontsize=9)
        a.invert_yaxis()
        a.grid(alpha=0.3, axis="x")
        a.set_title(f"{eq} network: mean error against the solver over 8 steps")
        a.set_xlabel("relative L2 error")
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, frameon=False)
    plt.tight_layout(rect=(0, 0.06, 1, 1))
    os.makedirs(FIGS, exist_ok=True)
    plt.savefig(os.path.join(FIGS, "lab_check2_heat_wave.png"), dpi=140)
    print("wrote", os.path.join(EVALS, "lab_check2_summary.json"), "and the figure")


if __name__ == "__main__":
    main()
