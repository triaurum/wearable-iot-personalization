"""Export all paper tables and plotting inputs from completed study computations."""
from pathlib import Path
import csv
import json
import os
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from iotj_paths import DATA_ROOT

RESULTS = ROOT / "results"
OUTPUT = RESULTS / "reproduction/data"
INPUTS = {}


def read(path):
    path = Path(path)
    INPUTS[str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)] = path
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def interval(values):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Bootstrap requires a nonempty finite participant vector")
    boot = np.random.default_rng(20261202).integers(len(x), size=(2000, len(x)))
    return dict(v=float(x.mean()), ci=np.percentile(x[boot].mean(1), [2.5, 97.5]).tolist())


def table(number, caption, columns, rows):
    def tex(value):
        return str(value).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
    folder = RESULTS / "reproduction/tables"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"table-{number:02}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)
    text = [r"\begin{table*}", r"\caption{" + caption + "}", r"\centering\footnotesize",
            r"\begin{tabular}{" + "l" * len(columns) + "}", r"\hline",
            " & ".join(map(tex, columns)) + r"\\\hline"]
    text += [" & ".join(map(tex, row)) + r"\\" for row in rows]
    text += [r"\hline\end{tabular}", r"\end{table*}"]
    (folder / f"table-{number:02}.tex").write_text("\n".join(text) + "\n", encoding="utf-8")


def refresh_counts(summary):
    """Apply the final manuscript's tie convention to current and older computed units."""
    groups = {(r["ds"], r["base"], r["phase"]) for r in summary["user_seed_mean"]}
    cells = ["S", "G", "Sh", "Sah", "P"]
    for dataset, base, phase in groups:
        matrices = []
        users = None
        for seed in range(3):
            path = RESULTS / f"decomposition/units/{dataset}__{base}__{seed}__{phase}.npz"
            INPUTS[str(path.relative_to(ROOT))] = path
            with np.load(path) as unit:
                current = unit["users"].tolist()
                if users is None:
                    users, names = current, unit["names"].tolist()
                if set(current) != set(users) or unit["names"].tolist() != names:
                    raise ValueError(f"Participant or condition mismatch in {path}")
                matrices.append(unit["m"][[current.index(u) for u in users]])
        means = np.mean(matrices, axis=0)
        for row in summary["user_seed_mean"]:
            if (row["ds"], row["base"], row["phase"]) != (dataset, base, phase):
                continue
            values = means[:, names.index(row["condition"]), :, 0]
            values = values[np.isfinite(values[:, [0, 1, 2, 4]]).all(axis=1)]
            if len(values) != row["n"]:
                raise ValueError("Summary and metric units have different cohort sizes")
            delta = values[:, 4] - values[:, 0]
            row["below_S"] = float(np.mean(delta < -1e-10))
            row["below_S_ties"] = int(np.sum(np.abs(delta) <= 1e-10))
            if row.get("rule"):
                delta = values[:, cells.index(row["rule"])] - values[:, 4]
                row["harm"] = float(np.mean(delta < -1e-10))
                row["harm_ties"] = int(np.sum(np.abs(delta) <= 1e-10))


def main():
    dump(RESULTS / "reproduction/export_manifest.json", dict(status="incomplete", source="computed"))
    summary = read(RESULTS / "decomposition/summary.json")
    revision = OUTPUT / "revision"
    sources = {"summary": "wrist/summary", "wrist_summary": "wrist/wrist_summary",
               "existing_results": "wrist/existing_results", "r23_results": "wrist/r23_results",
               "fedala_r23_results": "fedala/fedala_r23_results",
               "strict_forward_summary": "forward/strict_forward_summary",
               "wrist_switching": "wrist/wrist_switching"}
    for name, source in sources.items():
        dump(revision / f"{name}.json", read(RESULTS / "revision" / (source + ".json")))
    if "--prepare" in sys.argv:
        print("Prepared current revision summaries for numerical table generation")
        return
    refresh_counts(summary)
    dump(OUTPUT / "revised_summary.json", summary)
    for name in ["small_sample", "extended_sensing", "mirror_summary", "gap_summary", "recall_common", "non_sleep"]:
        dump(OUTPUT / f"{name}.json", read(RESULTS / "paired_evaluation" / f"{name}.json"))
    dump(OUTPUT / "selected_settings.json", read(RESULTS / "decomposition/selected.json"))
    dump(OUTPUT / "reference_priors.json", read(RESULTS / "calibration/reference_priors.json"))
    rows = summary["user_seed_mean"]

    def row(ds, base, condition, phase="all"):
        found = [r for r in rows if (r["ds"], r["base"], r["condition"], r["phase"]) == (ds, base, condition, phase)]
        if len(found) != 1:
            raise ValueError(f"Missing or ambiguous result {ds}/{base}/{phase}/{condition}")
        return found[0]

    specs = [
        ("C24", "ffy", "identity", "all", "rot60", "all", "CAPTURE-24 / new\nRotation"),
        ("C24", "ffy", "identity_late", "all", "identity", "cut", "CAPTURE-24 / new\nEarlier adaptation"),
        ("PA", "fl", "RightWrist_0", "all", "RightWrist_1", "all", "PAAWS / participating\nSimultaneous right wrist"),
        ("PA", "ffl", "RightWrist_0", "all", "RightWrist_1", "all", "PAAWS / new\nSimultaneous right wrist")]
    figure = dict(benefit=[], shares=[], standardization=[])
    paths = []
    for ds, base, before, p0, after, p1, label in specs:
        b, a = row(ds, base, before, p0), row(ds, base, after, p1)
        change = next(r for r in summary["changes"] if
                      (r["ds"], r["base"], r["seed"], r["before"], r["after"]) == (ds, base, "mean", before, after))
        figure["benefit"].append(dict(label=label, n=change["n"], before=b["pairs"]["P-S"],
                                      after=a["pairs"]["P-S"], drop=change["benefit_decrease"]))
        figure["shares"].append(dict(label=label, n=change["n"], habit=change["habit_change"],
                                     appearance=change["appearance_change"]))
        signal = a["pairs"]["Sh-S"]["v"] - b["pairs"]["Sh-S"]["v"]
        total = -change["benefit_decrease"]["v"]
        paths.append(dict(label="CAPTURE-24, temporal" if p1 == "cut" else label,
                          n=change["n"], total=total, habit=change["habit_change"]["v"],
                          appearance=change["appearance_change"]["v"], signal_candidate=signal,
                          final_candidate=total - signal))
    paths.insert(0, paths.pop(1))

    # These records contain current fitted predictions on the same scoring windows.
    cfstats = []
    for seed in range(3):
        records = [read(p) for p in sorted((RESULTS / "standardization/results").glob(f"CF_CAPTURE-24_ffy_{seed}_*.json"))]
        records = [r for r in records if "skip" not in r]
        if len(records) != row("C24", "ffy", "identity", "cut")["n"]:
            raise ValueError(f"Incomplete counterfactual records for seed {seed}")
        supported = [r for r in records if "skip" not in r["thresholds"]["5"]]
        if len(supported) != len(records):
            raise ValueError("Primary common-activity support is incomplete")
        figure["standardization"].append(dict(seed=seed, observed=float(np.mean([r["obs"] for r in records])),
                                               seen=float(np.mean([r["thresholds"]["5"]["seen"] for r in records])),
                                               standardized=float(np.mean([r["thresholds"]["5"]["std"] for r in records]))))
        for threshold in ("1", "5", "10", "20"):
            keep = [r["thresholds"][threshold] for r in records if "skip" not in r["thresholds"][threshold]]
            if keep:
                cfstats.append(dict(ds="CAPTURE-24", seed=seed, threshold=threshold,
                                    stats={k: interval([r[k] for r in keep]) for k in
                                           ("seen", "std", "selection", "reweight", "excluded_contribution")}))
    dump(OUTPUT / "figure_data.json", figure)
    dump(OUTPUT / "candidate_paths.json", paths)
    dump(OUTPUT / "counterfactual_sensitivity.json", cfstats)

    orientation = []
    for ds, bases in [("C24", ("v3", "ffy")), ("PA", ("fl", "ffl"))]:
        for base in bases:
            prefix = "sensing/results/units/CAPTURE-24" if ds == "C24" else "paaws/results/units/PAAWSFL"
            for degree in (15, 30, 45, 60, 90):
                condition = f"x{degree}"
                ratios = []
                for seed in range(3):
                    path = RESULTS / f"{prefix}__{base}__{seed}.npz"
                    INPUTS[str(path.relative_to(ROOT))] = path
                    with np.load(path) as unit:
                        index = list(unit["names"]).index(condition)
                        matched = list(unit["names"]).index("identity")
                        majority = float(unit["maj_vis"].mean())
                        denominator = float(unit["accS_vis"][:, matched].mean()) - majority
                        if denominator <= 0:
                            raise ValueError(f"Undefined usability reference in {path}")
                        ratios.append((float(unit["accS_vis"][:, index].mean()) - majority) / denominator)
                r = row(ds, base, condition)
                orientation.append(dict(dataset=ds, setting=base, condition=condition, n=r["n"],
                                        difference=r["pairs"]["G-P"], global_retention_by_seed=ratios,
                                        all_seeds_global_usable=min(ratios) >= 0.5))
    choices = []
    for ds, base, condition, phase in [("PA", "fl", "RightWrist_1", "all"),
                                      ("PA", "ffl", "RightWrist_1", "all"),
                                      ("C24", "ffy", "identity", "cut")]:
        r = row(ds, base, condition, phase)
        choices.append(dict(dataset=ds, setting=base, condition=condition, phase=phase, n=r["n"],
                            difference=r["pairs"]["selected-P"], below_P_percent=100 * r["harm"]))
    dump(OUTPUT / "figure_selection_data.json", dict(orientation=orientation, candidate_choices=choices))

    # Algorithm definitions are static. Every numerical results table uses current outputs.
    static = ROOT / "paper/tables/table-01.tex"
    dest = RESULTS / "reproduction/tables"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "table_macros.tex").write_text(
        "\\newcolumntype{L}[1]{>{\\raggedright\\arraybackslash}p{#1}}\n"
        "\\newcommand{\\Acc}{\\operatorname{Acc}}\n", encoding="utf-8")
    (dest / static.name).write_bytes(static.read_bytes())
    datasets = []
    priors = read(RESULTS / "calibration/reference_priors.json")
    for ds in ("CAPTURE-24", "PAAWSFL", "ExtraSensory"):
        meta = read(DATA_ROOT / "processed/unified" / ds / "meta.json")
        split = read(DATA_ROOT / "processed/split" / ds / "split_meta.json")
        configs = [r for r in priors if r["dataset"] == ds]
        folds = [r["ccvr_users"] for r in configs if r["base"] in ("ffy", "ffl")]
        main_users = row("C24", "v3", "identity")["n"] if ds == "CAPTURE-24" else row("PA", "fl", "RightWrist_0")["n"] if ds == "PAAWSFL" else row("ES", "Ssp", "identity")["n"]
        temporal = row("C24", "ffy", "identity", "cut")["n"] if ds == "CAPTURE-24" else row("ES", "S", "identity")["n"] if ds == "ExtraSensory" else "n/a"
        watch = row("ES", "Ssp", "watch")["n"] if ds == "ExtraSensory" else "n/a"
        datasets.append([ds, configs[0]["ccvr_users"], folds or "n/a", main_users, temporal, watch,
                         len(split["classes"]), meta["hz"], meta["window_seconds"], meta["windows"]])
    table(2, "Data produced by the current preprocessing run",
          ["Dataset", "Global clients", "Clients per held-out fold", "Main users", "Temporal users", "Watch users",
           "Classes", "Hz", "Window seconds", "Windows"], datasets)
    def scores(r):
        return [round(r["mean"][c][0], 6) for c in ("S", "G", "Sh", "P")]
    focal = [row(ds, base, name, phase) for ds, bases in [("C24", ("v3", "ffy")), ("PA", ("fl", "ffl"))]
             for base in bases for phase, name in
             ([("all", "identity"), ("all", "rot60")] if ds == "C24" else [("all", "RightWrist_0"), ("all", "RightWrist_1")])]
    focal += [row("C24", "ffy", "identity_late"), row("C24", "ffy", "identity", "cut")]
    deployment_rows = [[r["ds"], r["base"], r["phase"], r["condition"], r["n"], r["mean"]["S"][0], r["mean"]["P"][0],
                        r["pairs"]["P-S"]["v"], r["pairs"]["P-S"]["ci"], 100 * r["below_S"]] for r in focal]
    wrist = read(revision / "wrist_summary.json")
    switching = read(revision / "wrist_switching.json")
    selected = wrist["arms"]["ffl_A_selected"]
    for condition in ("left", "right"):
        r = selected[condition]
        deployment_rows.append(["PA", "selection-held-out", "all", condition, 19, r["S"]["mean"], r["P"]["mean"],
                                r["gain"]["mean"], r["gain"]["seed_20261202"][1:], switching["dev_lower_pct"][condition]])
    table(3, "Deployment accuracy and personalization benefit from the current run",
          ["Dataset", "Group", "Phase", "Condition", "Users", "S", "P", "P-S", "95% CI", "Below S percent"],
          deployment_rows)
    table(4, "Accuracy, balanced accuracy and macro-F1 candidate contrasts",
          ["Dataset", "Group", "Phase", "Condition", "Metric", "P-S", "G-S", "P-G"],
          [[r["ds"], r["base"], r["phase"], r["condition"], metric,
            r["mean"]["P"][i]-r["mean"]["S"][i], r["mean"]["G"][i]-r["mean"]["S"][i],
            r["mean"]["P"][i]-r["mean"]["G"][i]]
           for r in focal for i, metric in enumerate(("Accuracy", "Balanced accuracy", "Macro-F1"))])
    recall_path = RESULTS / "paired_evaluation/per_class_recall.csv"
    with recall_path.open(encoding="utf-8-sig", newline="") as handle:
        recall = list(csv.reader(handle))
    table(5, "Class-specific recall differences", recall[0], recall[1:])
    read(RESULTS / "table_vi/summary.json")
    ab_text = (RESULTS / "table_vi/table-06ab.tex").read_text(encoding="utf-8")
    panel_c = (RESULTS / "tables/generated_tab_own_global.tex").read_text(encoding="utf-8")
    ab_text = ab_text.rsplit(r"\end{table*}", 1)[0] + "\n" + panel_c + "\n" + r"\end{table*}" + "\n"
    (dest / "table-06.tex").write_text(ab_text, encoding="utf-8")
    scenarios = [("C24", b, n, p) for b in ("v3", "ffy") for n, p in (("identity", "all"), ("my", "all"))]
    scenarios += [("C24", "ffy", "identity", "cut")]
    scenarios += [("PA", b, n, "all") for b in ("fl", "ffl") for n in ("RightWrist_0", "RightWrist_1")]
    chosen = [row(*key[:3], key[3]) for key in scenarios]
    table(7, "Candidate choices on the current scoring pools",
          ["Dataset", "Group", "Phase", "Condition", "Users", "S", "G", "S+h", "P", "Choice", "Choice-P", "95% CI", "Below P percent"],
          [[r["ds"], r["base"], r["phase"], r["condition"], r["n"], *scores(r), r["rule"],
            r["pairs"]["selected-P"]["v"], r["pairs"]["selected-P"]["ci"], 100*r["harm"]] for r in chosen])
    mirrored = read(OUTPUT / "mirror_summary.json")
    mirror_rows = []
    for group, key in [("fl", "fl_original"), ("ffl", "ffl_original"), ("selection-held-out", "ffl_A_selected")]:
        r = wrist["arms"][key]
        sh = "n/a" if group == "selection-held-out" else next(v for v in mirrored if v["setting"] == group)["means"][2]
        bootstrap = "seed_20261202" if group == "selection-held-out" else "seed_20261109"
        mirror_rows.append([group, r["right"]["G"]["mean"], r["mirror"]["S"]["mean"],
                            r["mirror"]["G"]["mean"], sh, r["mirror"]["P"]["mean"],
                            r["mirror_P_minus_raw_G"][bootstrap], r["mirror"]["gain"][bootstrap],
                            r["mirror_P_minus_mirror_G"][bootstrap]])
    table(8, "Fixed mirror correction (pooled bootstrap seed 20261109; in-fold selection seed 20261202)",
          ["Group", "Raw G", "Mirror S", "Mirror G", "Mirror S+h", "Mirror P", "Mirror P-raw G [CI]",
           "Mirror P-S [CI]", "Mirror P-G [CI]"], mirror_rows)
    for number, name in [(9, "wrist_sensitivity"), (10, "participant_dist"), (11, "coverage")]:
        (dest / f"table-{number:02}.tex").write_bytes((RESULTS / f"tables/generated_tab_{name}.tex").read_bytes())
    dump(RESULTS / "reproduction/export_manifest.json",
         dict(status="complete", source="computed", tables=11, figures=6, input_files=sorted(INPUTS),
              note="Static algorithm definitions and drawing styles are reused. All numerical results are read from this run."))
    print("Exported eleven tables and plotting inputs from computed results")


if __name__ == "__main__":
    main()
