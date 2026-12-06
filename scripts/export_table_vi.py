"""Compute Table VI(a,b) from a completed run's metrics and window predictions."""
from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2)
ROTATIONS = ("x60", "y60", "z60")
METHODS = (
    ("head", "Head-only FT (main; own global $= S$)"),
    ("knn", "kNN-Per (own global $= S$)"),
    ("full", "Full FT"),
    ("babu_head", "FedBABU, head FT"),
    ("babu_full", "FedBABU, full FT"),
    ("Ditto", "Ditto"),
    ("FedBN", "FedBN"),
    ("FedROD", "FedRoD"),
    ("FedALA", "FedALA"),
    ("FedPer", "FedPer"),
    ("FedRep", "FedRep (lr 0.01)"),
    ("LG", "LG-FedAvg"),
    ("Local", "Local only"),
)
GLOBALS = (
    ("v3", "Federated + BN merge + CCVR ($S$, main)"),
    ("Sa", "FedAvg only ($S_a$)"),
    ("ra_v3", "Federated, rotation-augmented"),
    ("central", "Centralized reference ($S_c$)"),
    ("ffy", "Federated, federation-held-out users"),
    ("y", "Centralized, federation-held-out users"),
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def require(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing computed input: {path}")
    return path


def finite(values, label):
    values = np.asarray(values, dtype=float)
    if not values.size or not np.isfinite(values).all():
        raise ValueError(f"Empty or non-finite metrics: {label}")
    return values


def user_order(actual, expected, label):
    actual = [str(user) for user in actual]
    if len(actual) != len(set(actual)) or set(actual) != set(expected):
        raise ValueError(f"Participant set differs from the paired reference: {label}")
    lookup = {user: i for i, user in enumerate(actual)}
    return [lookup[user] for user in expected]


def read_a1(results, base, seed, expected):
    path = results / "candidates/results/a1" / f"CAPTURE-24__{base}__{seed}"
    info = read_json(require(path.with_suffix(".json")))
    with np.load(require(path.with_suffix(".npz")), allow_pickle=False) as unit:
        order = user_order(unit["users"], expected, str(path))
        before = finite(unit["orig__m"][order, :, 0, 0], str(path))
        after = finite(unit["rot60__m"][order, :, 0, 0], str(path))
    if before.shape != after.shape or before.shape != (len(expected), len(info["cells"])):
        raise ValueError(f"Unexpected metric-array dimensions: {path}")
    return before, after, info["cells"]


def method_path(data, method, seed, setting=None):
    derived = data / "derived"
    suffix = Path(f"fed{seed}") / "CAPTURE-24"
    if method in ("Ditto", "FedROD", "FedALA"):
        return derived / "infer" / method / suffix, "pers"
    if method in ("FedBN", "LG"):
        return derived / "main" / ("bn" if method == "FedBN" else "lg") / "infer" / suffix, "pers"
    if method == "full":
        return derived / "sel/infer/v3" / suffix, "full"
    if method == "knn":
        return derived / "knn/infer/v3" / suffix, "knn"
    if method == "babu_full":
        return derived / "final/infer/FedBABU" / suffix, f"z_{setting[0]}_{setting[1]}"
    algorithm = "FedRep_lr0.01" if method == "FedRep" else method
    return derived / "final/infer" / algorithm / suffix, "pers"


def accuracy(logits, labels, label):
    logits = finite(logits, label)
    if labels.ndim != 1 or logits.ndim != 2 or len(labels) != len(logits):
        raise ValueError(f"Window-label and prediction dimensions differ: {label}")
    if not np.issubdtype(labels.dtype, np.integer) or np.any(labels < 0) or np.any(labels >= logits.shape[1]):
        raise ValueError(f"Invalid class indices: {label}")
    return 100.0 * float(np.mean(logits.argmax(axis=1) == labels))


def select_babu(data, seed, users, workers, settings=None):
    """Use only enrollment labels to select the published full-FT grid."""
    folder = data / "derived/final/infer/FedBABU" / f"fed{seed}/CAPTURE-24"
    settings = settings or [(ep, lr) for ep in (1, 3, 10) for lr in (0.001, 0.005, 0.02)]

    def enrollment(user):
        path = require(folder / f"{user}.npz")
        with np.load(path, allow_pickle=False) as unit:
            labels = unit["y__enr"]
            return [accuracy(unit[f"z_{ep}_{lr}__enr__identity"], labels, str(path)) for ep, lr in settings]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        means = finite(list(pool.map(enrollment, users)), "FedBABU enrollment grid").mean(axis=0)
    # This is the original experiment's mean-accuracy, epoch, then learning-rate tie break.
    best = min(range(len(settings)), key=lambda i: (-round(float(means[i]), 10), *settings[i]))
    return settings[best], [{"epochs": ep, "learning_rate": lr, "selection_accuracy": float(mean)}
                            for (ep, lr), mean in zip(settings, means)]


def logits_metrics(data, method, seed, users, workers, setting=None):
    folder, prefix = method_path(data, method, seed, setting)
    canonical = data / "derived/infer/fedavg" / f"fed{seed}/CAPTURE-24"

    def person(user):
        path = require(folder / f"{user}.npz")
        with np.load(path, allow_pickle=False) as unit, np.load(require(canonical / f"{user}.npz"), allow_pickle=False) as reference:
            labels, times = unit["y__sc_src"], unit["t__sc_src"]
            if not np.array_equal(labels, reference["y__sc_src"]) or not np.array_equal(times, reference["t__sc_src"]):
                raise ValueError(f"Scoring windows differ from the common global model: {path}")
            before = accuracy(unit[f"{prefix}__sc_src__identity"], labels, str(path))
            after = np.mean([accuracy(unit[f"{prefix}__sc_src__{axis}"], labels, str(path)) for axis in ROTATIONS])
        return before, float(after)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        scores = finite(list(pool.map(person, users)), method)
    return scores[:, 0], scores[:, 1]


def bootstrap_interval(values, seed):
    values = finite(values, "paired bootstrap")
    draws = np.random.default_rng(seed).integers(len(values), size=(2000, len(values)))
    return np.percentile(values[draws].mean(axis=1), [2.5, 97.5]).tolist()


def summarize(rows, fields):
    return {name: {"mean": float(np.mean([row[name] for row in rows])),
                   "seed_min": float(min(row[name] for row in rows)),
                   "seed_max": float(max(row[name] for row in rows))} for name in fields}


def number(value, signed=False):
    rounded = round(float(value), 1)
    if rounded == 0:
        return "0.0"
    text = f"{rounded:+.1f}" if signed else f"{rounded:.1f}"
    return text.replace("-", "$-$")


def triple(stat, signed=True):
    return f"{number(stat['mean'], signed)} [{number(stat['seed_min'], signed)}, {number(stat['seed_max'], signed)}]"


def write_outputs(output, payload):
    output.mkdir(parents=True, exist_ok=True)
    methods = payload["methods"]
    globals_ = payload["globals"]
    panel_a = ["% Functional trial only; not paper estimates." if payload.get("trial") else "% Generated from computed participant metrics and window predictions."]
    panel_b = panel_a.copy()
    for method, label in METHODS:
        stat = methods[method]["summary"]
        panel_a.append(" & ".join([label, number(stat["benefit_before"]["mean"], True),
                                    number(stat["benefit_after"]["mean"], True), triple(stat["decrease"], False)]) + r" \\")
    for base, label in GLOBALS:
        stat = globals_[base]["summary"]
        panel_b.append(" & ".join([label, number(stat["global_before"]["mean"]), triple(stat["benefit_before"]),
                                    triple(stat["benefit_after"])]) + r" \\")
    files = {"summary.json": json.dumps(payload, indent=2, allow_nan=False) + "\n",
             "selection.json": json.dumps(payload["selection"], indent=2, allow_nan=False) + "\n",
             "methods.tex": "\n".join(panel_a) + "\n", "globals.tex": "\n".join(panel_b) + "\n"}
    common_before = np.mean([row["global_before"] for row in methods["head"]["seeds"]])
    common_after = np.mean([row["global_after"] for row in methods["head"]["seeds"]])
    caption = (r"\caption{Functional trial only; these values are not paper estimates. "
               + f"CAPTURE-24: {payload['participants']} participant(s), {len(payload['seeds'])} training seed(s). "
               + r"Accuracy is in percent and differences are in percentage points. Brackets give the range across the listed trial seeds.}") if payload.get('trial') else r"\caption{CAPTURE-24 rotation comparisons from the current run. Accuracy is in percent and differences are in percentage points. Brackets give the range across three training seeds. Each seed averages participants equally after averaging the three rotated accuracies within each participant.}"
    table = [r"\begin{table*}[!tp]", r"\centering\footnotesize", caption,
             "\\textit{(a) Personalization relative to common calibrated $S$ ("
             + number(common_before) + r"\% before and " + number(common_after) + r"\% after rotation)}\par\smallskip",
             r"\begin{tabular}{@{}lrrr@{}}\toprule",
             r"Configuration & Before minus common $S$ & After minus common $S$ & Paired decrease (seed range)\\\midrule",
             *panel_a, r"\bottomrule\end{tabular}",
             r"\par\medskip\textit{(b) Head-only personalization under six global configurations}\par\smallskip",
             r"\begin{tabular}{@{}lrrr@{}}\toprule",
             r"Global configuration & Global accuracy before & Benefit before & Benefit after\\\midrule",
             *panel_b, r"\bottomrule\end{tabular}", r"\end{table*}"]
    files["table-06ab.tex"] = "\n".join(table) + "\n"
    for name, content in files.items():
        temp = output / (name + ".tmp")
        temp.write_text(content, encoding="utf-8")
        os.replace(temp, output / name)
    csv_file = output / "seed_metrics.csv.tmp"
    fields = ["panel", "configuration", "seed", "n", "global_before", "global_after", "benefit_before", "benefit_after", "decrease", "ci_lower", "ci_upper"]
    with csv_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for panel, configurations in (("a", methods), ("b", globals_)):
            for configuration, record in configurations.items():
                for row in record["seeds"]:
                    writer.writerow({"panel": panel, "configuration": configuration, **row})
    os.replace(csv_file, output / "seed_metrics.csv")
    return payload


def export(results, data, output, workers=8, *, trial=False, seeds=None, users=None, babu_settings=None):
    """Fail on incomplete or incompatible results instead of using reference rows."""
    if workers < 1:
        raise ValueError("workers must be positive")
    if not trial and (seeds is not None or users is not None or babu_settings is not None):
        raise ValueError("Custom cohorts, seeds or settings require explicit trial mode")
    if trial and (not seeds or not users):
        raise ValueError("Trial mode requires explicit seeds and users")
    seeds = tuple(seeds) if trial else SEEDS
    if len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("Seeds must be unique nonnegative integers")
    if trial and (len(set(users)) != len(users) or not all(str(user) for user in users)):
        raise ValueError("Trial users must be unique nonempty identifiers")
    if babu_settings is not None and (not babu_settings or any(ep < 1 or not np.isfinite(lr) or lr <= 0 for ep, lr in babu_settings)):
        raise ValueError("Invalid trial FedBABU settings")
    expected_users = list(users) if trial else None
    results, data, output = Path(results), Path(data), Path(output)
    if trial and output.resolve() == (results / "table_vi").resolve():
        raise ValueError("Trial output must differ from the formal results-root/table_vi directory")
    common = {}
    cohort = None
    for seed in seeds:
        path = require(results / "decomposition/units" / f"C24__v3__{seed}__all.npz")
        with np.load(path, allow_pickle=False) as unit:
            users = [str(user) for user in unit["users"]]
            if cohort is None:
                cohort = expected_users or users
            order = user_order(users, cohort, str(path))
            names, cells = list(unit["names"]), list(unit["cells"])
            metrics = finite(unit["m"], str(path))
            if metrics.shape[:3] != (len(users), len(names), len(cells)):
                raise ValueError(f"Unexpected decomposition dimensions: {path}")
            original, rotated = names.index("identity"), names.index("rot60")
            before = metrics[order, original, cells.index("S"), 0]
            after = metrics[order, rotated, cells.index("S"), 0]
            head_before = metrics[order, original, cells.index("P"), 0]
            head_after = metrics[order, rotated, cells.index("P"), 0]
            common[seed] = before, after, head_before, head_after
    if not trial and len(cohort) != 150:
        raise ValueError(f"Table VI requires 150 paired users, found {len(cohort)}")
    methods, selection = {}, {}
    for method, label in METHODS:
        rows = []
        for seed in seeds:
            global_before, global_after, head_before, head_after = common[seed]
            if method == "head":
                before, after = head_before, head_after
            elif method == "babu_head":
                orig, rotated, cells = read_a1(results, "babu", seed, cohort)
                before, after = orig[:, cells.index("P")], rotated[:, cells.index("P")]
            else:
                setting = None
                if method == "babu_full":
                    setting, grid = select_babu(data, seed, cohort, workers, babu_settings)
                    selection[str(seed)] = {"setting": list(setting), "grid": grid, "selection_pool": "enrollment"}
                before, after = logits_metrics(data, method, seed, cohort, workers, setting)
            gain_before, gain_after = before - global_before, after - global_after
            decrease = gain_before - gain_after
            lower, upper = (None, None) if trial else bootstrap_interval(decrease, 52000 + seed)
            rows.append(dict(seed=seed, n=len(cohort), global_before=float(global_before.mean()),
                             global_after=float(global_after.mean()), benefit_before=float(gain_before.mean()),
                             benefit_after=float(gain_after.mean()), decrease=float(decrease.mean()),
                             ci_lower=lower, ci_upper=upper))
        methods[method] = {"label": label, "seeds": rows, "summary": summarize(rows, ("benefit_before", "benefit_after", "decrease"))}
    globals_ = {}
    for base, label in GLOBALS:
        rows = []
        for seed in seeds:
            orig, rotated, cells = read_a1(results, base, seed, cohort)
            s, p = cells.index("S"), cells.index("P")
            before, after = orig[:, p] - orig[:, s], rotated[:, p] - rotated[:, s]
            rows.append(dict(seed=seed, n=len(cohort), global_before=float(orig[:, s].mean()),
                             global_after=float(rotated[:, s].mean()), benefit_before=float(before.mean()),
                             benefit_after=float(after.mean()), decrease=float((before - after).mean())))
        globals_[base] = {"label": label, "seeds": rows, "summary": summarize(rows, ("global_before", "benefit_before", "benefit_after"))}
    payload = {"status": "trial_complete" if trial else "complete", "participants": len(cohort), "seeds": list(seeds),
               "units": "accuracy in percent; differences in percentage points",
               "rotation": "mean of x60, y60, z60 accuracy within each participant",
               "paired_interval": None if trial else {"draws": 2000, "seed": "52000 + training seed", "level": 0.95},
               "methods": methods, "globals": globals_, "selection": selection}
    if trial:
        payload.update(trial=True, purpose="functional trial only; not paper estimates", users=cohort)
    return write_outputs(output, payload)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("IOTJ_DATA_ROOT", str(ROOT / "data"))))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--trial", action="store_true", help="explicit functional trial; never a paper result")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--users", nargs="+")
    parser.add_argument("--babu-settings", nargs="+", metavar="EPOCH:LR", help="trial-only FedBABU enrollment grid")
    args = parser.parse_args(argv)
    output = args.output or args.results_root / ("table_vi_trial" if args.trial else "table_vi")
    try:
        settings = [tuple(value.split(":")) for value in args.babu_settings] if args.babu_settings else None
        settings = [(int(ep), float(lr)) for ep, lr in settings] if settings else None
        export(args.results_root, args.data_root, output, args.workers, trial=args.trial,
               seeds=args.seeds, users=args.users, babu_settings=settings)
    except (FileNotFoundError, ValueError, KeyError) as error:
        parser.exit(1, f"Table VI export incomplete: {error}\n")
    print(f"Computed Table VI(a,b): {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
