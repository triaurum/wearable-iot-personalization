"""Run the study in dependency order, from downloaded recordings to computed figures."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("preprocess", "main-training", "main-features", "candidates", "priors",
          "deployment", "paired-controls", "table-vi", "revision", "export")


def build_plan(workers=8):
    steps = []
    def cli(stage, *args):
        steps.append(dict(stage=stage, script="run.py", arguments=list(map(str, args)), environment={}))
    def unit(stage, folder, script, *args, env=None):
        steps.append(dict(stage=stage, script=f"src/iotj/{folder}/{script}",
                          arguments=list(map(str, args)), environment=env or {}))
    def script(stage, name, *args, env=None):
        steps.append(dict(stage=stage, script=f"scripts/{name}",
                          arguments=list(map(str, args)), environment=env or {}))
    cli("preprocess", "preprocess", "--dataset", "all", "--workers", workers)
    for cohort in ("participating", "unseen"):
        cli("main-training", "train", "--dataset", "all", "--cohort", cohort)
        cli("main-features", "features", "--dataset", "all", "--cohort", cohort)
    cli("candidates", "evaluate", "--analysis", "candidates", "--workers", workers)
    script("priors", "build_priors.py")
    cli("deployment", "evaluate", "--analysis", "deployment", "--workers", workers)
    for analysis in ("mirror", "time-gap", "controls"):
        cli("paired-controls", "evaluate", "--analysis", analysis, "--workers", workers)
    # The following models extend the main CAPTURE-24 protocol for Table VI.
    for seed in range(3):
        unit("table-vi", "baselines", "train_central.py", seed)
        for fold in range(5):
            unit("table-vi", "personalization", "y_train.py", seed, fold)
        for model in ("bn", "lg", "ra"):
            unit("table-vi", "personalization", f"{model}_unit.py", seed)
        for algo, lr in (("FedBABU", .05), ("FedPer", .05), ("Local", .05), ("FedRep", .01)):
            unit("table-vi", "candidates", "bl_unit.py", algo, "CAPTURE-24", seed, lr)
    for phase in ("A", "B"):
        unit("table-vi", "model_selection", "sel_worker.py", "--phase", phase,
             "--bases", "v3", "central", "--seeds", 0, 1, 2)
        if phase == "A":
            for base in ("v3", "central"):
                for seed in range(3):
                    unit("table-vi", "model_selection", "select_cfg.py", base, seed)
    for phase in ("A", "B"):
        unit("table-vi", "knn", "knn_worker.py", "--phase", phase,
             "--bases", "v3", "central", "--seeds", 0, 1, 2)
        if phase == "A":
            for base in ("v3", "central"):
                for seed in range(3):
                    unit("table-vi", "knn", "select_knn.py", base, seed)
    unit("table-vi", "personalization", "f_cache.py", env={"F_BASES": "central", "F_SEEDS": "0,1,2"})
    unit("table-vi", "personalization", "fy_cache.py", "y", "--seeds", "0,1,2")
    unit("table-vi", "personalization", "ra_cache.py", "ra", "--bases", "ra_v3", "--seeds", 0, 1, 2)
    for method in ("bn", "lg"):
        unit("table-vi", "personalization", f"{method}_worker.py")
    unit("table-vi", "candidates", "bl_worker.py", "FedBABU,FedPer,Local,FedRep_lr0.01", "CAPTURE-24")
    unit("table-vi", "candidates", "b0_cache.py", "babu", "--datasets", "CAPTURE-24", "--bases", "babu")
    for base in ("central", "y", "ra_v3", "babu"):
        for seed in range(3):
            unit("table-vi", "candidates", "a1_main.py", "only", "CAPTURE-24", base, seed, workers)
    # Ditto/FedRoD/FedALA and uncalibrated FedAvg outputs share the revision preparation.
    cli("table-vi", "revision", "prepare")
    script("table-vi", "export_table_vi.py", "--workers", workers)
    for analysis in ("mirror-axes", "wrist", "fedala", "forward", "wrist-switching"):
        cli("revision", "revision", analysis)
    cli("export", "export")
    script("export", "export_reproduction.py", "--prepare")
    script("export", "revision_tables.py", env={"IOTJ_REVISION_DATA": str(ROOT / "results/reproduction/data/revision")})
    script("export", "export_reproduction.py")
    cli("export", "figures", "--source", "computed")
    return sorted(steps, key=lambda step: STAGES.index(step["stage"]))


def write_status(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="show all commands without reading datasets")
    parser.add_argument("--from-stage", choices=STAGES, default=STAGES[0])
    parser.add_argument("--to-stage", choices=STAGES, default=STAGES[-1])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    if args.workers < 1 or STAGES.index(args.from_stage) > STAGES.index(args.to_stage):
        parser.error("Provide a positive worker count and an ordered stage range")
    steps = [s for s in build_plan(args.workers)
             if STAGES.index(args.from_stage) <= STAGES.index(s["stage"]) <= STAGES.index(args.to_stage)]
    for step in steps:
        if not (ROOT / step["script"]).is_file():
            raise FileNotFoundError(step["script"])
    if args.plan:
        print(json.dumps(steps, indent=2))
        return
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ROOT / "src"), env.get("PYTHONPATH", "")])
    status = ROOT / "results/reproduction/status.json"
    state = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), complete=False,
                 full_run=args.from_stage == STAGES[0] and args.to_stage == STAGES[-1],
                 steps=[dict(**s, state="waiting") for s in steps])
    for index, step in enumerate(steps):
        record = state["steps"][index]
        record["state"] = "running"
        write_status(status, state)
        command = [sys.executable, "-X", "utf8", str(ROOT / step["script"]), *step["arguments"]]
        print(f"[{index+1}/{len(steps)}] {step['stage']} {' '.join(command[3:])}", flush=True)
        result = subprocess.run(command, cwd=(ROOT / step["script"]).parent,
                                env={**env, **step["environment"]})
        record["exit_code"] = result.returncode
        record["state"] = "done" if result.returncode == 0 else "failed"
        write_status(status, state)
        if result.returncode:
            raise SystemExit(result.returncode)
    state["complete"] = True
    write_status(status, state)


if __name__ == "__main__":
    main()
