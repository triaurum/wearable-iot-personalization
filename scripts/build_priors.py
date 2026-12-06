"""Derive calibration and candidate-reference priors from this run's client arrays."""
from pathlib import Path
import json
import os
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from iotj_paths import DATA_ROOT


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def client_counts(folder, clients, classes):
    total = np.zeros(classes, dtype=np.int64)
    for client in clients:
        with np.load(folder / "train" / f"{client['cid']}.npz", allow_pickle=True) as unit:
            labels = unit["data"].item()["y"].astype(int)
        if np.any((labels < 0) | (labels >= classes)):
            raise ValueError(f"Invalid training labels for {client['user']}")
        total += np.bincount(labels, minlength=classes)
    return total


def build_record(dataset, base, group, folder, eligible=None):
    meta = read(folder / "clients.json")
    clients = meta["clients"]
    reference = [c for c in clients if c["eval"] and (eligible is None or c["user"] in eligible)]
    k = meta["num_classes"]
    fit = client_counts(folder, clients, k)
    ref = client_counts(folder, reference, k)
    if dataset == "PAAWSFL":
        # The original candidate priors use uncapped adaptation pools.
        ref = np.zeros(k, dtype=np.int64)
        for client in reference:
            with np.load(DATA_ROOT / "processed/split/PAAWSFL" / f"{client['user']}.npz") as split:
                labels = split["yk"][split["part"] == 0].astype(int)
            ref += np.bincount(labels, minlength=k)
    sys.path.insert(0, str(ROOT / "src/iotj/calibration/ccvr"))
    from ccvr import N_VIRT
    virtual = np.floor(N_VIRT * (fit.astype(np.float64) / fit.sum())).astype(np.int64)
    if np.any(virtual <= 0):
        raise ValueError(f"Calibration class has no virtual samples in {dataset}/{base}/{group}")
    return dict(dataset=dataset, base=base, group=group, ccvr_users=len(clients),
                reference_users=len(reference), fitting_counts=fit.tolist(),
                virtual_counts=virtual.tolist(), effective_sampling_prior=(virtual / virtual.sum()).tolist(),
                reference_counts=ref.tolist(), used_prior=((ref + 1) / (ref.sum() + k)).tolist())


def main():
    clients = DATA_ROOT / "clients"
    rows = [build_record("CAPTURE-24", "v3", 0, clients / "TB_C24v2")]
    for fold in range(5):
        rows.append(build_record("CAPTURE-24", "ffy", fold, clients / f"TB_C24v2_mvf{fold}"))
    rows.append(build_record("PAAWSFL", "fl", 0, clients / "TB_PAAWSFL"))
    for fold in range(5):
        rows.append(build_record("PAAWSFL", "ffl", fold, clients / f"TB_PAAWSFL_f{fold}"))
    rows.append(build_record("ExtraSensory", "S", 0, clients / "TB_ESv2"))
    eligible = set(read(DATA_ROOT / "processed/extrasensory_within_block/split/ExtraSensory/split_meta.json")["eval_users"])
    rows.append(build_record("ExtraSensory", "Ssp", 0, clients / "TB_ESsp", eligible=eligible))
    output = ROOT / "results/calibration/reference_priors.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(rows, indent=2, allow_nan=False) + "\n"
    # Preserve timestamps on identical reruns for downstream input manifests.
    if not output.exists() or output.read_text(encoding="utf-8") != payload:
        tmp = output.with_suffix(".tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, output)
    print(f"Derived {len(rows)} calibration priors from current client arrays")


if __name__ == "__main__":
    main()
