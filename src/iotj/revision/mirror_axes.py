"""Compare identity and three axis flips on synchronized PAAWS wrist windows."""
import csv
import json
from pathlib import Path

import numpy as np
from iotj_paths import REPO_ROOT, DATA_ROOT


def scores(unified, user):
    with np.load(unified / f"{user}.npz") as recording:
        paired = recording["ok"][:, 0].astype(bool)
        left = recording["X"][paired].mean(axis=1).astype(np.float64)
    right = np.load(unified / "targets" / f"{user}_RightWrist.npy", mmap_mode="r")
    right = right[paired].mean(axis=1).astype(np.float64)
    denom = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1) + 1e-12
    signs = np.array([[1, 1, 1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]])
    return np.array([((left * d * right).sum(axis=1) / denom).mean() for d in signs])


def main():
    split = json.loads((DATA_ROOT / "processed/split/PAAWSFL/split_meta.json").read_text(encoding="utf-8"))
    users, folds = split["eval_users"], split["folds"]
    assert sorted(u for fold in folds for u in fold) == sorted(users)
    per_user = {u: scores(DATA_ROOT / "processed/unified/PAAWSFL", u) for u in users}
    groups = [("all_users", "", users)]
    groups.extend(("training_clients", i, [u for u in users if u not in fold]) for i, fold in enumerate(folds))
    output = REPO_ROOT / "results/revision/mirror_axis_cosines.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        table = csv.writer(handle)
        table.writerow(["scope", "held_out_fold", "n_users", "identity", "x_flip", "y_flip", "z_flip"])
        for scope, fold, group in groups:
            means = np.mean([per_user[u] for u in group], axis=0)
            table.writerow([scope, fold, len(group), *(f"{score:.8f}" for score in means)])
    print(output)


if __name__ == "__main__":
    main()
