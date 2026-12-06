"""Aggregate held-out switching outcomes and paired sleep recall after the wrist experiment."""
from pathlib import Path
import json
import numpy as np
from iotj_paths import REPO_ROOT, DATA_ROOT

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def main():
    MAIN_DIR = REPO_ROOT / "results/revision/wrist"
    w = read_json(MAIN_DIR / "wrist_summary.json")
    sig_main = (MAIN_DIR / "DONE").read_text().strip()
    sm = read_json(DATA_ROOT / 'processed/split/PAAWSFL/split_meta.json')
    dev_lower_pct = {}
    for c_idx, cname in enumerate(('left', 'right', 'mirror')):
        vals = []
        for u in sm['eval_users']:
            fold = next(i for i, grp in enumerate(sm['folds']) if u in grp)
            arr = [read_json(MAIN_DIR / 'units' / f'ffl_{sd}_{fold}' / f'{u}_test.json')['A_selected'][c_idx] for sd in range(3)]
            vals.append(sum(x[2] - x[0] for x in arr) / 3.0)
        dev_lower_pct[cname] = 100.0 * sum(1 for v in vals if v < -1e-10) / len(vals)

    # Switching compares two candidates on the same raw right-wrist windows.
    harm = {}
    for arm in ('A', 'B', 'C'):
        differences = []
        for fold, users in enumerate(sm['folds']):
            for user in users:
                by_seed = []
                for seed in range(3):
                    record = read_json(MAIN_DIR / 'units' / f'ffl_{seed}_{fold}' / f'{user}_test.json')
                    assert record['fingerprint'] == sig_main
                    _, prior_corrected, personal = record[f'{arm}_selected'][1]
                    by_seed.append(prior_corrected - personal)
                differences.append(np.mean(by_seed))
        assert len(differences) == len(sm['eval_users']) == 19
        np.testing.assert_allclose(np.mean(differences), w['arms'][f'ffl_{arm}_selected']['raw_G_minus_raw_P']['mean'])
        harm[arm] = sum(value < -1e-10 for value in differences)

    # Compute sleep-specific G-P directly from paired confusion matrices.
    sleep_recall = {}
    source_units = REPO_ROOT / 'results/decomposition/units'
    for group in ('fl', 'ffl'):
        recalls = []
        for seed in range(3):
            with np.load(source_units / f'PA__{group}__{seed}__all.npz') as unit:
                assert list(unit['users']) == list(sm['eval_users'])
                condition = list(unit['names']).index('RightWrist_1')
                cells = list(unit['cells'])
                sleep = list(sm['classes']).index('sleep')
                rows = unit['cf'][:, condition, :, sleep, :]
                assert np.all(rows.sum(axis=-1) > 0)
                by_user = 100 * rows[:, :, sleep] / rows.sum(axis=-1)
                recalls.append(by_user[:, cells.index('G')] - by_user[:, cells.index('P')])
        sleep_recall[group] = float(np.mean(recalls))

    out = dict(dev_lower_pct=dev_lower_pct, harm={k:int(v) for k,v in harm.items()}, sleep_recall=sleep_recall)
    (MAIN_DIR / "wrist_switching.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
