from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
from iotj_paths import external_path as _iotj_path, project_path as _iotj_project, interpreter_path as _iotj_python
import json
import os
import re
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
HERE = _REPO / 'src/iotj/paaws'
ZIP = Path(os.environ.get('PAAWSFL_ZIP', _iotj_path('raw/paaws/FreeLiving.zip')))
RAW30 = Path(os.environ.get('PAAWSFL_RAW30', _iotj_path('intermediates/paaws_30hz')))
UNI = Path(os.environ.get('PAAWSFL_UNI', _iotj_path('processed/unified/PAAWSFL')))
SPL = Path(os.environ.get('PAAWSFL_SPL', _iotj_path('processed/split/PAAWSFL')))
POS = ['LeftWrist', 'RightWrist', 'RightWaist', 'RightThigh', 'RightAnkle']
TARGETS = POS[1:]
CLASSES = ['household-chores', 'mixed-activity', 'sitting', 'sleep', 'standing', 'walking']
K = len(CLASSES)
HK, MIX, SIT, SLEEP, STAND, WALK = range(K)
HZ, WIN = (30, 300)

def feature_fed_mask(features, split):
    """Keep the federated mask aligned with any explicitly bounded features."""
    fed = features['fed_tr'] if 'fed_tr' in features else split['fed'][split['part'] == 0]
    if fed.ndim != 1 or fed.dtype.kind != 'b' or len(fed) != len(features['F_tr']):
        raise ValueError('Federated training mask does not match feature rows')
    return fed

WALK_PA = {'Walking', 'Walking_Slow', 'Walking_Fast', 'Walking_Up_Stairs', 'Walking_Down_Stairs'}
SIT_PA = {'Sitting_With_Movement', 'Sitting_Still'}
LIE_PA = {'Lying_With_Movement', 'Lying_Still'}
STAND_PA = {'Standing_With_Movement', 'Standing_Still'}
MIX_PA = {'Puttering_Around', 'Kneeling_With_Movement', 'Kneeling_Still'}
HK_PA = {'Folding_Clothes', 'Putting_Clothes_Away', 'Washing_Hands', 'Brushing_Teeth', 'Brushing/Combing/Tying_Hair', 'Organizing_Shelf/Cabinet', 'Vacuuming', 'Sweeping', 'Dry_Mopping', 'Ironing', 'Watering_Plants', 'Loading/Unloading_Washing_Machine/Dryer', 'Washing_Face', 'Applying_Makeup', 'Flossing_Teeth', 'Blowdrying_Hair', 'Dusting'}
DROP_PA = {'PA_Type_Other', 'PA_Type_Too_Complex', 'Synchronizing_Sensors', 'Cycling_Active_Pedaling_Stationary_Bike', 'Cycling_Active_Pedaling_Regular_Bicycle', 'Doing_Resistance_Training_Other', 'Doing_Resistance_Training_Free_Weights', 'Running_Non-Treadmill', 'Walking_Treadmill', 'Playing_Frisbee'}
HK_HLB = {'Cooking/Prepping_Food', 'Doing_Dishes', 'Doing_Common_Housework', 'Doing_Common_Housework_Light', 'Doing_Laundry', 'Cleaning', 'Dressing/Undressing', 'Grooming/Self_Care'}
MIX_HLB = {'Shopping_Grocery', 'Shopping_Non-Grocery', 'Packing/Unpacking_Something', 'Loading/Unloading_Vehicle', 'Administering_Care_Child/Elder/Other_Adult', 'Playing_With_Children_Light', 'Playing_With_Children_Moderate', 'Playing_With_Pets', 'Bathing_Pet'}
DROP_HLB = {'In_Transit_Driving_Car', 'In_Transit_Passive_Car', 'In_Transit_Passive_Train/Bus/Plane', 'Riding_Elevator_Up', 'Riding_Elevator_Down', 'Riding_Escalator_Up', 'Riding_Escalator_Down', 'Doing_Resistance_Training', 'Playing_Sports/Games', 'Exercising_Gym_Other', 'Doing_Alternative_Exercise/Therapy/Stretching', 'Dancing', 'Exercising_Gym_Stationary_Bicycle', 'Playing_Exergame', 'Exercising_Gym_Treadmill', 'Cycling_Regular_Bicycle', 'Skateboarding/Scootering_Manual', 'Doing_Home_Repair', 'Doing_Home_Repair_Light', 'Gardening', 'Flagged_Special_Circumstances'}
DROP_NOTES = {'Subject_Put_Camera_Down', 'Camera_Was_Blocked/_Not_On', 'Camera_Was_Taken_Off', 'Blanket_Over_Camera', 'Putting_On_Sensors', 'Playing_Spikeball', 'Kicking_Ball_Around', 'Rock_Climbing', 'Swimming', 'Skateboarding'}
KINDS = ['awake', 'lying', 'unavail', 'sleep_video', 'drop']

def _bad(v):
    return isinstance(v, str) and ('Unavailable' in v or 'Indecipherable' in v)

def map_row(posture, pa, hlb, es, note):
    hl = set(str(hlb).split('|')) if isinstance(hlb, str) else set()
    if isinstance(es, str) and es != 'Free_Living' and (not _bad(es)):
        return (-1, 'drop', 'R0 Outside free-living')
    if 'Sleeping' in hl and (str(posture).startswith('Lying') or _bad(posture)):
        return (SLEEP, 'sleep_video', 'R1 Video-annotated sleep')
    if _bad(posture) or _bad(pa) or _bad(hlb) or _bad(es):
        return (-1, 'unavail', 'R2 Unobservable video')
    if isinstance(note, str) and note in DROP_NOTES:
        return (-1, 'drop', 'R3 Obstructed camera or movement')
    if isinstance(posture, str) and posture in ('Posture_Too_Complex', 'Posture_Other') or pa in DROP_PA or 'HLB_Too_Complex' in hl:
        return (-1, 'drop', 'R4 Ambiguous or excluded activity')
    if hl & DROP_HLB:
        return (-1, 'drop', 'R5 Transport or excluded activity')
    if pa in WALK_PA:
        return (WALK, 'awake', 'R6 Walking')
    if hl & HK_HLB or pa in HK_PA:
        if pa in LIE_PA:
            return (-1, 'drop', 'R7b Household chores while lying')
        return (HK, 'awake', 'R7 Household chores')
    if hl & MIX_HLB or pa in MIX_PA:
        if pa in LIE_PA:
            return (-1, 'drop', 'R8b Mixed activity while lying')
        return (MIX, 'awake', 'R8 Mixed activity')
    if pa in SIT_PA:
        return (SIT, 'awake', 'R9 Sitting')
    if pa in LIE_PA:
        return (SIT, 'lying', 'R10 Awake lying mapped to sitting')
    if pa in STAND_PA:
        return (STAND, 'awake', 'R11 Standing')
    return (-1, 'drop', 'R12 Other')

def zf():
    return zipfile.ZipFile(ZIP)

def people():
    with zf() as z:
        names = [i.filename for i in z.infolist()]
    return sorted({n.split('/')[1] for n in names if n.count('/') >= 2 and n.split('/')[1].startswith('DS_')}, key=lambda s: int(s[3:]))

def raw_meta(pid, pos):
    return json.loads((RAW30 / f'{pid}_{pos}.json').read_text(encoding='utf-8'))

def load_raw(pid, pos, mmap=True):
    m = raw_meta(pid, pos)
    Y = np.load(RAW30 / f'{pid}_{pos}.npy', mmap_mode='r' if mmap else None)
    bad = np.unpackbits(np.load(RAW30 / f'{pid}_{pos}.bad.npy'))[:m['n30']].astype(bool)
    return (Y, bad, datetime.fromisoformat(m['start']))

def load_labels(pid):
    with zf() as z:
        lab = pd.read_csv(z.open(f'PAAWS_FreeLiving/{pid}/label/{pid}-Free-label.csv'))
    lab['START_TIME'] = pd.to_datetime(lab['START_TIME'])
    lab['STOP_TIME'] = pd.to_datetime(lab['STOP_TIME'])
    out = [map_row(p, a, h, e, n) for p, a, h, e, n in zip(lab.POSTURE, lab.PA_TYPE, lab.HIGH_LEVEL_BEHAVIOR, lab.EXPERIMENTAL_SITUATION, lab.ADDITIONAL_NOTES)]
    lab['k'] = [o[0] for o in out]
    lab['kind'] = [o[1] for o in out]
    lab['rule'] = [o[2] for o in out]
    return lab

def load_recalls(pid):
    with zf() as z:
        r = pd.read_csv(z.open(f'PAAWS_FreeLiving/{pid}/notes/{pid}-Free-Recalls.csv'))
    r.columns = [c.strip() for c in r.columns]
    r['note_text'] = r.iloc[:, -1].astype(str)
    return r

def _dt(v):
    try:
        return pd.to_datetime(v).to_pydatetime() if isinstance(v, str) and v.strip() else None
    except (ValueError, TypeError):
        return None

def _fix_in_study(t, lo, hi):
    if t is None:
        return (None, False)
    if lo - timedelta(days=1) <= t <= hi + timedelta(days=1):
        return (t, False)
    try:
        s = t.replace(month=t.day, day=t.month)
        if lo - timedelta(days=1) <= s <= hi + timedelta(days=1):
            return (s, True)
    except ValueError:
        pass
    return (None, True)

def sleep_intervals(pid, r=None):
    r = load_recalls(pid) if r is None else r
    sl = r[r.NOTE_TYPE == 'study_length'].iloc[0]
    lo, hi = (_dt(sl.START_TIME), _dt(sl.STOP_TIME))
    inbed = [(_dt(a), _dt(b)) for a, b in zip(r[r.NOTE_TYPE == 'self_report_in_bed'].START_TIME, r[r.NOTE_TYPE == 'self_report_in_bed'].STOP_TIME)]
    psg = [(_dt(a), _dt(b)) for a, b in zip(r[r.NOTE_TYPE == 'PSG_report_sleep'].START_TIME, r[r.NOTE_TYPE == 'PSG_report_sleep'].STOP_TIME)]
    out, log = ([], [])
    for a, b in zip(r[r.NOTE_TYPE == 'self_report_sleep'].START_TIME, r[r.NOTE_TYPE == 'self_report_sleep'].STOP_TIME):
        s, e = (_dt(a), _dt(b))
        s, fs = _fix_in_study(s, lo, hi)
        if s is None:
            log.append(f'{a}→{b}: start time outside study interval, excluded')
            continue
        how = 'month/day swapped' if fs else ''
        if e is None:
            cand = [bb for aa, bb in inbed if aa and bb and (aa - timedelta(hours=3) <= s <= bb) and (bb > s)]
            src = 'wake-up time from bed log'
            if not cand:
                cand = [bb for aa, bb in psg if aa and bb and (abs((aa - s).total_seconds()) <= 3 * 3600) and (bb > s)]
                src = 'end time from polysomnography'
            if not cand:
                log.append(f'{a}-> (empty): missing end time and no matching bed or PSG record for the same night, excluded')
                continue
            e = cand[0]
            how += (', ' if how else '') + f'missing end time, using {src}'
        dur = (e - s).total_seconds() / 3600
        if not 0 < dur <= 16:
            for d in (1, -1):
                e2 = e + timedelta(days=d)
                if 0 < (e2 - s).total_seconds() / 3600 <= 16:
                    e = e2
                    how += (', ' if how else '') + f"end date {('plus' if d > 0 else 'minus')} 1 day"
                    break
            else:
                log.append(f'{a}→{b}: duration {dur:.1f} hours, outside 0-16 hours even after date adjustment, excluded')
                continue
        out.append((s, e))
        if how:
            log.append(f'{a}→{b}: {how}, using {s:%m-%d %H:%M}→{e:%m-%d %H:%M}')
    return (out, log)
POS_TEXT = {'Left Wrist': 'LeftWrist', 'Right Wrist': 'RightWrist', 'Right Waist': 'RightWaist', 'Right Thigh': 'RightThigh', 'Right Ankle': 'RightAnkle', 'Thigh sensor': 'RightThigh'}

def nonwear_intervals(pid, r=None):
    r = load_recalls(pid) if r is None else r
    sl = r[r.NOTE_TYPE == 'study_length'].iloc[0]
    lo, hi = (_dt(sl.START_TIME), _dt(sl.STOP_TIME))
    out = {p: [] for p in POS}
    log = []
    sel = r[r.NOTE_TYPE.astype(str).str.startswith('sensor_not_worn') | (r.NOTE_TYPE == 'missing_data')]
    for _, row in sel.iterrows():
        txt = ' '.join((str(row[c]) for c in r.columns if c not in ('START_TIME', 'STOP_TIME')))
        if 'Nox' in txt or str(row.get('SENSOR', '')).strip() == 'PSG':
            continue
        pos = sorted({v for k, v in POS_TEXT.items() if k in txt})
        if not pos:
            if 'Phone' in txt and 'Wrist' not in txt:
                continue
            pos = list(POS)
        s, fs = _fix_in_study(_dt(row.START_TIME), lo, hi)
        e, fe = _fix_in_study(_dt(row.STOP_TIME), lo, hi) if isinstance(row.STOP_TIME, str) else (None, False)
        if s is None:
            log.append(f'{row.NOTE_TYPE} {row.START_TIME}→{row.STOP_TIME}: start time outside study interval, excluded')
            continue
        if e is None:
            if 'battery' in txt.lower() or 'stopped collecting' in txt.lower():
                e = hi
                log.append(f'{row.NOTE_TYPE} {row.START_TIME}→{row.STOP_TIME}: battery depleted / recording stopped, extended to study end {hi:%m-%d %H:%M}')
            else:
                log.append(f'{row.NOTE_TYPE} {row.START_TIME}→{row.STOP_TIME}: missing end time (mostly self-reported shower), excluded; signal-based non-wear intervals recorded separately')
                continue
        elif e < s:
            for add, cap in ((12, 6), (24, 16)):
                e2 = e + timedelta(hours=add)
                if 0 < (e2 - s).total_seconds() / 3600 <= cap:
                    e = e2
                    log.append(f'{row.NOTE_TYPE} {row.START_TIME}→{row.STOP_TIME}: end earlier than start, added {add} hours to end time')
                    break
            else:
                log.append(f'{row.NOTE_TYPE} {row.START_TIME}→{row.STOP_TIME}: end earlier than start, adding 12 or 24 hours still invalid, excluded')
                continue
        if fs or fe:
            log.append(f'{row.NOTE_TYPE} {row.START_TIME}→{row.STOP_TIME}: after month/day swap using {s:%m-%d %H:%M}→{e:%m-%d %H:%M}')
        for p in pos:
            out[p].append((s, min(e, hi)))
    return (out, log)

def to_idx(t, start, n, hz=HZ):
    return int(np.clip(np.floor((t - start).total_seconds() * hz), 0, n))
