from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import ctypes
import json
import os
import platform
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
HERE = _REPO / 'results/candidates/edge'
RES = _REPO / 'results/candidates/edge/results'
INFO = json.loads((_REPO / 'results/candidates/edge/model_info.json').read_text(encoding='utf-8')) if (_REPO / 'results/candidates/edge/model_info.json').exists() else {}
N1 = 1000
N64 = 1000
SKIP = 20
N_ADJ = 20000
N_REG = 20
N_PACED, PACE = (60, 10.0)
N_ENR = 600
BS = 64
EPOCHS = (1, 10, 30)
LR = 0.05
RAND_SEED = 20261104

def unit_list():
    u = [f'check_{m}' for m in INFO] + [f'adjust_{m}' for m in INFO]
    u += [f'infer1_{m}_t{t}' for m in INFO for t in (4, 1)]
    u += [f'reg_{m}_t{t}' for m in INFO for t in (4, 1)]
    u += ['paced_C24_t1']
    u += [f'infer64_{m}_t4' for m in INFO] + [f'infer64_{m}_t1' for m in INFO]
    return u

def unit_threads(key):
    return int(key.rsplit('_t', 1)[1]) if '_t' in key else 1

def unit_total(key):
    kind = key.split('_')[0]
    return dict(check=1, adjust=2, infer1=N1, infer64=N64, reg=N_REG * (2 + len(EPOCHS)), paced=N_PACED)[kind]

def atomic_json(path, obj):
    tmp = Path(str(path) + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding='utf-8')
    os.replace(tmp, path)

def read_text(path, default=''):
    try:
        return Path(path).read_text()
    except OSError:
        return default

def proc_status():
    out = {}
    for line in read_text('/proc/self/status').splitlines():
        if line.startswith(('VmRSS', 'VmHWM')):
            out[line.split(':')[0]] = int(line.split()[1]) / 1024
    return out

def temp_c():
    return int(read_text('/sys/class/thermal/thermal_zone0/temp', '0')) / 1000

def freq_mhz():
    return int(read_text('/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq', '0')) / 1000

def throttled():
    try:
        return subprocess.run(['vcgencmd', 'get_throttled'], capture_output=True, text=True, timeout=10).stdout.strip().split('=')[-1]
    except (OSError, subprocess.SubprocessError):
        return 'unknown'

def stats(ts):
    s = sorted(ts)
    return dict(n=len(ts), median=statistics.median(ts), mean=statistics.fmean(ts), p05=s[int(0.05 * len(s))], p95=s[min(int(0.95 * len(s)), len(s) - 1)], max=s[-1], min=s[0])

def progress(key, done, total):
    atomic_json(_REPO / 'results/candidates/edge/results/progress.json', dict(key=key, done=done, total=total, time=time.strftime('%Y-%m-%d %H:%M:%S')))

def timed(key, tag, fn, n, skip=SKIP, pace=0.0, base=0, total=None):
    part = RES / f'{key}.{tag}.partial.json'
    ts = json.loads(part.read_text())['ms'] if part.exists() else []
    warm = []
    for _ in range(skip):
        t0 = time.perf_counter()
        fn()
        warm.append((time.perf_counter() - t0) * 1000)
    last = time.time()
    next_tick = time.time()
    total = total or n
    while len(ts) < n:
        if pace:
            time.sleep(max(0.0, next_tick - time.time()))
            next_tick += pace
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
        if time.time() - last > 30 or pace:
            atomic_json(part, dict(ms=ts))
            progress(key, base + len(ts), total)
            last = time.time()
    atomic_json(part, dict(ms=ts))
    progress(key, base + len(ts), total)
    return (ts, warm)

def session(model, threads):
    t0 = time.perf_counter()
    import onnxruntime as ort
    t_import = time.perf_counter() - t0
    mem_import = proc_status()
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    t0 = time.perf_counter()
    s = ort.InferenceSession(str(HERE / INFO[model]['onnx']), so, providers=['CPUExecutionProvider'])
    t_load = time.perf_counter() - t0
    extra = dict(ort=ort.__version__, import_s=t_import, load_s=t_load, mem_after_import=mem_import, mem_after_load=proc_status(), providers=s.get_providers())
    return (s, extra)

def train_linear(F, y, W0, b0, off, seed, lr, epochs, np):
    W, b = (W0.copy(), b0.copy())
    rng = np.random.default_rng(int(seed))
    n = len(F)
    rows = np.arange(BS)
    for _ in range(epochs):
        perm = rng.permutation(n)
        for k in range(n // BS):
            i = perm[k * BS:(k + 1) * BS]
            Fb = F[i]
            z = Fb @ W.T + b + off[i]
            z = z - z.max(1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(1, keepdims=True)
            p[rows, y[i]] -= 1.0
            W -= lr * (p.T @ Fb) / BS
            b -= lr * p.mean(0)
    return (W, b)

def run_unit(key):
    ctypes.CDLL('libc.so.6').prctl(1, signal.SIGKILL)
    threads = unit_threads(key)
    parts = key.split('_')
    kind, model = (parts[0], parts[1])
    m = INFO[model]
    mem_start = proc_status()
    import numpy as np
    r = dict(key=key, kind=kind, model=model, threads=threads, started=time.strftime('%Y-%m-%d %H:%M:%S'), temp_start=temp_c(), freq_start=freq_mhz(), throttled_start=throttled(), numpy=np.__version__, mem_start=mem_start, mem_after_numpy=proc_status())
    rng = np.random.default_rng(RAND_SEED)
    L, K, DIM = (m['L'], m['K'], m['dim'])
    if kind == 'check':
        s, extra = session(model, threads)
        r.update(extra)
        z = np.load(HERE / f'check_{model}.npz')
        zz, ff = s.run(None, {'x': z['x']})
        r['max_abs_diff_z'] = float(np.abs(zz - z['z']).max())
        r['max_abs_diff_f'] = float(np.abs(ff - z['f']).max())
        r['same_argmax'] = bool((zz.argmax(1) == z['z'].argmax(1)).all())
        progress(key, 1, 1)
        if r['max_abs_diff_z'] > 0.001 or not r['same_argmax']:
            raise ValueError(f'ONNX and PyTorch outputs differ: {r}')
    elif kind == 'adjust':
        A = rng.standard_normal((24, K)).astype(np.float32)
        Wh = rng.standard_normal((K, DIM)).astype(np.float32)
        bh = rng.standard_normal(K).astype(np.float32)
        z = rng.standard_normal((1, K)).astype(np.float32)
        f = rng.standard_normal((1, DIM)).astype(np.float32)
        t = 1447000000.0

        def clock():
            return int((z + A[int(t // 3600) % 24]).argmax(1)[0])

        def clock_h():
            return int((z + A[int(t // 3600) % 24] + f @ Wh.T + bh).argmax(1)[0])
        a, _ = timed(key, 'clock', clock, N_ADJ, skip=200, base=0, total=2 * N_ADJ)
        b, _ = timed(key, 'clock_h', clock_h, N_ADJ, skip=200, base=N_ADJ, total=2 * N_ADJ)
        r['clock_us'] = {k: v * 1000 for k, v in stats(a).items() if k != 'n'}
        r['clock_h_us'] = {k: v * 1000 for k, v in stats(b).items() if k != 'n'}
        r['table_bytes'] = int(A.nbytes)
        r['h_bytes'] = int(Wh.nbytes + bh.nbytes)
        r['h_params'] = int(Wh.size + bh.size)
    elif kind in ('infer1', 'infer64', 'paced'):
        s, extra = session(model, threads)
        r.update(extra)
        n_batch = 64 if kind == 'infer64' else 1
        x = rng.standard_normal((n_batch, 3, 1, L)).astype(np.float32)

        def fn():
            return s.run(None, {'x': x})
        if kind == 'paced':
            ts, warm = timed(key, 'ms', fn, N_PACED, skip=0, pace=PACE)
        else:
            ts, warm = timed(key, 'ms', fn, N1 if kind == 'infer1' else N64)
        r['ms'] = stats(ts)
        r['warm_first_ms'] = warm[0] if warm else None
        r['raw_ms'] = ts
    elif kind == 'reg':
        s, extra = session(model, threads)
        r.update(extra)
        X = rng.standard_normal((N_ENR, 3, 1, L)).astype(np.float32)
        y = rng.integers(0, K, N_ENR)
        hh = rng.integers(0, 24, N_ENR)
        A = rng.standard_normal((24, K)).astype(np.float32)
        out = {}

        def feat():
            zs, fs = ([], [])
            for i in range(0, N_ENR, BS):
                a, b = s.run(None, {'x': X[i:i + BS]})
                zs.append(a)
                fs.append(b)
            out['z'], out['f'] = (np.concatenate(zs), np.concatenate(fs))
        tot = N_REG * (2 + len(EPOCHS))
        ts, _ = timed(key, 'feat', feat, N_REG, skip=1, base=0, total=tot)
        r['feat_600_ms'] = stats(ts)
        F = out['f'].astype(np.float32)

        def offset():
            out['off'] = out['z'] + A[hh]
        ts, _ = timed(key, 'off', offset, N_REG, skip=1, base=N_REG, total=tot)
        r['offset_ms'] = stats(ts)
        W0, b0 = (np.zeros((K, DIM), np.float32), np.zeros(K, np.float32))
        done = 2 * N_REG
        for e in EPOCHS:
            ts, _ = timed(key, f'h{e}', lambda: train_linear(F, y, W0, b0, out['off'], RAND_SEED, LR, e, np), N_REG, skip=1, base=done, total=tot)
            r[f'train_h_{e}ep_ms'] = stats(ts)
            done += N_REG
        r['n_enr'] = N_ENR
    r.update(finished=time.strftime('%Y-%m-%d %H:%M:%S'), temp_end=temp_c(), freq_end=freq_mhz(), throttled_end=throttled(), mem_end=proc_status())
    atomic_json(RES / f'{key}.json', r)
    for p in RES.glob(f'{key}.*.partial.json'):
        p.unlink()
    print(key, {k: v for k, v in r.items() if k != 'raw_ms'}, flush=True)

def sampler(stop):

    def cpu_times():
        v = [int(x) for x in read_text('/proc/stat').splitlines()[0].split()[1:9]]
        return (v[3] + v[4], sum(v))
    path = _REPO / 'results/candidates/edge/results/sys_log.csv'
    new = not path.exists()
    with open(path, 'a', encoding='utf-8') as f:
        if new:
            f.write('time,temp_c,freq_mhz,cpu_pct,load1\n')
        i0, t0 = cpu_times()
        while not stop.wait(10):
            i1, t1 = cpu_times()
            cpu = 100 * (1 - (i1 - i0) / max(t1 - t0, 1))
            i0, t0 = (i1, t1)
            f.write(f"{time.strftime('%H:%M:%S')},{temp_c():.1f},{freq_mhz():.0f},{cpu:.1f},{read_text('/proc/loadavg').split()[0]}\n")
            f.flush()

def write_status(units, stage):
    atomic_json(_REPO / 'results/candidates/edge/results/status.json', dict(stage=stage, units=units, time=time.strftime('%Y-%m-%d %H:%M:%S')))

def run_all():
    RES.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    threading.Thread(target=sampler, args=(stop,), daemon=True).start()
    atomic_json(_REPO / 'results/candidates/edge/results/system.json', dict(machine=platform.machine(), platform=platform.platform(), python=platform.python_version(), cpu_count=os.cpu_count(), model=read_text('/proc/device-tree/model').strip('\x00 \n'), governor=read_text('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor').strip(), n1=N1, n64=N64, n_enr=N_ENR, epochs=list(EPOCHS)))
    units = unit_list()
    state = {k: 'done' if (RES / f'{k}.json').exists() else 'wait' for k in units}
    failed_try = {k: 0 for k in units}
    for key in units:
        while state[key] != 'done' and failed_try[key] < 3:
            state[key] = 'run'
            write_status(state, f'Running {key}')
            env = dict(os.environ, OMP_NUM_THREADS=str(unit_threads(key)), OPENBLAS_NUM_THREADS=str(unit_threads(key)))
            with open(RES / f'{key}.log', 'a', encoding='utf-8') as lf:
                rc = subprocess.run([sys.executable, '-u', str(_REPO / 'src/iotj/candidates/edge/pi_bench.py'), 'unit', key], env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=str(HERE)).returncode
            if rc == 0 and (RES / f'{key}.json').exists():
                state[key] = 'done'
            else:
                failed_try[key] += 1
                state[key] = 'fail'
                write_status(state, f'{key} failed {failed_try[key]} times, return code {rc}')
                time.sleep(10)
    bad = [k for k in units if state[k] != 'done']
    write_status(state, 'Failed units: ' + ', '.join(bad) if bad else 'Completed')
    (_REPO / 'results/candidates/edge/results/DONE').write_text(time.strftime('%Y-%m-%d %H:%M:%S') + (' failed ' + ' '.join(bad) if bad else ''))
    stop.set()

def probe():
    import numpy as np
    for model, m in INFO.items():
        for t in (4, 1):
            s, _ = session(model, t)
            for n, reps in ((1, 20), (64, 3)):
                x = np.random.default_rng(0).standard_normal((n, 3, 1, m['L'])).astype(np.float32)
                ts = []
                for _ in range(reps):
                    t0 = time.perf_counter()
                    s.run(None, {'x': x})
                    ts.append((time.perf_counter() - t0) * 1000)
                print(f'{model} threads{t} batch{n}: median {statistics.median(ts):.1f} ms, total {reps} runs; temp {temp_c():.1f}', flush=True)
if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'run':
        run_all()
    elif cmd == 'unit':
        RES.mkdir(parents=True, exist_ok=True)
        run_unit(sys.argv[2])
    elif cmd == 'probe':
        probe()
    else:
        print(__doc__)
