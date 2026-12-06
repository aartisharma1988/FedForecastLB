# Source: Colab notebook used for every result in the manuscript; this file is that cell unchanged
# except that notebook shell commands (lines starting with "!") are commented out.
# Run in Google Colab, in the order of the file numbers. Results go to /content/drive/MyDrive/FedForecastLB.

# Cell 8 — FedForecastLB pilot (b) v2: registered queue-aware load index, per-task dispatch, rho = 0.9 (v1)
import os, json, numpy as np
from scipy.stats import wilcoxon
from google.colab import drive
drive.mount('/content/drive')
try:
    from numba import njit; HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False

ROOT = '/content/drive/MyDrive/FedForecastLB'; RES = f'{ROOT}/results'
FC, SIM5 = f'{ROOT}/forecasts/cell4_v1', f'{ROOT}/sim/cell5_v1'
SIM8 = f'{ROOT}/sim/cell8_v1'; os.makedirs(SIM8, exist_ok=True)
OUT = f'{RES}/cell8_pilot_b_v2_ecw08_v1.json'
SEEDS = [0, 1, 2]
for s in SEEDS:
    for p in (f'{FC}/s{s}_test_forecasts.npz', f'{SIM5}/s{s}.json'): assert os.path.exists(p), f'missing {p}'
print('sim dir:', SIM8, '| files:', sorted(os.listdir(SIM8)), '| numba:', HAVE_NUMBA)
if not HAVE_NUMBA: print('WARNING: numba missing — this cell will take over an hour; run !pip install numba first')

RHO, S_WORK, U_PEAK, B_CAP, W_FLOOR = 0.9, 60.0, 0.8, 0.95, 0.05      # identical to Cell 5
VARIANTS = ['queue_only', 'reactive_last_hour', 'seasonal_naive_24h', 'fedavg_ft', 'oracle']

def to_bg(y, ymax): return np.clip(U_PEAK * np.maximum(y, 0) / ymax[:, None], 0.0, B_CAP)

def _dispatch(t, work, hour, cap, b_true, b_est, floor):
    K = cap.shape[0]; last = np.zeros(K); lat = np.empty(t.shape[0]); node = np.empty(t.shape[0], np.int64)
    for k in range(t.shape[0]):
        h = hour[k]; best = 1e300; jb = 0
        for j in range(K):
            rate_true = cap[j] * (1.0 - b_true[j, h])
            rem = last[j] - t[k]
            if rem < 0.0: rem = 0.0
            wrem = rem * rate_true                                 # queued work the server reports (work units)
            rate_est = cap[j] * (1.0 - b_est[j, h])
            if rate_est < floor * cap[j]: rate_est = floor * cap[j]
            eta = (wrem + work[k]) / rate_est                      # expected completion time under the estimate
            if eta < best: best = eta; jb = j
        rt = cap[jb] * (1.0 - b_true[jb, h])
        st = t[k] if t[k] > last[jb] else last[jb]
        last[jb] = st + work[k] / rt; lat[k] = last[jb] - t[k]; node[k] = jb
    return lat, node
dispatch = njit(_dispatch) if HAVE_NUMBA else _dispatch

for s in SEEDS:
    part = f'{SIM8}/s{s}.json'
    if os.path.exists(part): print(f'[resume] seed {s} done'); continue
    F = np.load(f'{FC}/s{s}_test_forecasts.npz'); sim5 = json.load(open(f'{SIM5}/s{s}.json'))
    ymax = F['y_train_max']; K, H = F['y_true'].shape
    cap = np.random.default_rng(1000 + s).choice([1.0, 2.0, 4.0], size=K)
    assert np.allclose(cap, sim5['capacities']), 'capacities differ from Cell 5'
    b_true = np.ascontiguousarray(to_bg(F['y_true'], ymax), dtype=np.float64)
    est = {'queue_only': np.zeros_like(b_true), 'reactive_last_hour': to_bg(F['last_value'], ymax),
           'seasonal_naive_24h': to_bg(F['seasonal_naive_24h'], ymax), 'fedavg_ft': to_bg(F['fedavg_ft'], ymax),
           'oracle': b_true}
    spare_true = cap[:, None] * (1 - b_true); lam_work = RHO * spare_true.sum(0)
    rng = np.random.default_rng(2000 + s)                                         # same stream as Cell 5
    n_h = rng.poisson(lam_work / S_WORK * 3600); starts = np.concatenate([[0], np.cumsum(n_h)])
    hour = np.repeat(np.arange(H), n_h).astype(np.int64)
    t = np.concatenate([h * 3600 + np.sort(rng.uniform(0, 3600, n)) for h, n in enumerate(n_h)])
    work = rng.exponential(S_WORK, t.shape[0]); _ = rng.uniform(0, 1, t.shape[0])
    assert t.shape[0] == sim5['n_tasks'], f'task stream differs from Cell 5 ({t.shape[0]} vs {sim5["n_tasks"]})'
    res = {'n_tasks': int(t.shape[0]), 'capacities': cap.tolist()}
    print(f'seed {s}: {t.shape[0]:,} tasks (matches Cell 5)')
    for v in VARIANTS:
        b_est = np.ascontiguousarray(est[v], dtype=np.float64)
        lat, node = dispatch(t, work, hour, cap, b_true, b_est, W_FLOOR)
        per_hour_p95 = [float(np.percentile(lat[starts[h]:starts[h + 1]], 95)) if n_h[h] else float('nan') for h in range(H)]
        res[v] = {'p50': float(np.percentile(lat, 50)), 'p95': float(np.percentile(lat, 95)),
                  'p99': float(np.percentile(lat, 99)), 'mean': float(lat.mean()), 'per_hour_p95': per_hour_p95}
        print(f'   {v:20s} p95 {res[v]["p95"]:9.1f} s  p99 {res[v]["p99"]:9.1f} s  mean {res[v]["mean"]:8.1f} s')
    json.dump(res, open(part, 'w')); print(f'   saved -> {part}')

# ---- summary and pilot (b) v2, rule unchanged
R = {s: json.load(open(f'{SIM8}/s{s}.json')) for s in SEEDS}
summary = {'rho': RHO, 'design': 'per-task queue-aware load index (registered)'}
print(f'\n{"variant":20s} {"p95 s (mean±SD, 3 seeds)":28s} {"p99 s":12s} {"mean s"}')
for v in VARIANTS:
    p95 = np.array([R[s][v]['p95'] for s in SEEDS])
    summary[v] = {'p95_per_seed': p95.tolist(), 'p99': float(np.mean([R[s][v]['p99'] for s in SEEDS])),
                  'mean': float(np.mean([R[s][v]['mean'] for s in SEEDS]))}
    print(f'{v:20s} {p95.mean():9.1f} ± {p95.std(ddof=1):7.1f}{"":9s} {summary[v]["p99"]:9.1f}   {summary[v]["mean"]:8.1f}')

def check(a, b):
    pa, pb = np.array(summary[a]['p95_per_seed']), np.array(summary[b]['p95_per_seed'])
    return float((pa - pb).mean()), float(pb.std(ddof=1))
g_o, sd_o = check('reactive_last_hour', 'oracle')
g_b, sd_b = check('reactive_last_hour', 'fedavg_ft')
g_q, sd_q = check('queue_only', 'fedavg_ft')
print(f'\nKill check: oracle p95 gain over reactive = {g_o:.1f} s (seed SD {sd_o:.1f}) ->', 'oracle helps' if g_o > sd_o else 'ORACLE DOES NOT HELP')
print(f'H2 preview: FedAvg+FT p95 gain over queue-only = {g_q:.1f} s (seed SD {sd_q:.1f})')
print(f'Pilot (b) v2: FedAvg+FT p95 gain over reactive = {g_b:.1f} s; seed SD of FedAvg+FT p95 = {sd_b:.1f}')
for s in SEEDS:
    a = np.array(R[s]['reactive_last_hour']['per_hour_p95']); b = np.array(R[s]['fedavg_ft']['per_hour_p95'])
    ok = ~(np.isnan(a) | np.isnan(b))
    print(f'   seed {s}: per-hour p95 paired Wilcoxon p = {wilcoxon(a[ok], b[ok]).pvalue:.2e}; hours FedAvg+FT better: {int((b[ok] < a[ok]).sum())}/{int(ok.sum())}')
summary['pilot_b_v2'] = {'gain': g_b, 'seed_sd': sd_b, 'pass': bool(g_b > sd_b), 'oracle_gain': g_o, 'gain_over_queue_only': g_q}
print('PILOT (b) v2:', 'PASS' if g_b > sd_b else 'FAIL')
json.dump(summary, open(OUT, 'w'), indent=2); print('Saved ->', OUT)
