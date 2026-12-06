# Source: Colab notebook used for every result in the manuscript; this file is that cell unchanged
# except that notebook shell commands (lines starting with "!") are commented out.
# Run in Google Colab, in the order of the file numbers. Results go to /content/drive/MyDrive/FedForecastLB.

# Cell 10 — FedForecastLB v3 discovery (ECW-08): regime P (hourly open-loop) and regime Q (queue-aware) on Cell 9 forecasts (v1)
import os, json, numpy as np
from scipy.stats import wilcoxon, t as tdist
from google.colab import drive
drive.mount('/content/drive')
from numba import njit

ROOT = '/content/drive/MyDrive/FedForecastLB'; RES = f'{ROOT}/results'
FC9 = f'{ROOT}/forecasts/cell9_v1'; SIM = f'{ROOT}/sim/cell10_v1'; os.makedirs(SIM, exist_ok=True)
OUT = f'{RES}/cell10_discovery_regimes_ecw08_v1.json'
SEEDS = [0, 1, 2]
for s in SEEDS:
    for ln in ('mse', 'pin90'): assert os.path.exists(f'{FC9}/s{s}_{ln}_forecasts.npz'), f'missing s{s}_{ln}'
print('sim dir:', SIM, '| files:', sorted(os.listdir(SIM)))

RHO, S_WORK, U_PEAK, B_CAP, W_FLOOR = 0.9, 60.0, 0.8, 0.95, 0.05          # identical to Cells 5 and 8
VP = ['reactive_last_hour', 'seasonal_naive_24h', 'fedavg_ft_mse', 'fedavg_ft_pin90', 'oracle']
VQ = ['queue_only'] + VP

def to_bg(y, ymax): return np.clip(U_PEAK * np.maximum(y, 0) / ymax[:, None], 0.0, B_CAP)

@njit
def lindley(t, svc, node, K):
    last = np.zeros(K); lat = np.empty(t.shape[0])
    for k in range(t.shape[0]):
        j = node[k]; st = t[k] if t[k] > last[j] else last[j]
        last[j] = st + svc[k]; lat[k] = last[j] - t[k]
    return lat

@njit
def dispatch(t, work, hour, cap, b_true, b_est, floor):
    K = cap.shape[0]; last = np.zeros(K); lat = np.empty(t.shape[0])
    for k in range(t.shape[0]):
        h = hour[k]; best = 1e300; jb = 0
        for j in range(K):
            rem = last[j] - t[k]
            if rem < 0.0: rem = 0.0
            wrem = rem * cap[j] * (1.0 - b_true[j, h])
            re = cap[j] * (1.0 - b_est[j, h])
            if re < floor * cap[j]: re = floor * cap[j]
            eta = (wrem + work[k]) / re
            if eta < best: best = eta; jb = j
        st = t[k] if t[k] > last[jb] else last[jb]
        last[jb] = st + work[k] / (cap[jb] * (1.0 - b_true[jb, h])); lat[k] = last[jb] - t[k]
    return lat

def stats(lat, starts, n_h):
    H = len(n_h)
    return {'p95': float(np.percentile(lat, 95)), 'p99': float(np.percentile(lat, 99)), 'mean': float(lat.mean()),
            'per_hour_p95': [float(np.percentile(lat[starts[h]:starts[h + 1]], 95)) if n_h[h] else float('nan') for h in range(H)]}

for s in SEEDS:
    part = f'{SIM}/s{s}.json'
    if os.path.exists(part): print(f'[resume] seed {s} done'); continue
    Fm, Fp = np.load(f'{FC9}/s{s}_mse_forecasts.npz'), np.load(f'{FC9}/s{s}_pin90_forecasts.npz')
    assert np.array_equal(Fm['servers'], Fp['servers']) and np.allclose(Fm['y_true'], Fp['y_true'])
    ymax = Fm['y_train_max']; K, H = Fm['y_true'].shape
    cap = np.random.default_rng(1000 + s).choice([1.0, 2.0, 4.0], size=K)
    b_true = np.ascontiguousarray(to_bg(Fm['y_true'], ymax), dtype=np.float64)
    est = {'queue_only': np.zeros_like(b_true), 'reactive_last_hour': to_bg(Fm['last_value'], ymax),
           'seasonal_naive_24h': to_bg(Fm['seasonal_naive_24h'], ymax), 'fedavg_ft_mse': to_bg(Fm['fedavg_ft'], ymax),
           'fedavg_ft_pin90': to_bg(Fp['fedavg_ft'], ymax), 'oracle': b_true}
    spare = cap[:, None] * (1 - b_true); lam = RHO * spare.sum(0)
    rng = np.random.default_rng(2000 + s)                                    # same stream as Cells 5 and 8
    n_h = rng.poisson(lam / S_WORK * 3600); starts = np.concatenate([[0], np.cumsum(n_h)])
    hour = np.repeat(np.arange(H), n_h).astype(np.int64)
    t = np.concatenate([h * 3600 + np.sort(rng.uniform(0, 3600, n)) for h, n in enumerate(n_h)])
    work = rng.exponential(S_WORK, t.shape[0]); u = rng.uniform(0, 1, t.shape[0])
    res = {'n_tasks': int(t.shape[0]), 'P': {}, 'Q': {}}
    for v in VP:                                                              # regime P: hourly open-loop split
        sp = np.maximum(cap[:, None] * (1 - est[v]), W_FLOOR * cap[:, None]); w = sp / sp.sum(0, keepdims=True)
        cw = np.cumsum(w, 0).T; node = np.empty(t.shape[0], dtype=np.int64)
        for h in range(H):
            a, b = starts[h], starts[h + 1]; node[a:b] = np.minimum(np.searchsorted(cw[h], u[a:b], side='right'), K - 1)
        lat = lindley(t, work / (cap[node] * (1 - b_true[node, hour])), node, K)
        res['P'][v] = stats(lat, starts, n_h)
    for v in VQ:                                                              # regime Q: queue-aware per-task dispatch
        lat = dispatch(t, work, hour, cap, b_true, np.ascontiguousarray(est[v], dtype=np.float64), W_FLOOR)
        res['Q'][v] = stats(lat, starts, n_h)
    json.dump(res, open(part, 'w'))
    print(f'seed {s}: {t.shape[0]:,} tasks | P p95: ' + ', '.join(f'{v}={res["P"][v]["p95"]:.0f}' for v in VP))
    print(f'          Q p95: ' + ', '.join(f'{v}={res["Q"][v]["p95"]:.1f}' for v in VQ))

# ---- discovery tests for C1–C3 (seed-level paired differences, 95% t-CI; per-hour Wilcoxon)
R = {s: json.load(open(f'{SIM}/s{s}.json')) for s in SEEDS}
def pdiff(reg, a, b):                         # p95(a) - p95(b) per seed
    d = np.array([R[s][reg][a]['p95'] - R[s][reg][b]['p95'] for s in SEEDS])
    half = tdist.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d, float(d.mean()), (float(d.mean() - half), float(d.mean() + half))
def hourly(reg, a, b):
    out = []
    for s in SEEDS:
        x, y = np.array(R[s][reg][a]['per_hour_p95']), np.array(R[s][reg][b]['per_hour_p95']); ok = ~(np.isnan(x) | np.isnan(y))
        out.append((float(wilcoxon(x[ok], y[ok]).pvalue), int((x[ok] > y[ok]).sum()), int(ok.sum())))
    return out

summary = {}
for reg, V in (('P', VP), ('Q', VQ)):
    print(f'\nRegime {reg}: {"variant":20s} {"p95 s mean (3 seeds)":>22s} {"p99 s":>12s}')
    for v in V:
        p95 = np.mean([R[s][reg][v]['p95'] for s in SEEDS]); p99 = np.mean([R[s][reg][v]['p99'] for s in SEEDS])
        summary[f'{reg}_{v}'] = {'p95_per_seed': [R[s][reg][v]['p95'] for s in SEEDS], 'p99_mean': float(p99)}
        print(f'          {v:20s} {p95:22.1f} {p99:12.1f}')

tests = {}
d, m, ci = pdiff('P', 'fedavg_ft_mse', 'reactive_last_hour')
tests['C1'] = {'diffs': d.tolist(), 'mean': m, 'ci95': ci, 'pass': ci[0] > 0, 'hourly': hourly('P', 'fedavg_ft_mse', 'reactive_last_hour')}
d, m, ci = pdiff('P', 'fedavg_ft_mse', 'fedavg_ft_pin90')
tests['C2_latency'] = {'diffs': d.tolist(), 'mean': m, 'ci95': ci, 'pass': ci[0] > 0, 'hourly': hourly('P', 'fedavg_ft_mse', 'fedavg_ft_pin90')}
head = np.array([(R[s]['Q']['reactive_last_hour']['p95'] - R[s]['Q']['oracle']['p95']) / R[s]['Q']['reactive_last_hour']['p95'] for s in SEEDS])
d, m, ci = pdiff('Q', 'fedavg_ft_mse', 'reactive_last_hour')
tests['C3'] = {'oracle_headroom_frac': head.tolist(), 'headroom_below_5pct': bool(head.mean() < 0.05),
               'ft_minus_reactive_diffs': d.tolist(), 'mean': m, 'ci95': ci, 'ft_no_worse': m <= 0,
               'pass': bool(head.mean() < 0.05 and m <= 0)}
d, m, ci = pdiff('Q', 'fedavg_ft_pin90', 'reactive_last_hour')
tests['Q_pin90_minus_reactive'] = {'diffs': d.tolist(), 'mean': m, 'ci95': ci}

print('\nDiscovery tests (ECW-08, 3 seeds; CIs are wide with n = 3):')
for k, v in tests.items():
    print(f'  {k}: ' + ', '.join(f'{kk}={vv}' for kk, vv in v.items() if kk != 'hourly'))
    if 'hourly' in v:
        for s, (p, n_worse, n) in zip(SEEDS, v['hourly']): print(f'     seed {s}: per-hour Wilcoxon p={p:.2e}; hours first variant worse: {n_worse}/{n}')
summary['tests'] = tests
json.dump(summary, open(OUT, 'w'), indent=2); print('Saved ->', OUT)
