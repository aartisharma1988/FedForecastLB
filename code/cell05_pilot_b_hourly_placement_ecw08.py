# Source: Colab notebook used for every result in the manuscript; this file is that cell unchanged
# except that notebook shell commands (lines starting with "!") are commented out.
# Run in Google Colab, in the order of the file numbers. Results go to /content/drive/MyDrive/FedForecastLB.

# Cell 5 — FedForecastLB pilot (b): hourly forecast-driven placement simulator on ECW-08, rho = 0.9 (v1)
import os, json, numpy as np
from scipy.stats import wilcoxon
try:
    from numba import njit; HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False

ROOT = '/content/drive/MyDrive/FedForecastLB'; RES = f'{ROOT}/results'
FC   = f'{ROOT}/forecasts/cell4_v1'
SIM  = f'{ROOT}/sim/cell5_v1'; os.makedirs(SIM, exist_ok=True)
OUT  = f'{RES}/cell5_pilot_b_ecw08_v1.json'
SEEDS = [0, 1, 2]
for s in SEEDS: assert os.path.exists(f'{FC}/s{s}_test_forecasts.npz'), f'missing forecasts for seed {s}'
print('sim dir:', SIM, '| files:', sorted(os.listdir(SIM)), '| numba:', HAVE_NUMBA)

RHO, S_WORK, U_PEAK, B_CAP, W_FLOOR = 0.9, 60.0, 0.8, 0.95, 0.05   # fixed before running
VARIANTS = ['capacity_only', 'reactive_last_hour', 'seasonal_naive_24h', 'fedavg_ft', 'oracle']

def to_bg(y, ymax):                       # ECW load -> background utilisation; own train peak = 80%, cap 95%
    return np.clip(U_PEAK * np.maximum(y, 0) / ymax[:, None], 0.0, B_CAP)

def _lindley(t, svc, node, n_nodes):      # FIFO per node; latency = wait + service
    last = np.zeros(n_nodes); lat = np.empty(t.shape[0])
    for k in range(t.shape[0]):
        j = node[k]; st = t[k] if t[k] > last[j] else last[j]
        last[j] = st + svc[k]; lat[k] = last[j] - t[k]
    return lat
lindley = njit(_lindley) if HAVE_NUMBA else _lindley

for s in SEEDS:
    part = f'{SIM}/s{s}.json'
    if os.path.exists(part): print(f'[resume] seed {s} done'); continue
    F = np.load(f'{FC}/s{s}_test_forecasts.npz'); ymax = F['y_train_max']; K, H = F['y_true'].shape
    cap = np.random.default_rng(1000 + s).choice([1.0, 2.0, 4.0], size=K)          # heterogeneous capacities
    b_true = to_bg(F['y_true'], ymax)
    est = {'capacity_only': np.zeros_like(b_true), 'reactive_last_hour': to_bg(F['last_value'], ymax),
           'seasonal_naive_24h': to_bg(F['seasonal_naive_24h'], ymax), 'fedavg_ft': to_bg(F['fedavg_ft'], ymax),
           'oracle': b_true}
    spare_true = cap[:, None] * (1 - b_true)                                       # (K, H)
    lam_work = RHO * spare_true.sum(0)                                             # work units / s, per hour
    # common random numbers: one task stream per seed, shared by all variants
    rng = np.random.default_rng(2000 + s)
    n_h = rng.poisson(lam_work / S_WORK * 3600)
    starts = np.concatenate([[0], np.cumsum(n_h)])
    hour = np.repeat(np.arange(H), n_h)
    t = np.concatenate([h * 3600 + np.sort(rng.uniform(0, 3600, n)) for h, n in enumerate(n_h)])
    work = rng.exponential(S_WORK, t.shape[0]); u = rng.uniform(0, 1, t.shape[0])
    res = {'n_tasks': int(t.shape[0]), 'capacities': cap.tolist()}
    print(f'seed {s}: {t.shape[0]:,} tasks over {H} h')
    for v in VARIANTS:
        sp = np.maximum(cap[:, None] * (1 - est[v]), W_FLOOR * cap[:, None])
        w = sp / sp.sum(0, keepdims=True)                                          # placement weights (K, H)
        cw = np.cumsum(w, 0).T
        node = np.empty(t.shape[0], dtype=np.int64)
        for h in range(H):
            a, b = starts[h], starts[h + 1]
            node[a:b] = np.minimum(np.searchsorted(cw[h], u[a:b], side='right'), K - 1)
        svc = work / (cap[node] * (1 - b_true[node, hour]))
        lat = lindley(t, svc, node, K)
        per_hour_p95 = [float(np.percentile(lat[starts[h]:starts[h + 1]], 95)) if n_h[h] else float('nan') for h in range(H)]
        over = int((lam_work[None, :] * w > spare_true).sum())
        res[v] = {'p50': float(np.percentile(lat, 50)), 'p95': float(np.percentile(lat, 95)),
                  'p99': float(np.percentile(lat, 99)), 'mean': float(lat.mean()),
                  'overloaded_node_hours': over, 'per_hour_p95': per_hour_p95}
        print(f'   {v:20s} p95 {res[v]["p95"]:9.1f} s  p99 {res[v]["p99"]:9.1f} s  mean {res[v]["mean"]:8.1f} s  overloaded node-h {over}')
    json.dump(res, open(part, 'w')); print(f'   saved -> {part}')

# ---- summary and pilot (b), rule unchanged
R = {s: json.load(open(f'{SIM}/s{s}.json')) for s in SEEDS}
summary = {'rho': RHO, 'S_work': S_WORK, 'u_peak': U_PEAK}
print(f'\n{"variant":20s} {"p95 s (mean±SD, 3 seeds)":28s} {"p99 s":12s} {"mean s":10s} {"overloaded node-h"}')
for v in VARIANTS:
    p95 = np.array([R[s][v]['p95'] for s in SEEDS]); p99 = np.mean([R[s][v]['p99'] for s in SEEDS])
    mn = np.mean([R[s][v]['mean'] for s in SEEDS]); ov = np.mean([R[s][v]['overloaded_node_hours'] for s in SEEDS])
    summary[v] = {'p95_per_seed': p95.tolist(), 'p99': float(p99), 'mean': float(mn), 'overloaded_node_hours': float(ov)}
    print(f'{v:20s} {p95.mean():9.1f} ± {p95.std(ddof=1):7.1f}{"":9s} {p99:9.1f}   {mn:8.1f}   {ov:7.1f}')

def check(a, b):
    pa, pb = np.array(summary[a]['p95_per_seed']), np.array(summary[b]['p95_per_seed'])
    return float((pa - pb).mean()), float(pb.std(ddof=1))
g_b, sd_b = check('reactive_last_hour', 'fedavg_ft')
g_o, sd_o = check('reactive_last_hour', 'oracle')
print(f'\nKill check: oracle p95 gain over reactive = {g_o:.1f} s (seed SD {sd_o:.1f}) ->', 'oracle helps' if g_o > sd_o else 'ORACLE DOES NOT HELP')
print(f'Pilot (b): FedAvg+FT p95 gain over reactive = {g_b:.1f} s; seed SD of FedAvg+FT p95 = {sd_b:.1f}')
for s in SEEDS:
    a = np.array(R[s]['reactive_last_hour']['per_hour_p95']); b = np.array(R[s]['fedavg_ft']['per_hour_p95'])
    ok = ~(np.isnan(a) | np.isnan(b))
    print(f'   seed {s}: per-hour p95 paired Wilcoxon p = {wilcoxon(a[ok], b[ok]).pvalue:.2e}; hours FedAvg+FT better: {int((b[ok] < a[ok]).sum())}/{int(ok.sum())}')
summary['pilot_b'] = {'gain': g_b, 'seed_sd': sd_b, 'pass': bool(g_b > sd_b), 'oracle_gain': g_o, 'oracle_sd': sd_o}
print('PILOT (b):', 'PASS' if g_b > sd_b else 'FAIL')
json.dump(summary, open(OUT, 'w'), indent=2); print('Saved ->', OUT)
