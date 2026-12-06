# Source: Colab notebook used for every result in the manuscript; this file is that cell unchanged
# except that notebook shell commands (lines starting with "!") are commented out.
# Run in Google Colab, in the order of the file numbers. Results go to /content/drive/MyDrive/FedForecastLB.

# Cell 7 — FedForecastLB pilot (b) diagnosis 2: error persistence and carried-over backlog (v1); no training
import os, json, numpy as np
from scipy.stats import spearmanr

ROOT = '/content/drive/MyDrive/FedForecastLB'; RES = f'{ROOT}/results'
FC, SIM = f'{ROOT}/forecasts/cell4_v1', f'{ROOT}/sim/cell5_v1'
OUT = f'{RES}/cell7_persistence_ecw08_v1.json'
SEEDS = [0, 1, 2]
for s in SEEDS:
    for p in (f'{FC}/s{s}_test_forecasts.npz', f'{SIM}/s{s}.json'): assert os.path.exists(p), f'missing {p}'
RHO, U_PEAK, B_CAP, W_FLOOR = 0.9, 0.8, 0.95, 0.05            # identical to Cell 5
VARS = ['reactive_last_hour', 'seasonal_naive_24h', 'fedavg_ft', 'oracle']

def to_bg(y, ymax): return np.clip(U_PEAK * np.maximum(y, 0) / ymax[:, None], 0.0, B_CAP)

def longest_run(mask_row):
    best = cur = 0
    for x in mask_row:
        cur = cur + 1 if x else 0; best = max(best, cur)
    return best

res = {v: {} for v in VARS}
for s in SEEDS:
    F = np.load(f'{FC}/s{s}_test_forecasts.npz'); sim = json.load(open(f'{SIM}/s{s}.json'))
    ymax = F['y_train_max']; cap = np.array(sim['capacities']); b = to_bg(F['y_true'], ymax); K, H = b.shape
    est = {'reactive_last_hour': to_bg(F['last_value'], ymax), 'seasonal_naive_24h': to_bg(F['seasonal_naive_24h'], ymax),
           'fedavg_ft': to_bg(F['fedavg_ft'], ymax), 'oracle': b}
    spare = cap[:, None] * (1 - b); lam = RHO * spare.sum(0)
    for v in VARS:
        e = est[v] - b
        node_bias = e.mean(1)                                              # persistent per-server offset over the test week
        bias_share = float((node_bias ** 2).mean() / max((e ** 2).mean(), 1e-12))
        ac1 = float(np.corrcoef(e[:, 1:].ravel(), e[:, :-1].ravel())[0, 1]) if v != 'oracle' else float('nan')
        sp = np.maximum(cap[:, None] * (1 - est[v]), W_FLOOR * cap[:, None]); w = sp / sp.sum(0, keepdims=True)
        over = lam[None, :] * w > spare                                    # node-hour overloaded
        runs = np.array([longest_run(over[i]) for i in range(K)])
        # fluid backlog carried across hours (work units); drain time = backlog / true spare rate
        Q = np.zeros(K); max_drain_h, n_long = [], 0
        for h in range(H):
            Q = np.maximum(0.0, Q + (lam[h] * w[:, h] - spare[:, h]) * 3600)
            drain = Q / np.maximum(spare[:, h], 1e-9)
            max_drain_h.append(float(drain.max())); n_long += int((drain > 3600).sum())
        max_drain_h = np.array(max_drain_h)
        p95h = np.array(sim[v]['per_hour_p95'])
        rho_d = float(spearmanr(max_drain_h, p95h, nan_policy='omit').correlation) if v != 'oracle' else float('nan')
        rec = {'node_bias_share_of_mse': bias_share, 'error_lag1_autocorr': ac1,
               'mean_longest_overload_run_h': float(runs.mean()), 'max_longest_overload_run_h': int(runs.max()),
               'node_hours_backlog_over_1h': n_long, 'p95_of_hourly_max_drain_s': float(np.percentile(max_drain_h, 95)),
               'spearman_maxdrain_vs_hourly_p95': rho_d, 'p95': sim[v]['p95']}
        for k, val in rec.items(): res[v].setdefault(k, []).append(val)

cols = ['node_bias_share_of_mse', 'error_lag1_autocorr', 'mean_longest_overload_run_h', 'max_longest_overload_run_h',
        'node_hours_backlog_over_1h', 'p95_of_hourly_max_drain_s', 'spearman_maxdrain_vs_hourly_p95', 'p95']
summary = {}
print(f'{"variant":20s}' + ''.join(f'{c[:15]:>17s}' for c in cols))
for v in VARS:
    m = {c: float(np.nanmean(res[v][c])) if not np.all(np.isnan(res[v][c])) else float('nan') for c in cols}
    summary[v] = {'means': m, 'per_seed': res[v]}
    print(f'{v:20s}' + ''.join(f'{m[c]:17.3f}' if c not in ('p95', 'p95_of_hourly_max_drain_s') else f'{m[c]:17.1f}' for c in cols))
json.dump(summary, open(OUT, 'w'), indent=2); print('Saved ->', OUT)
