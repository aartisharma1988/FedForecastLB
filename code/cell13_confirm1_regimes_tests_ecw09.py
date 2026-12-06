# Source: Colab notebook used for every result in the manuscript; this file is that cell unchanged
# except that notebook shell commands (lines starting with "!") are commented out.
# Run in Google Colab, in the order of the file numbers. Results go to /content/drive/MyDrive/FedForecastLB.

# Cell 13 — FedForecastLB v3.1 CONFIRMATION 1 (ECW-09): regimes P and Q, pre-registered tests C1, C2, C3a, C3b, C5 (v1)
import os, json, numpy as np
from scipy.stats import wilcoxon, ttest_1samp, t as tdist
from google.colab import drive
drive.mount('/content/drive')
from numba import njit

ROOT = '/content/drive/MyDrive/FedForecastLB'; RES = f'{ROOT}/results'
FC = f'{ROOT}/forecasts/cell12_v1'; SIM = f'{ROOT}/sim/cell13_v1'; os.makedirs(SIM, exist_ok=True)
OUT = f'{RES}/cell13_confirm_regimes_ecw09_v1.json'
SEEDS = [0, 1, 2, 3, 4]
for s in SEEDS: assert os.path.exists(f'{FC}/s{s}_forecasts.npz'), f'missing ECW-09 forecasts for seed {s}'
print('sim dir:', SIM, '| files:', sorted(os.listdir(SIM)))

# ---- frozen simulator settings (plan v3.1, section 2)
RHO, S_WORK, U_PEAK, B_CAP, W_FLOOR = 0.9, 60.0, 0.8, 0.95, 0.05
VP = ['reactive_last_hour', 'seasonal_naive_24h', 'fedavg_ft_mse', 'fedavg_ft_mse_rc1', 'fedavg_ft_pin90', 'oracle']
VQ = ['queue_only'] + VP

def to_bg(y, ymax): return np.clip(U_PEAK * np.maximum(y, 0) / ymax[:, None], 0.0, B_CAP)
def rc1(P, Yt):
    r = np.zeros_like(P); r[:, 1:] = (Yt - P)[:, :-1]; return P + r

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
    return {'p95': float(np.percentile(lat, 95)), 'p99': float(np.percentile(lat, 99)), 'mean': float(lat.mean()),
            'per_hour_p95': [float(np.percentile(lat[starts[h]:starts[h + 1]], 95)) if n_h[h] else float('nan') for h in range(len(n_h))]}

for s in SEEDS:
    part = f'{SIM}/s{s}.json'
    if os.path.exists(part): print(f'[resume] seed {s} done'); continue
    F = np.load(f'{FC}/s{s}_forecasts.npz'); Yt, ymax = F['y_true'], F['y_train_max']; K, H = Yt.shape
    cap = np.random.default_rng(1000 + s).choice([1.0, 2.0, 4.0], size=K)
    b_true = np.ascontiguousarray(to_bg(Yt, ymax), dtype=np.float64)
    est = {'queue_only': np.zeros_like(b_true), 'reactive_last_hour': to_bg(F['last_value'], ymax),
           'seasonal_naive_24h': to_bg(F['seasonal_naive_24h'], ymax), 'fedavg_ft_mse': to_bg(F['fedavg_ft_mse'], ymax),
           'fedavg_ft_mse_rc1': to_bg(rc1(F['fedavg_ft_mse'], Yt), ymax), 'fedavg_ft_pin90': to_bg(F['fedavg_ft_pin90'], ymax),
           'oracle': b_true}
    spare = cap[:, None] * (1 - b_true); lam = RHO * spare.sum(0)
    rng = np.random.default_rng(2000 + s)
    n_h = rng.poisson(lam / S_WORK * 3600); starts = np.concatenate([[0], np.cumsum(n_h)])
    hour = np.repeat(np.arange(H), n_h).astype(np.int64)
    t = np.concatenate([h * 3600 + np.sort(rng.uniform(0, 3600, n)) for h, n in enumerate(n_h)])
    work = rng.exponential(S_WORK, t.shape[0]); u = rng.uniform(0, 1, t.shape[0])
    res = {'n_tasks': int(t.shape[0]), 'P': {}, 'Q': {}}
    for v in VP:                                                           # regime P
        sp = np.maximum(cap[:, None] * (1 - est[v]), W_FLOOR * cap[:, None]); w = sp / sp.sum(0, keepdims=True)
        cw = np.cumsum(w, 0).T; node = np.empty(t.shape[0], dtype=np.int64)
        for h in range(H):
            a, b = starts[h], starts[h + 1]; node[a:b] = np.minimum(np.searchsorted(cw[h], u[a:b], side='right'), K - 1)
        res['P'][v] = stats(lindley(t, work / (cap[node] * (1 - b_true[node, hour])), node, K), starts, n_h)
    for v in VQ:                                                           # regime Q
        res['Q'][v] = stats(dispatch(t, work, hour, cap, b_true, np.ascontiguousarray(est[v], dtype=np.float64), W_FLOOR), starts, n_h)
    json.dump(res, open(part, 'w'))
    print(f'seed {s}: {t.shape[0]:,} tasks | P p95: ' + ', '.join(f'{v}={res["P"][v]["p95"]:.0f}' for v in VP))
    print(f'          Q p95: ' + ', '.join(f'{v}={res["Q"][v]["p95"]:.1f}' for v in VQ))

# ---- pre-registered tests
R = {s: json.load(open(f'{SIM}/s{s}.json')) for s in SEEDS}
summary = {}
for reg, V in (('P', VP), ('Q', VQ)):
    print(f'\nRegime {reg} (ECW-09, 5 seeds): {"variant":20s} {"p95 mean":>10s} {"p95 SD":>8s} {"p99 mean":>10s}')
    for v in V:
        p95 = np.array([R[s][reg][v]['p95'] for s in SEEDS]); p99 = np.mean([R[s][reg][v]['p99'] for s in SEEDS])
        summary[f'{reg}_{v}'] = {'p95_per_seed': p95.tolist(), 'p99_mean': float(p99)}
        print(f'{"":31s}{v:20s} {p95.mean():10.1f} {p95.std(ddof=1):8.1f} {p99:10.1f}')

def directional(reg, worse, better):            # H1: p95(worse) - p95(better) > 0
    d = np.array([R[s][reg][worse]['p95'] - R[s][reg][better]['p95'] for s in SEEDS])
    half = tdist.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    p = float(ttest_1samp(d, 0.0, alternative='greater').pvalue)
    hw = []
    for s in SEEDS:
        x, y = np.array(R[s][reg][worse]['per_hour_p95']), np.array(R[s][reg][better]['per_hour_p95']); ok = ~(np.isnan(x) | np.isnan(y))
        hw.append({'p': float(wilcoxon(x[ok], y[ok]).pvalue), 'hours_predicted_direction': int((x[ok] > y[ok]).sum()), 'n': int(ok.sum())})
    return {'diffs': d.tolist(), 'mean': float(d.mean()), 'ci95': [float(d.mean() - half), float(d.mean() + half)], 'p_one_sided': p, 'hourly': hw}

tests = {'C1':  directional('P', 'fedavg_ft_mse', 'reactive_last_hour'),
         'C2':  directional('Q', 'fedavg_ft_pin90', 'fedavg_ft_mse'),
         'C3b': directional('Q', 'reactive_last_hour', 'fedavg_ft_mse'),
         'C5':  directional('P', 'reactive_last_hour', 'fedavg_ft_mse_rc1')}
order = sorted(tests, key=lambda k: tests[k]['p_one_sided']); m = len(order); running = 0.0
for rank, k in enumerate(order):                # Holm step-down
    running = max(running, min(1.0, (m - rank) * tests[k]['p_one_sided'])); tests[k]['p_holm'] = running
    tests[k]['pass'] = bool(running < 0.05)
head = np.array([(R[s]['Q']['reactive_last_hour']['p95'] - R[s]['Q']['oracle']['p95']) / R[s]['Q']['reactive_last_hour']['p95'] for s in SEEDS])
tests['C3a'] = {'oracle_headroom_frac_per_seed': head.tolist(), 'mean': float(head.mean()), 'pass': bool(head.mean() < 0.05)}

print('\nPre-registered tests, ECW-09 (one-sided paired t on seed-level p95 differences, Holm across C1, C2, C3b, C5):')
labels = {'C1': 'P: FedAvg+FT(MSE) worse than reactive', 'C2': 'Q: pinball worse than MSE',
          'C3b': 'Q: FedAvg+FT(MSE) better than reactive', 'C5': 'P: FedAvg+FT(MSE)+rc1 better than reactive'}
for k in ['C1', 'C2', 'C3b', 'C5']:
    v = tests[k]
    print(f'  {k} ({labels[k]}): diffs={np.round(v["diffs"], 1).tolist()} mean={v["mean"]:.1f} '
          f'CI95=({v["ci95"][0]:.1f}, {v["ci95"][1]:.1f}) p={v["p_one_sided"]:.4f} p_holm={v["p_holm"]:.4f} -> {"PASS" if v["pass"] else "FAIL"}')
    print('       per-hour (supporting): ' + '; '.join(f's{s}: {h["hours_predicted_direction"]}/{h["n"]} h, p={h["p"]:.1e}' for s, h in zip(SEEDS, v['hourly'])))
print(f'  C3a (Q: oracle headroom < 5%): per seed {np.round(head * 100, 2).tolist()} % mean {head.mean() * 100:.2f}% -> {"PASS" if tests["C3a"]["pass"] else "FAIL"}')
c4 = json.load(open(f'{RES}/cell12_confirm_forecasters_ecw09_v1.json'))['C4']
print(f'  C4 (from Cell 12): mean MAE ratio {c4["mean_ratio"]:.3f} -> {"PASS" if c4["pass"] else "FAIL"}')
kill_half = not tests['C1']['pass'] and not tests['C3b']['pass']
print('\nKill-rule status on ECW-09:', 'C1 and C3b BOTH FAIL here (Alibaba still decides)' if kill_half else 'at least one of C1 / C3b passes -> paper not killed on this dataset')
summary['tests'] = tests; summary['C4'] = c4
json.dump(summary, open(OUT, 'w'), indent=2); print('Saved ->', OUT)
