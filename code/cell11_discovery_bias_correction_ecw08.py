# Source: Colab notebook used for every result in the manuscript; this file is that cell unchanged
# except that notebook shell commands (lines starting with "!") are commented out.
# Run in Google Colab, in the order of the file numbers. Results go to /content/drive/MyDrive/FedForecastLB.

# Cell 11 — FedForecastLB v3 discovery (ECW-08): online per-server bias correction (rc1, rc24) of FedAvg+FT-MSE, regimes P and Q (v1)
import os, json, numpy as np
from scipy.stats import wilcoxon, t as tdist
from google.colab import drive
drive.mount('/content/drive')
from numba import njit

ROOT = '/content/drive/MyDrive/FedForecastLB'; RES = f'{ROOT}/results'
FC9, SIM10 = f'{ROOT}/forecasts/cell9_v1', f'{ROOT}/sim/cell10_v1'
SIM = f'{ROOT}/sim/cell11_v1'; os.makedirs(SIM, exist_ok=True)
OUT = f'{RES}/cell11_discovery_biascorr_ecw08_v1.json'
SEEDS = [0, 1, 2]
for s in SEEDS:
    for p in (f'{FC9}/s{s}_mse_forecasts.npz', f'{SIM10}/s{s}.json'): assert os.path.exists(p), f'missing {p}'
RHO, S_WORK, U_PEAK, B_CAP, W_FLOOR = 0.9, 60.0, 0.8, 0.95, 0.05          # identical to Cells 5, 8, 10

def to_bg(y, ymax): return np.clip(U_PEAK * np.maximum(y, 0) / ymax[:, None], 0.0, B_CAP)

def rc1(P, Yt):                       # forecast + last hour's own error (0 for the first test hour)
    r = np.zeros_like(P); r[:, 1:] = (Yt - P)[:, :-1]; return P + r
def rc24(P, Yt):                      # forecast + mean of own errors over the previous 24 h (expanding at the start)
    E = Yt - P; out = P.copy()
    for h in range(1, P.shape[1]): out[:, h] = P[:, h] + E[:, max(0, h - 24):h].mean(1)
    return out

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

NEW = ['fedavg_ft_mse_rc1', 'fedavg_ft_mse_rc24']
fstats = {}
for s in SEEDS:
    part = f'{SIM}/s{s}.json'
    F = np.load(f'{FC9}/s{s}_mse_forecasts.npz'); Yt, P = F['y_true'], F['fedavg_ft']; ymax = F['y_train_max']
    preds = {'fedavg_ft_mse': P, 'fedavg_ft_mse_rc1': rc1(P, Yt), 'fedavg_ft_mse_rc24': rc24(P, Yt), 'reactive_last_hour': F['last_value']}
    for k, Pk in preds.items():
        e = Pk - Yt; nb = e.mean(1)
        fstats.setdefault(k, []).append({'median_mae': float(np.median(np.abs(e).mean(1))), 'bias_share': float((nb ** 2).mean() / (e ** 2).mean()),
                                         'under_offset': float(np.mean(np.maximum(-nb, 0)))})
    if os.path.exists(part): print(f'[resume] seed {s} sims done'); continue
    K, H = Yt.shape
    cap = np.random.default_rng(1000 + s).choice([1.0, 2.0, 4.0], size=K)
    b_true = np.ascontiguousarray(to_bg(Yt, ymax), dtype=np.float64)
    spare = cap[:, None] * (1 - b_true); lam = RHO * spare.sum(0)
    rng = np.random.default_rng(2000 + s)                                    # same stream as Cells 5, 8, 10
    n_h = rng.poisson(lam / S_WORK * 3600); starts = np.concatenate([[0], np.cumsum(n_h)])
    hour = np.repeat(np.arange(H), n_h).astype(np.int64)
    t = np.concatenate([h * 3600 + np.sort(rng.uniform(0, 3600, n)) for h, n in enumerate(n_h)])
    work = rng.exponential(S_WORK, t.shape[0]); u = rng.uniform(0, 1, t.shape[0])
    assert t.shape[0] == json.load(open(f'{SIM10}/s{s}.json'))['n_tasks'], 'task stream differs from Cell 10'
    res = {'P': {}, 'Q': {}}
    for v in NEW:
        b_est = to_bg(preds[v], ymax)
        sp = np.maximum(cap[:, None] * (1 - b_est), W_FLOOR * cap[:, None]); w = sp / sp.sum(0, keepdims=True)
        cw = np.cumsum(w, 0).T; node = np.empty(t.shape[0], dtype=np.int64)
        for h in range(H):
            a, b = starts[h], starts[h + 1]; node[a:b] = np.minimum(np.searchsorted(cw[h], u[a:b], side='right'), K - 1)
        res['P'][v] = stats(lindley(t, work / (cap[node] * (1 - b_true[node, hour])), node, K), starts, n_h)
        res['Q'][v] = stats(dispatch(t, work, hour, cap, b_true, np.ascontiguousarray(b_est, dtype=np.float64), W_FLOOR), starts, n_h)
    json.dump(res, open(part, 'w')); print(f'seed {s}: saved ({t.shape[0]:,} tasks)')

# ---- merge with Cell 10 results and apply the pre-set decision rule
R = {}
for s in SEEDS:
    r10, r11 = json.load(open(f'{SIM10}/s{s}.json')), json.load(open(f'{SIM}/s{s}.json'))
    R[s] = {'P': {**r10['P'], **r11['P']}, 'Q': {**r10['Q'], **r11['Q']}}

print(f'\n{"forecaster":22s} {"median MAE":>11s} {"bias share":>11s} {"under offset":>13s}   (mean of 3 seeds)')
for k, v in fstats.items():
    print(f'{k:22s} {np.mean([x["median_mae"] for x in v]):11.5f} {np.mean([x["bias_share"] for x in v]):11.3f} {np.mean([x["under_offset"] for x in v]):13.5f}')

def pdiff(reg, a, b):
    d = np.array([R[s][reg][a]['p95'] - R[s][reg][b]['p95'] for s in SEEDS])
    half = tdist.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d, float(d.mean()), (float(d.mean() - half), float(d.mean() + half))

summary = {'forecast_stats': fstats, 'tests': {}}
for reg in ('P', 'Q'):
    print(f'\nRegime {reg} p95 (mean of 3 seeds): ' + ', '.join(f'{v}={np.mean([R[s][reg][v]["p95"] for s in SEEDS]):.1f}'
          for v in ['reactive_last_hour', 'fedavg_ft_mse'] + NEW + ['oracle']))
for v in NEW:
    for reg in ('P', 'Q'):
        d, m, ci = pdiff(reg, v, 'reactive_last_hour')
        all_better = bool((d < 0).all())
        hw = []
        for s in SEEDS:
            x, y = np.array(R[s][reg][v]['per_hour_p95']), np.array(R[s][reg]['reactive_last_hour']['per_hour_p95']); ok = ~(np.isnan(x) | np.isnan(y))
            hw.append((float(wilcoxon(x[ok], y[ok]).pvalue), int((x[ok] < y[ok]).sum()), int(ok.sum())))
        summary['tests'][f'{v}_vs_reactive_{reg}'] = {'diffs': d.tolist(), 'mean': m, 'ci95': ci, 'better_all_seeds': all_better, 'hourly': hw}
        print(f'{v} vs reactive, regime {reg}: diffs={np.round(d, 1).tolist()} mean={m:.1f} CI95=({ci[0]:.1f}, {ci[1]:.1f}) better in all seeds: {all_better}')
        for s, (p, nb, n) in zip(SEEDS, hw): print(f'     seed {s}: per-hour Wilcoxon p={p:.2e}; hours corrected better: {nb}/{n}')

winners = [v for v in NEW if summary['tests'][f'{v}_vs_reactive_P']['better_all_seeds']]
summary['decision'] = {'C5_candidates': winners, 'rule': 'beats reactive in regime P in all 3 discovery seeds (paired)'}
print('\nDecision (rule fixed before running):', f'carry {winners} to confirmation as C5' if winners else 'drop both corrections; paper is a regime study')
json.dump(summary, open(OUT, 'w'), indent=2); print('Saved ->', OUT)
