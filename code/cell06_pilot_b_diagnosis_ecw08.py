# Source: Colab notebook used for every result in the manuscript; this file is that cell unchanged
# except that notebook shell commands (lines starting with "!") are commented out.
# Run in Google Colab, in the order of the file numbers. Results go to /content/drive/MyDrive/FedForecastLB.

# Cell 6 — FedForecastLB pilot (b) diagnosis: common-mode vs server-specific error and placement-share error (v1); no training
import os, json, numpy as np
from scipy.stats import spearmanr

ROOT = '/content/drive/MyDrive/FedForecastLB'; RES = f'{ROOT}/results'
FC, SIM = f'{ROOT}/forecasts/cell4_v1', f'{ROOT}/sim/cell5_v1'
OUT = f'{RES}/cell6_diagnosis_ecw08_v1.json'
SEEDS = [0, 1, 2]
for s in SEEDS:
    for p in (f'{FC}/s{s}_test_forecasts.npz', f'{SIM}/s{s}.json'): assert os.path.exists(p), f'missing {p}'
RHO, U_PEAK, B_CAP, W_FLOOR = 0.9, 0.8, 0.95, 0.05            # identical to Cell 5
VARS = ['reactive_last_hour', 'seasonal_naive_24h', 'fedavg_ft', 'oracle']

def to_bg(y, ymax): return np.clip(U_PEAK * np.maximum(y, 0) / ymax[:, None], 0.0, B_CAP)

diag = {v: {} for v in VARS}; per_seed = {}
for s in SEEDS:
    F = np.load(f'{FC}/s{s}_test_forecasts.npz'); sim = json.load(open(f'{SIM}/s{s}.json'))
    ymax = F['y_train_max']; cap = np.array(sim['capacities'])
    b = to_bg(F['y_true'], ymax)
    est = {'reactive_last_hour': to_bg(F['last_value'], ymax), 'seasonal_naive_24h': to_bg(F['seasonal_naive_24h'], ymax),
           'fedavg_ft': to_bg(F['fedavg_ft'], ymax), 'oracle': b}
    spare = cap[:, None] * (1 - b); lam = RHO * spare.sum(0)
    def weights(bh):
        sp = np.maximum(cap[:, None] * (1 - bh), W_FLOOR * cap[:, None]); return sp / sp.sum(0, keepdims=True)
    w_or = weights(b)
    idio_true = b - b.mean(0, keepdims=True)                     # each server's deviation from the hour's mean
    persist = float(np.corrcoef(idio_true[:, 1:].ravel(), idio_true[:, :-1].ravel())[0, 1])
    per_seed[s] = {'lag1_persistence_of_server_specific_load': persist}
    for v in VARS:
        e = est[v] - b
        common = e.mean(0, keepdims=True); idio = e - common
        w = weights(est[v])
        tv = 0.5 * np.abs(w - w_or).sum(0)                       # placement-share error per hour
        excess = np.maximum(lam[None, :] * w - spare, 0).sum(0) / spare.sum(0)   # work sent beyond true spare, per hour
        under_big = float(np.mean((-e * cap[:, None]) > 0.1))    # capacity-weighted under-prediction > 0.1 units
        p95h = np.array(sim[v]['per_hour_p95'])
        rho_s = float(spearmanr(excess, p95h, nan_policy='omit').correlation) if v != 'oracle' else float('nan')
        rec = {'mae_bg': float(np.abs(e).mean()), 'rms_common': float(np.sqrt((common ** 2).mean())),
               'rms_server_specific': float(np.sqrt((idio ** 2).mean())),
               'cap_weighted_rms_server_specific': float(np.sqrt(((idio * cap[:, None]) ** 2).mean())),
               'share_error_tv': float(tv.mean()), 'excess_work_frac': float(excess.mean()),
               'big_under_pred_frac': under_big, 'spearman_excess_vs_hourly_p95': rho_s, 'p95': sim[v]['p95']}
        for k, val in rec.items(): diag[v].setdefault(k, []).append(val)

print('Lag-1 persistence of server-specific load (true):', {s: round(per_seed[s]['lag1_persistence_of_server_specific_load'], 3) for s in SEEDS})
cols = ['mae_bg', 'rms_common', 'rms_server_specific', 'cap_weighted_rms_server_specific', 'share_error_tv',
        'excess_work_frac', 'big_under_pred_frac', 'spearman_excess_vs_hourly_p95', 'p95']
print('\nMeans over 3 seeds (background utilisation units):')
print(f'{"variant":20s}' + ''.join(f'{c[:14]:>16s}' for c in cols))
summary = {'per_seed': per_seed}
for v in VARS:
    means = {c: float(np.nanmean(diag[v][c])) if not all(np.isnan(diag[v][c])) else float('nan') for c in cols}
    summary[v] = {'means': means, 'per_seed': diag[v]}
    print(f'{v:20s}' + ''.join(f'{means[c]:16.4f}' if c != 'p95' else f'{means[c]:16.1f}' for c in cols))

# does placement-share error rank the variants the same way p95 does?
order_p95 = sorted(VARS[:-1], key=lambda v: summary[v]['means']['p95'])
order_tv  = sorted(VARS[:-1], key=lambda v: summary[v]['means']['share_error_tv'])
order_mae = sorted(VARS[:-1], key=lambda v: summary[v]['means']['mae_bg'])
print('\nRanking by p95:          ', order_p95)
print('Ranking by share error:  ', order_tv)
print('Ranking by forecast MAE: ', order_mae)
summary['rankings'] = {'p95': order_p95, 'share_error': order_tv, 'mae': order_mae}
json.dump(summary, open(OUT, 'w'), indent=2); print('Saved ->', OUT)
