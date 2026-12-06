# Source: Colab notebook used for every result in the manuscript; this file is that cell unchanged
# except that notebook shell commands (lines starting with "!") are commented out.
# Run in Google Colab, in the order of the file numbers. Results go to /content/drive/MyDrive/FedForecastLB.

# Cell 18 — FedForecastLB v3.4 SECONDARY (exploratory): load-level sweep rho = 0.5–0.8 on ECW-09 and Bitbrains, saved forecasts (v1)
import os, json, numpy as np
from scipy.stats import t as tdist
from google.colab import drive
drive.mount('/content/drive')
from numba import njit

ROOT = '/content/drive/MyDrive/FedForecastLB'; RES = f'{ROOT}/results'
DATASETS = {'ECW09': f'{ROOT}/forecasts/cell12_v1', 'Bitbrains': f'{ROOT}/forecasts/cell16_v1'}
SIM = f'{ROOT}/sim/cell18_v1'; os.makedirs(SIM, exist_ok=True)
OUT = f'{RES}/cell18_secondary_load_sweep_v1.json'
SEEDS, RHOS = [0, 1, 2, 3, 4], [0.5, 0.6, 0.7, 0.8]
S_WORK, U_PEAK, B_CAP, W_FLOOR = 60.0, 0.8, 0.95, 0.05                     # frozen (plan v3.1)
VP = ['reactive_last_hour', 'fedavg_ft_mse', 'fedavg_ft_mse_rc1', 'oracle']
VQ = ['queue_only', 'reactive_last_hour', 'fedavg_ft_mse', 'oracle']
for d, fc in DATASETS.items():
    for s in SEEDS: assert os.path.exists(f'{fc}/s{s}_forecasts.npz'), f'missing {d} seed {s}'
print('sim dir:', SIM, '| files:', len(os.listdir(SIM)))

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

for d, fc in DATASETS.items():
    for s in SEEDS:
        F = np.load(f'{fc}/s{s}_forecasts.npz'); Yt, ymax = F['y_true'], F['y_train_max']; K, H = Yt.shape
        cap = np.random.default_rng(1000 + s).choice([1.0, 2.0, 4.0], size=K)
        b_true = np.ascontiguousarray(to_bg(Yt, ymax), dtype=np.float64)
        est = {'queue_only': np.zeros_like(b_true), 'reactive_last_hour': to_bg(F['last_value'], ymax),
               'fedavg_ft_mse': to_bg(F['fedavg_ft_mse'], ymax), 'fedavg_ft_mse_rc1': to_bg(rc1(F['fedavg_ft_mse'], Yt), ymax), 'oracle': b_true}
        spare = cap[:, None] * (1 - b_true)
        for rho in RHOS:
            part = f'{SIM}/{d}_s{s}_rho{int(rho * 100)}.json'
            if os.path.exists(part): continue
            lam = rho * spare.sum(0); rng = np.random.default_rng(2000 + s)
            n_h = rng.poisson(lam / S_WORK * 3600); starts = np.concatenate([[0], np.cumsum(n_h)])
            hour = np.repeat(np.arange(H), n_h).astype(np.int64)
            t = np.concatenate([h * 3600 + np.sort(rng.uniform(0, 3600, n)) for h, n in enumerate(n_h)])
            work = rng.exponential(S_WORK, t.shape[0]); u = rng.uniform(0, 1, t.shape[0])
            res = {'P': {}, 'Q': {}}
            for v in VP:
                sp = np.maximum(cap[:, None] * (1 - est[v]), W_FLOOR * cap[:, None]); w = sp / sp.sum(0, keepdims=True)
                cw = np.cumsum(w, 0).T; node = np.empty(t.shape[0], dtype=np.int64)
                for h in range(H):
                    a, b = starts[h], starts[h + 1]; node[a:b] = np.minimum(np.searchsorted(cw[h], u[a:b], side='right'), K - 1)
                res['P'][v] = float(np.percentile(lindley(t, work / (cap[node] * (1 - b_true[node, hour])), node, K), 95))
            for v in VQ:
                res['Q'][v] = float(np.percentile(dispatch(t, work, hour, cap, b_true, np.ascontiguousarray(est[v], dtype=np.float64), W_FLOOR), 95))
            json.dump(res, open(part, 'w'))
        print(f'{d} seed {s}: all load levels saved')

def ci(d):
    d = np.asarray(d); h = tdist.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); return float(d.mean()), float(d.mean() - h), float(d.mean() + h)

summary = {}
for d in DATASETS:
    print(f'\n=== {d} (exploratory; 5 seeds; p95 in s; paired mean [95% CI]) ===')
    print(f'{"rho":>4s} | {"P: FedAvg+FT - reactive (C1 dir +)":>36s} | {"P: reactive - rc1 (C5 dir +)":>32s} | '
          f'{"Q: reactive - FedAvg+FT (C3b dir +)":>36s} | {"Q oracle headroom %":>20s}')
    for rho in RHOS + [0.9]:
        if rho == 0.9:
            src = f'{SIM}/../{"cell13_v1" if d == "ECW09" else "cell17_v1"}'
            R = {s: json.load(open(f'{src}/s{s}.json')) for s in SEEDS}
            get = lambda s, reg, v: R[s][reg][v]['p95']
        else:
            R = {s: json.load(open(f'{SIM}/{d}_s{s}_rho{int(rho * 100)}.json')) for s in SEEDS}
            get = lambda s, reg, v: R[s][reg][v]
        c1 = ci([get(s, 'P', 'fedavg_ft_mse') - get(s, 'P', 'reactive_last_hour') for s in SEEDS])
        c5 = ci([get(s, 'P', 'reactive_last_hour') - get(s, 'P', 'fedavg_ft_mse_rc1') for s in SEEDS])
        c3b = ci([get(s, 'Q', 'reactive_last_hour') - get(s, 'Q', 'fedavg_ft_mse') for s in SEEDS])
        hd = 100 * np.mean([(get(s, 'Q', 'reactive_last_hour') - get(s, 'Q', 'oracle')) / get(s, 'Q', 'reactive_last_hour') for s in SEEDS])
        summary[f'{d}_rho{int(rho * 100)}'] = {'C1_dir': c1, 'C5_dir': c5, 'C3b_dir': c3b, 'Q_oracle_headroom_pct': float(hd)}
        f = lambda x: f'{x[0]:9.1f} [{x[1]:8.1f},{x[2]:8.1f}]'
        print(f'{rho:4.1f} | {f(c1):>36s} | {f(c5):>32s} | {f(c3b):>36s} | {hd:20.2f}' + ('   <- confirmatory run' if rho == 0.9 else ''))
json.dump(summary, open(OUT, 'w'), indent=2); print('\nSaved ->', OUT)
