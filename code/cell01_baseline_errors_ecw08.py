# Source: Colab notebook used for every result in the manuscript; this file is that cell unchanged
# except that notebook shell commands (lines starting with "!") are commented out.
# Run in Google Colab, in the order of the file numbers. Results go to /content/drive/MyDrive/FedForecastLB.

# Cell 1 — FedForecastLB pilot: baseline forecast-error analysis on ECW-08 (v1)
import os, json, numpy as np

ROOT = '/content/drive/MyDrive/FedForecastLB'
RES  = f'{ROOT}/results'
SRC  = f'{ROOT}/data/ecw/ECW_08.npy'
OUT_J = f'{RES}/cell1_baselines_ecw08_v1.json'
OUT_N = f'{RES}/cell1_baselines_ecw08_perserver_v1.npz'
assert os.path.exists(SRC), f'missing {SRC}'
print('Source:', SRC, '| results dir files:', len(os.listdir(RES)))

X = np.load(SRC, allow_pickle=False)
Y = X[..., 0]                                   # bw_upload, (797, 720)
N_SRV, T = Y.shape
print('Hour feature, server 0, steps 0-25 (should wrap after 24):', X[0, :26, 1].round(3))

TR, VA = 504, 576        # chronological split: train 0-503 (21 d), val 504-575 (3 d), test 576-719 (6 d)
SEEDS, K = [0, 1, 2], 50 # 3 independent 50-server samples
BASELINES = ['last_value', 'seasonal_naive_24h', 'seasonal_naive_168h', 'mean_same_hour_7d']

def forecasts(y):
    idx = np.arange(VA, T)                      # one-step-ahead, only past values used
    return {'last_value':          y[idx - 1],
            'seasonal_naive_24h':  y[idx - 24],
            'seasonal_naive_168h': y[idx - 168],
            'mean_same_hour_7d':   np.mean([y[idx - 24 * k] for k in range(1, 8)], axis=0)}

def metrics(y, yh, peak):
    e = yh - y
    return {'mae': float(np.mean(np.abs(e))), 'rmse': float(np.sqrt(np.mean(e ** 2))),
            'peak_under_rate': float(np.mean(yh[peak] < y[peak])) if peak.any() else np.nan,
            'peak_under_mag':  float(np.mean(np.maximum(y[peak] - yh[peak], 0))) if peak.any() else np.nan}

if os.path.exists(OUT_J) and os.path.exists(OUT_N):
    print('[resume] Cell 1 already complete ->', OUT_J)
    summary = json.load(open(OUT_J))
else:
    summary, perserver = {'split': {'train': [0, TR], 'val': [TR, VA], 'test': [VA, T]}, 'seeds': {}}, {}
    for s in SEEDS:
        rng = np.random.default_rng(s)
        srv = np.sort(rng.choice(N_SRV, K, replace=False))
        # heterogeneity: correlation of each server's mean daily profile (train) with the global profile
        prof = Y[srv, :TR].reshape(K, TR // 24, 24).mean(1)
        prof_z = (prof - prof.mean(1, keepdims=True)) / (prof.std(1, keepdims=True) + 1e-12)
        glob = prof_z.mean(0); glob = (glob - glob.mean()) / glob.std()
        corr_to_global = (prof_z * glob).mean(1)
        pair = np.corrcoef(prof_z); pair_mean = float(pair[np.triu_indices(K, 1)].mean())
        res = {b: [] for b in BASELINES}
        for i in srv:
            y = Y[i]; yt = y[VA:T]
            peak = yt >= np.percentile(y[:TR], 90)          # peak threshold from TRAIN only
            for b, yh in forecasts(y).items():
                res[b].append(metrics(yt, yh, peak))
        seed_rec = {'servers': srv.tolist(),
                    'profile_corr_to_global_median': float(np.median(corr_to_global)),
                    'profile_pairwise_corr_mean': pair_mean}
        for b in BASELINES:
            arr = {m: np.array([r[m] for r in res[b]]) for m in res[b][0]}
            perserver[f's{s}_{b}_mae'] = arr['mae']
            seed_rec[b] = {m: float(np.nanmedian(v)) for m, v in arr.items()}
        summary['seeds'][str(s)] = seed_rec
        print(f'seed {s}: done (profile corr to global, median = {seed_rec["profile_corr_to_global_median"]:.3f})')
    np.savez(OUT_N, **perserver)
    json.dump(summary, open(OUT_J, 'w'), indent=2)
    print('Saved ->', OUT_J, 'and', OUT_N)

print(f'\n{"baseline":22s} {"median MAE (mean±SD over 3 seeds)":36s} {"peak under-rate":16s} {"peak under-mag":14s}')
for b in BASELINES:
    m  = np.array([summary['seeds'][str(s)][b]['mae'] for s in SEEDS])
    ur = np.array([summary['seeds'][str(s)][b]['peak_under_rate'] for s in SEEDS])
    um = np.array([summary['seeds'][str(s)][b]['peak_under_mag'] for s in SEEDS])
    print(f'{b:22s} {m.mean():.5f} ± {m.std(ddof=1):.5f}{"":17s} {ur.mean():.3f}{"":11s} {um.mean():.5f}')
for s in SEEDS:
    r = summary['seeds'][str(s)]
    print(f'seed {s}: profile corr to global (median) = {r["profile_corr_to_global_median"]:.3f}, '
          f'pairwise profile corr (mean) = {r["profile_pairwise_corr_mean"]:.3f}')
