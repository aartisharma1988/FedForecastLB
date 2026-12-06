# Source: Colab notebook used for every result in the manuscript; this file is that cell unchanged
# except that notebook shell commands (lines starting with "!") are commented out.
# Run in Google Colab, in the order of the file numbers. Results go to /content/drive/MyDrive/FedForecastLB.

# Cell 15 — FedForecastLB v3.3 CONFIRMATION 2: identify CPU variate (structural), preprocess Bitbrains by locked rules; NO training (v1)
import os, json, numpy as np
from google.colab import drive
drive.mount('/content/drive')
from datasets import load_from_disk

ROOT = '/content/drive/MyDrive/FedForecastLB'; RES = f'{ROOT}/results'
DATA = f'{ROOT}/data/bitbrains'; SRC = f'{DATA}/bitbrains_fast_storage/5T'
OUT_NPY, OUT_IDS = f'{DATA}/bitbrains_cpu_hourly_720_v1.npy', f'{DATA}/bitbrains_cpu_hourly_720_ids_v1.json'
OUT_J = f'{RES}/cell15_bitbrains_preprocess_v1.json'
assert os.path.isdir(SRC), f'missing {SRC} (run Cell 14 first)'

if os.path.exists(OUT_NPY) and os.path.exists(OUT_J):
    rep = json.load(open(OUT_J)); print('[resume] already preprocessed:', {k: rep[k] for k in ('cpu_target_index', 'rule_used', 'n_included')})
else:
    ds = load_from_disk(SRC)
    T = np.stack([np.asarray(x, dtype=np.float64) for x in ds['target']])                    # (N, 2, 8640)
    C = np.stack([np.asarray(x, dtype=np.float64) for x in ds['past_feat_dynamic_real']])    # (N, 5, 8640)
    ids = list(ds['item_id']); starts = sorted(set(str(s) for s in ds['start']))
    N, NV, L = T.shape; assert L == 8640, L
    print(f'{N} VMs | targets {NV} | covariates {C.shape[1]} | length {L} | distinct start times: {len(starts)} -> {starts[:3]}')

    def desc(a):
        v = a[~np.isnan(a)]
        return {'median': float(np.median(v)), 'p99': float(np.percentile(v, 99)), 'max': float(v.max()),
                'frac_0_100': float(np.mean((v >= 0) & (v <= 100))), 'nan_frac': float(np.isnan(a).mean())}
    rep = {'n_vms': N, 'starts': starts, 'targets': {j: desc(T[:, j]) for j in range(NV)},
           'covariates': {k: desc(C[:, k]) for k in range(C.shape[1])}}
    for j in range(NV): print(f'  target {j}: {rep["targets"][j]}')
    for k in range(C.shape[1]): print(f'  covariate {k}: {rep["covariates"][k]}')

    # primary test: per-VM ratio target_j / covariate_k nearly constant (median CV < 0.05)
    cv = np.full((NV, C.shape[1]), np.nan)
    for j in range(NV):
        for k in range(C.shape[1]):
            vals = []
            for i in range(N):
                a, b = T[i, j], C[i, k]; ok = ~np.isnan(a) & ~np.isnan(b) & (b > 0) & (a > 0)
                if ok.sum() >= 100:
                    r = a[ok] / b[ok]; vals.append(r.std() / r.mean())
            cv[j, k] = np.median(vals) if vals else np.nan
    print('\nMedian per-VM CV of target_j / covariate_k (rows = targets, cols = covariates):\n', np.round(cv, 4))
    hits = [j for j in range(NV) if np.nanmin(cv[j]) < 0.05]
    rep['ratio_cv'] = cv.tolist()
    if len(hits) == 1:
        cpu, rule = hits[0], 'primary: constant ratio with covariate %d (CV %.4f)' % (int(np.nanargmin(cv[hits[0]])), float(np.nanmin(cv[hits[0]])))
    else:
        med = [rep['targets'][j]['median'] for j in range(NV)]
        small = [j for j in range(NV) if med[j] < 1e4]; big = [j for j in range(NV) if med[j] > 1e4]
        assert len(small) == 1 and len(big) == NV - 1, f'CPU variate NOT identifiable (primary hits {hits}, medians {med}) — STOP, paste output'
        cpu, rule = small[0], f'fallback: median magnitude (medians {med})'
    print(f'\nCPU target variate = {cpu}  [{rule}]')

    # hourly aggregation: 720 blocks of 12 from each series' own start; hour missing only if all 12 missing
    X = T[:, cpu, :].reshape(N, 720, 12)
    with np.errstate(invalid='ignore'):
        H = np.where(np.isnan(X).all(2), np.nan, np.nanmean(X, axis=2))
    TR = 504
    keep = (~np.isnan(H).any(1)) & (np.nanmax(H[:, :TR], 1) > 0) & (np.nanstd(H[:, :TR], 1) > 0)
    Hk = H[keep]; ids_k = [i for i, k in zip(ids, keep) if k]
    print(f'Included VMs: {int(keep.sum())} of {N} (excluded: missing hours {int(np.isnan(H).any(1).sum())}, '
          f'zero/constant training period {int(((~np.isnan(H).any(1)) & ~keep).sum())})')
    assert keep.sum() >= 50, 'fewer than 50 VMs pass the locked rules — STOP, paste output'
    lo, hi = Hk.min(), Hk.max(); Hs = ((Hk - lo) / (hi - lo)).astype(np.float32)          # global min-max, as ECW was released
    np.save(OUT_NPY, Hs); json.dump(ids_k, open(OUT_IDS, 'w'))
    srv_mean = Hs[:, :TR].mean(1); peak = Hs.max(1) / np.maximum(Hs.mean(1), 1e-9)
    rep.update({'cpu_target_index': int(cpu), 'rule_used': rule, 'n_included': int(keep.sum()), 'global_min': float(lo), 'global_max': float(hi),
                'server_mean_quantiles_5_25_50_75_95': np.percentile(srv_mean, [5, 25, 50, 75, 95]).round(4).tolist(),
                'peak_to_mean_median': float(np.median(peak))})
    json.dump(rep, open(OUT_J, 'w'), indent=2)
    print('Server-mean quantiles (scaled):', rep['server_mean_quantiles_5_25_50_75_95'], '| median peak-to-mean:', round(rep['peak_to_mean_median'], 2))
    print('Saved ->', OUT_NPY, f'shape {Hs.shape}', '|', OUT_J)
