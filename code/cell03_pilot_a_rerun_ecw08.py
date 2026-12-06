# Source: Colab notebook used for every result in the manuscript; this file is that cell unchanged
# except that notebook shell commands (lines starting with "!") are commented out.
# Run in Google Colab, in the order of the file numbers. Results go to /content/drive/MyDrive/FedForecastLB.

# Cell 3 — FedForecastLB pilot (a) rerun: FedAvg to convergence + fine-tune, same early-stop rule as local/central (v1)
import os, json, copy, time, numpy as np, torch, torch.nn as nn
from scipy.stats import wilcoxon

ROOT = '/content/drive/MyDrive/FedForecastLB'; RES = f'{ROOT}/results'
CK2  = f'{ROOT}/checkpoints/cell2_v1'                       # local / central results reused from Cell 2
CK   = f'{ROOT}/checkpoints/cell3_v1'; os.makedirs(CK, exist_ok=True)
SRC  = f'{ROOT}/data/ecw/ECW_08.npy'
C1J, C1N = f'{RES}/cell1_baselines_ecw08_v1.json', f'{RES}/cell1_baselines_ecw08_perserver_v1.npz'
OUT  = f'{RES}/cell3_pilot_a_rerun_ecw08_v1.json'
for p in (SRC, C1J, C1N): assert os.path.exists(p), f'missing {p}'
for s in (0, 1, 2):
    for m in ('local', 'central'): assert os.path.exists(f'{CK2}/s{s}_{m}.json'), f'missing Cell 2 result s{s}_{m}'
print('Cell 3 checkpoint dir:', CK, '| files:', len(os.listdir(CK)))

c1, c1n = json.load(open(C1J)), np.load(C1N)
Y = np.load(SRC, allow_pickle=False)[..., 0].astype(np.float32); N_SRV, T = Y.shape
TR, VA, W, SEEDS = 504, 576, 24, [0, 1, 2]
HID, LR, BS, E_LOCAL = 32, 1e-3, 32, 1
ROUNDS_MAX, PAT_R = 200, 10          # FedAvg: stop when val has not improved for 10 rounds
EP_FT, PAT_FT = 30, 5                # fine-tune: same rule as local-only in Cell 2
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; print('device:', dev)

class GRUF(nn.Module):
    def __init__(s):
        super().__init__(); s.gru = nn.GRU(1, HID, batch_first=True); s.head = nn.Linear(HID + 2, 1)
    def forward(s, x, tf):
        _, h = s.gru(x); return s.head(torch.cat([h[-1], tf], 1)).squeeze(1)

def windows(y, scale, t0, t1):
    idx = np.arange(max(t0, W), t1)
    xs = np.stack([y[t - W:t] for t in idx]) / scale
    hr = (idx % 24) / 24 * 2 * np.pi
    return (torch.tensor(xs).unsqueeze(-1), torch.tensor(np.stack([np.sin(hr), np.cos(hr)], 1), dtype=torch.float32),
            torch.tensor(y[idx] / scale))

def train_epochs(m, data, epochs, gen):
    xs, tf, ys = data; opt = torch.optim.Adam(m.parameters(), lr=LR); m.train()
    for _ in range(epochs):
        perm = torch.randperm(len(ys), generator=gen)
        for b in range(0, len(ys), BS):
            j = perm[b:b + BS]; opt.zero_grad()
            ((m(xs[j].to(dev), tf[j].to(dev)) - ys[j].to(dev)) ** 2).mean().backward(); opt.step()

@torch.no_grad()
def mse(m, d): m.eval(); return float(((m(d[0].to(dev), d[1].to(dev)) - d[2].to(dev)) ** 2).mean())
@torch.no_grad()
def predict(m, d): m.eval(); return m(d[0].to(dev), d[1].to(dev)).cpu().numpy()

def fit_es(m, tr, va, max_ep, patience, gen):
    best, state, bad, best_ep = mse(m, va), copy.deepcopy(m.state_dict()), 0, 0
    for ep in range(1, max_ep + 1):
        train_epochs(m, tr, 1, gen); v = mse(m, va)
        if v < best - 1e-7: best, state, bad, best_ep = v, copy.deepcopy(m.state_dict()), 0, ep
        else:
            bad += 1
            if bad >= patience: break
    m.load_state_dict(state); return best_ep

def metrics(yt, yh, peak):
    e = yh - yt; has = bool(peak.any())
    return {'mae': float(np.mean(np.abs(e))), 'rmse': float(np.sqrt(np.mean(e ** 2))),
            'peak_under_rate': float(np.mean(yh[peak] < yt[peak])) if has else float('nan'),
            'peak_under_mag': float(np.mean(np.maximum(yt[peak] - yh[peak], 0))) if has else float('nan')}

def avg_states(states, w):
    w = np.asarray(w, float) / np.sum(w)
    return {k: sum(wi * st[k].float() for wi, st in zip(w, states)) for k in states[0]}

stop_info = {}
for s in SEEDS:
    srv = np.array(c1['seeds'][str(s)]['servers'])
    scale = {i: float(Y[i, :TR].mean()) + 1e-6 for i in srv}
    D = {i: (windows(Y[i], scale[i], 0, TR), windows(Y[i], scale[i], TR, VA), windows(Y[i], scale[i], VA, T)) for i in srv}
    peak = {i: Y[i, VA:T] >= np.percentile(Y[i, :TR], 90) for i in srv}
    evaluate = lambda mf: {int(i): metrics(Y[i, VA:T], predict(mf(i), D[i][2]) * scale[i], peak[i]) for i in srv}

    # ---- FedAvg to convergence (resumable, per-round seeded)
    part_fa, ck = f'{CK}/s{s}_fedavg_conv.json', f'{CK}/s{s}_fedavg_conv_ckpt.pt'
    if os.path.exists(part_fa):
        print(f'[resume] seed {s} fedavg_conv done'); stop_info[s] = json.load(open(f'{CK}/s{s}_fedavg_conv_stop.json'))
    else:
        torch.manual_seed(s); g = GRUF().to(dev); local = GRUF().to(dev)
        if os.path.exists(ck):
            c = torch.load(ck); g.load_state_dict(c['state']); r0, best, best_state, best_r, hist = c['r'], c['best'], c['best_state'], c['best_r'], c['hist']
            print(f'[resume] seed {s} FedAvg from round {r0}')
        else:
            r0, best, best_state, best_r, hist = 0, float('inf'), None, 0, []
        t0 = time.time()
        for r in range(r0 + 1, ROUNDS_MAX + 1):
            gen = torch.Generator().manual_seed(s * 100000 + r)
            states, wts = [], []
            for i in srv:
                local.load_state_dict(g.state_dict()); train_epochs(local, D[i][0], E_LOCAL, gen)
                states.append(copy.deepcopy(local.state_dict())); wts.append(len(D[i][0][2]))
            g.load_state_dict(avg_states(states, wts))
            v = float(np.mean([mse(g, D[i][1]) for i in srv])); hist.append(v)
            if v < best - 1e-7: best, best_state, best_r = v, copy.deepcopy(g.state_dict()), r
            torch.save({'r': r, 'state': g.state_dict(), 'best': best, 'best_state': best_state, 'best_r': best_r, 'hist': hist}, ck)
            if r % 10 == 0: print(f'   seed {s} round {r:3d}  val MSE {v:.4f}  best r{best_r} {best:.4f}  ({time.time()-t0:.0f}s)')
            if r - best_r >= PAT_R: break
        stop_info[s] = {'stopped_round': r, 'best_round': best_r, 'best_val_mse': best, 'hit_max': r == ROUNDS_MAX}
        json.dump(stop_info[s], open(f'{CK}/s{s}_fedavg_conv_stop.json', 'w'))
        g.load_state_dict(best_state); torch.save(best_state, f'{CK}/s{s}_fedavg_conv_best.pt')
        json.dump(evaluate(lambda i: g), open(part_fa, 'w'))
        print(f'   seed {s} FedAvg: best round {best_r}, stopped {r}, val {best:.4f} -> saved')

    # ---- fine-tune from converged FedAvg (same early-stop rule as local-only)
    part_ft = f'{CK}/s{s}_fedavg_conv_ft.json'
    if os.path.exists(part_ft): print(f'[resume] seed {s} fedavg_conv_ft done'); continue
    best_state = torch.load(f'{CK}/s{s}_fedavg_conv_best.pt'); models, gen = {}, torch.Generator().manual_seed(s)
    for i in srv:
        m = GRUF().to(dev); m.load_state_dict(best_state); fit_es(m, D[i][0], D[i][1], EP_FT, PAT_FT, gen); models[i] = m
    json.dump(evaluate(lambda i: models[i]), open(part_ft, 'w')); print(f'   seed {s} fine-tune: saved')

# ---- summary (NaN-safe peak metrics) and pilot (a), threshold unchanged
SOURCES = {'local': CK2, 'central': CK2, 'fedavg_conv': CK, 'fedavg_conv_ft': CK}
rows = {'seasonal_naive_24h': [c1['seeds'][str(s)]['seasonal_naive_24h'] for s in SEEDS]}
for m, d in SOURCES.items():
    rows[m] = []
    for s in SEEDS:
        p = json.load(open(f'{d}/s{s}_{m}.json'))
        rows[m].append({k: float(np.nanmedian([v[k] for v in p.values()])) for k in ('mae', 'peak_under_rate', 'peak_under_mag')})
summary = {'stop_info': {str(k): v for k, v in stop_info.items()}}
print('\nFedAvg stopping:', {s: (v['best_round'], v['stopped_round'], 'HIT MAX' if v['hit_max'] else 'plateau') for s, v in stop_info.items()})
print(f'\n{"method":20s} {"median MAE (mean±SD, 3 seeds)":32s} {"peak under-rate":16s} {"peak under-mag"}')
for name, rs in rows.items():
    mae = np.array([r['mae'] for r in rs]); ur = np.nanmean([r['peak_under_rate'] for r in rs]); um = np.nanmean([r['peak_under_mag'] for r in rs])
    summary[name] = {'mae_per_seed': mae.tolist(), 'peak_under_rate': float(ur), 'peak_under_mag': float(um)}
    print(f'{name:20s} {mae.mean():.5f} ± {mae.std(ddof=1):.5f}{"":13s} {ur:.3f}{"":11s} {um:.5f}')

sn = np.array(summary['seasonal_naive_24h']['mae_per_seed']); ft = np.array(summary['fedavg_conv_ft']['mae_per_seed'])
gain, sd = float((sn - ft).mean()), float(ft.std(ddof=1))
ce = np.array(summary['central']['mae_per_seed'])
print(f'\nPilot (a): mean gain of FedAvg+FT over SN-24h = {gain:.5f}; seed SD of FedAvg+FT = {sd:.5f}')
print(f'Gap of FedAvg+FT to centralized (H4 preview): {float((ft - ce).mean()):.5f}')
for s in SEEDS:
    ft_s = np.array([v['mae'] for v in json.load(open(f'{CK}/s{s}_fedavg_conv_ft.json')).values()])
    sn_s = c1n[f's{s}_seasonal_naive_24h_mae']
    print(f'   seed {s}: paired Wilcoxon p = {wilcoxon(sn_s, ft_s).pvalue:.2e}; servers where FedAvg+FT beats SN: {int((ft_s < sn_s).sum())}/50')
summary['pilot_a'] = {'gain': gain, 'seed_sd': sd, 'pass': bool(gain > sd)}
print('PILOT (a):', 'PASS' if gain > sd else 'FAIL')
json.dump(summary, open(OUT, 'w'), indent=2); print('Saved ->', OUT)
