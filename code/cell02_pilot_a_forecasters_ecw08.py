# Source: Colab notebook used for every result in the manuscript; this file is that cell unchanged
# except that notebook shell commands (lines starting with "!") are commented out.
# Run in Google Colab, in the order of the file numbers. Results go to /content/drive/MyDrive/FedForecastLB.

# Cell 2 — FedForecastLB pilot (a): local / centralized / FedAvg / FedAvg+fine-tune GRU on ECW-08 (v1)
import os, json, copy, time, numpy as np, torch, torch.nn as nn
from scipy.stats import wilcoxon

ROOT = '/content/drive/MyDrive/FedForecastLB'; RES = f'{ROOT}/results'
CK   = f'{ROOT}/checkpoints/cell2_v1'; os.makedirs(CK, exist_ok=True)
SRC  = f'{ROOT}/data/ecw/ECW_08.npy'
C1J, C1N = f'{RES}/cell1_baselines_ecw08_v1.json', f'{RES}/cell1_baselines_ecw08_perserver_v1.npz'
OUT  = f'{RES}/cell2_forecasters_ecw08_v1.json'
for p in (SRC, C1J, C1N): assert os.path.exists(p), f'missing {p}'
print('checkpoint dir:', CK, '| files:', len(os.listdir(CK)))

c1, c1n = json.load(open(C1J)), np.load(C1N)
Y = np.load(SRC, allow_pickle=False)[..., 0].astype(np.float32)
N_SRV, T = Y.shape
TR, VA, W, SEEDS = 504, 576, 24, [0, 1, 2]
HID, LR, BS, ROUNDS, E_LOCAL, EP_MAX, EP_FT, PATIENCE = 32, 1e-3, 32, 30, 1, 30, 5, 5
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; print('device:', dev)

class GRUF(nn.Module):
    def __init__(s):
        super().__init__(); s.gru = nn.GRU(1, HID, batch_first=True); s.head = nn.Linear(HID + 2, 1)
    def forward(s, x, tf):
        _, h = s.gru(x); return s.head(torch.cat([h[-1], tf], 1)).squeeze(1)

def windows(y, scale, t0, t1):
    idx = np.arange(max(t0, W), t1)                            # target t uses y[t-W:t] only
    xs = np.stack([y[t - W:t] for t in idx]) / scale
    hr = (idx % 24) / 24 * 2 * np.pi                           # hour wraps every 24 steps (Cell 1 check)
    return (torch.tensor(xs).unsqueeze(-1), torch.tensor(np.stack([np.sin(hr), np.cos(hr)], 1), dtype=torch.float32),
            torch.tensor(y[idx] / scale))

def cat(ds): return tuple(torch.cat([d[k] for d in ds]) for k in range(3))

def train_epochs(m, data, epochs, gen):
    xs, tf, ys = data; opt = torch.optim.Adam(m.parameters(), lr=LR); m.train()
    for _ in range(epochs):
        perm = torch.randperm(len(ys), generator=gen)
        for b in range(0, len(ys), BS):
            j = perm[b:b + BS]; opt.zero_grad()
            loss = ((m(xs[j].to(dev), tf[j].to(dev)) - ys[j].to(dev)) ** 2).mean(); loss.backward(); opt.step()

@torch.no_grad()
def mse(m, d): m.eval(); return float(((m(d[0].to(dev), d[1].to(dev)) - d[2].to(dev)) ** 2).mean())
@torch.no_grad()
def predict(m, d): m.eval(); return m(d[0].to(dev), d[1].to(dev)).cpu().numpy()

def fit_es(m, tr, va, max_ep, gen):
    best, state, bad, best_ep = mse(m, va), copy.deepcopy(m.state_dict()), 0, 0
    for ep in range(1, max_ep + 1):
        train_epochs(m, tr, 1, gen); v = mse(m, va)
        if v < best - 1e-7: best, state, bad, best_ep = v, copy.deepcopy(m.state_dict()), 0, ep
        else:
            bad += 1
            if bad >= PATIENCE: break
    m.load_state_dict(state); return best_ep

def metrics(yt, yh, peak):
    e = yh - yt
    return {'mae': float(np.mean(np.abs(e))), 'rmse': float(np.sqrt(np.mean(e ** 2))),
            'peak_under_rate': float(np.mean(yh[peak] < yt[peak])),
            'peak_under_mag': float(np.mean(np.maximum(yt[peak] - yh[peak], 0)))}

def avg_states(states, w):
    w = np.asarray(w, float) / np.sum(w)
    return {k: sum(wi * st[k].float() for wi, st in zip(w, states)) for k in states[0]}

METHODS = ['local', 'central', 'fedavg', 'fedavg_ft']
for s in SEEDS:
    srv = np.array(c1['seeds'][str(s)]['servers'])
    scale = {i: float(Y[i, :TR].mean()) + 1e-6 for i in srv}
    D = {i: (windows(Y[i], scale[i], 0, TR), windows(Y[i], scale[i], TR, VA), windows(Y[i], scale[i], VA, T)) for i in srv}
    peak = {i: Y[i, VA:T] >= np.percentile(Y[i, :TR], 90) for i in srv}
    def evaluate(model_for):                               # per-server metrics in original units
        return {int(i): metrics(Y[i, VA:T], predict(model_for(i), D[i][2]) * scale[i], peak[i]) for i in srv}

    # ---- sanity (Stage 4): loss at init and gradient of every branch
    torch.manual_seed(s); m0 = GRUF().to(dev)
    va_all = cat([D[i][1] for i in srv]); init = mse(m0, va_all)
    print(f'\n[seed {s}] init val MSE (scaled) = {init:.4f}  (expected ~E[y^2] ≈ {float((va_all[2]**2).mean()):.4f})')
    m0.train(); l = ((m0(va_all[0][:64].to(dev), va_all[1][:64].to(dev)) - va_all[2][:64].to(dev)) ** 2).mean(); l.backward()
    print('   grad norms:', {n: round(float(p.grad.norm()), 5) for n, p in m0.named_parameters()})

    for meth in METHODS:
        part = f'{CK}/s{s}_{meth}.json'
        if os.path.exists(part): print(f'[resume] seed {s} {meth} done'); continue
        t0 = time.time(); gen = torch.Generator().manual_seed(s)
        if meth == 'local':
            models = {}
            for i in srv:
                torch.manual_seed(s * 10000 + int(i)); m = GRUF().to(dev)
                fit_es(m, D[i][0], D[i][1], EP_MAX, gen); models[i] = m
            res = evaluate(lambda i: models[i])
        elif meth == 'central':
            torch.manual_seed(s); m = GRUF().to(dev)
            ep = fit_es(m, cat([D[i][0] for i in srv]), va_all, EP_MAX, gen); print(f'   central best epoch {ep}')
            res = evaluate(lambda i: m)
        elif meth == 'fedavg':
            ck = f'{CK}/s{s}_fedavg_ckpt.pt'; torch.manual_seed(s); g = GRUF().to(dev)
            if os.path.exists(ck):
                c = torch.load(ck); g.load_state_dict(c['state']); r0, best, best_state, best_r = c['r'], c['best'], c['best_state'], c['best_r']
                print(f'   [resume] FedAvg from round {r0}')
            else:
                r0, best, best_state, best_r = 0, float('inf'), None, 0
            local = GRUF().to(dev)
            for r in range(r0 + 1, ROUNDS + 1):
                states, wts = [], []
                for i in srv:
                    local.load_state_dict(g.state_dict()); train_epochs(local, D[i][0], E_LOCAL, gen)
                    states.append(copy.deepcopy(local.state_dict())); wts.append(len(D[i][0][2]))
                g.load_state_dict(avg_states(states, wts))
                v = float(np.mean([mse(g, D[i][1]) for i in srv]))
                if v < best: best, best_state, best_r = v, copy.deepcopy(g.state_dict()), r
                torch.save({'r': r, 'state': g.state_dict(), 'best': best, 'best_state': best_state, 'best_r': best_r}, ck)
                if r % 5 == 0: print(f'   round {r:2d}  mean val MSE {v:.4f}  (best r{best_r} {best:.4f})')
            g.load_state_dict(best_state); torch.save(best_state, f'{CK}/s{s}_fedavg_best.pt')
            res = evaluate(lambda i: g)
        elif meth == 'fedavg_ft':
            best_state = torch.load(f'{CK}/s{s}_fedavg_best.pt'); models = {}
            for i in srv:
                m = GRUF().to(dev); m.load_state_dict(best_state)
                fit_es(m, D[i][0], D[i][1], EP_FT, gen); models[i] = m
            res = evaluate(lambda i: models[i])
        json.dump(res, open(part, 'w')); print(f'   seed {s} {meth}: saved ({time.time()-t0:.0f}s)')

# ---- summary and pilot condition (a)
summary = {}
print(f'\n{"method":20s} {"median MAE (mean±SD, 3 seeds)":32s} {"peak under-rate":16s} {"peak under-mag"}')
rows = {'seasonal_naive_24h': [c1['seeds'][str(s)]['seasonal_naive_24h'] for s in SEEDS]}
for meth in METHODS:
    per = [json.load(open(f'{CK}/s{s}_{meth}.json')) for s in SEEDS]
    rows[meth] = [{k: float(np.median([v[k] for v in p.values()])) for k in ('mae', 'peak_under_rate', 'peak_under_mag')} for p in per]
for name, rs in rows.items():
    m = np.array([r['mae'] for r in rs]); ur = np.mean([r['peak_under_rate'] for r in rs]); um = np.mean([r['peak_under_mag'] for r in rs])
    summary[name] = {'mae_per_seed': m.tolist(), 'peak_under_rate': float(ur), 'peak_under_mag': float(um)}
    print(f'{name:20s} {m.mean():.5f} ± {m.std(ddof=1):.5f}{"":13s} {ur:.3f}{"":11s} {um:.5f}')

sn = np.array(summary['seasonal_naive_24h']['mae_per_seed']); ft = np.array(summary['fedavg_ft']['mae_per_seed'])
gain, sd = float((sn - ft).mean()), float(ft.std(ddof=1))
print(f'\nPilot (a): mean gain of FedAvg+FT over seasonal-naive-24h = {gain:.5f}; seed SD of FedAvg+FT = {sd:.5f}')
for s in SEEDS:
    ft_s = np.array([v['mae'] for v in json.load(open(f'{CK}/s{s}_fedavg_ft.json')).values()])
    p = wilcoxon(c1n[f's{s}_seasonal_naive_24h_mae'], ft_s).pvalue
    print(f'   seed {s}: per-server paired Wilcoxon (SN-24h vs FedAvg+FT) p = {p:.2e}')
summary['pilot_a'] = {'gain': gain, 'seed_sd': sd, 'pass': bool(gain > sd)}
print('PILOT (a):', 'PASS' if gain > sd else 'FAIL')
json.dump(summary, open(OUT, 'w'), indent=2); print('Saved ->', OUT)
