# Source: Colab notebook used for every result in the manuscript; this file is that cell unchanged
# except that notebook shell commands (lines starting with "!") are commented out.
# Run in Google Colab, in the order of the file numbers. Results go to /content/drive/MyDrive/FedForecastLB.

# Cell 9 — FedForecastLB v3 discovery (ECW-08): faster FedAvg (E=5, BS=128, LR=3e-3), MSE vs pinball-0.9, + fine-tune; saves forecasts (v1)
import os, json, copy, time, numpy as np, torch, torch.nn as nn
from google.colab import drive
drive.mount('/content/drive')

ROOT = '/content/drive/MyDrive/FedForecastLB'; RES = f'{ROOT}/results'
CK  = f'{ROOT}/checkpoints/cell9_v1'; os.makedirs(CK, exist_ok=True)
FC9 = f'{ROOT}/forecasts/cell9_v1';   os.makedirs(FC9, exist_ok=True)
SRC, C1J = f'{ROOT}/data/ecw/ECW_08.npy', f'{RES}/cell1_baselines_ecw08_v1.json'
OUT = f'{RES}/cell9_discovery_forecasters_ecw08_v1.json'
for p in (SRC, C1J): assert os.path.exists(p), f'missing {p}'
print('ckpt files:', len(os.listdir(CK)), '| forecast files:', sorted(os.listdir(FC9)))

c1 = json.load(open(C1J))
Y = np.load(SRC, allow_pickle=False)[..., 0].astype(np.float32); N_SRV, T = Y.shape
TR, VA, W, SEEDS = 504, 576, 24, [0, 1, 2]
HID, LR, BS, E_LOCAL, ROUNDS_MAX, PAT_R, EP_FT, PAT_FT = 32, 3e-3, 128, 5, 100, 10, 30, 5
LOSSES = {'mse': None, 'pin90': 0.9}
dev = 'cpu'; torch.set_num_threads(max(1, os.cpu_count()))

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

def loss_fn(pred, y, q):
    if q is None: return ((pred - y) ** 2).mean()
    e = y - pred; return torch.maximum(q * e, (q - 1) * e).mean()      # pinball: under-prediction weighted by q

def train_epochs(m, data, epochs, gen, q):
    xs, tf, ys = data; opt = torch.optim.Adam(m.parameters(), lr=LR); m.train()
    for _ in range(epochs):
        perm = torch.randperm(len(ys), generator=gen)
        for b in range(0, len(ys), BS):
            j = perm[b:b + BS]; opt.zero_grad(); loss_fn(m(xs[j], tf[j]), ys[j], q).backward(); opt.step()

@torch.no_grad()
def evalloss(m, d, q): m.eval(); return float(loss_fn(m(d[0], d[1]), d[2], q))
@torch.no_grad()
def predict(m, d): m.eval(); return m(d[0], d[1]).numpy()

def fit_es(m, tr, va, max_ep, pat, gen, q):
    best, state, bad = evalloss(m, va, q), copy.deepcopy(m.state_dict()), 0
    for ep in range(1, max_ep + 1):
        train_epochs(m, tr, 1, gen, q); v = evalloss(m, va, q)
        if v < best - 1e-7: best, state, bad = v, copy.deepcopy(m.state_dict()), 0
        else:
            bad += 1
            if bad >= pat: break
    m.load_state_dict(state)

def avg_states(states, w):
    w = np.asarray(w, float) / np.sum(w)
    return {k: sum(wi * st[k].float() for wi, st in zip(w, states)) for k in states[0]}

idx_te = np.arange(VA, T); stop = {}
for s in SEEDS:
    srv = np.array(c1['seeds'][str(s)]['servers'])
    scale = {i: float(Y[i, :TR].mean()) + 1e-6 for i in srv}
    D = {i: (windows(Y[i], scale[i], 0, TR), windows(Y[i], scale[i], TR, VA), windows(Y[i], scale[i], VA, T)) for i in srv}
    for ln, q in LOSSES.items():
        tag = f's{s}_{ln}'; out_npz = f'{FC9}/{tag}_forecasts.npz'
        if os.path.exists(out_npz):
            print(f'[resume] {tag} done'); stop[tag] = json.load(open(f'{CK}/{tag}_stop.json')); continue
        ck = f'{CK}/{tag}_ckpt.pt'; torch.manual_seed(s); g = GRUF(); local = GRUF()
        if os.path.exists(ck):
            c = torch.load(ck); g.load_state_dict(c['state']); r0, best, best_state, best_r = c['r'], c['best'], c['best_state'], c['best_r']
            print(f'[resume] {tag} FedAvg from round {r0}')
        else:
            r0, best, best_state, best_r = 0, float('inf'), None, 0
        t0 = time.time(); r = r0
        for r in range(r0 + 1, ROUNDS_MAX + 1):
            gen = torch.Generator().manual_seed(s * 100000 + r)
            states, wts = [], []
            for i in srv:
                local.load_state_dict(g.state_dict()); train_epochs(local, D[i][0], E_LOCAL, gen, q)
                states.append(copy.deepcopy(local.state_dict())); wts.append(len(D[i][0][2]))
            g.load_state_dict(avg_states(states, wts))
            v = float(np.mean([evalloss(g, D[i][1], q) for i in srv]))
            if v < best - 1e-7: best, best_state, best_r = v, copy.deepcopy(g.state_dict()), r
            torch.save({'r': r, 'state': g.state_dict(), 'best': best, 'best_state': best_state, 'best_r': best_r}, ck)
            if r % 10 == 0: print(f'   {tag} round {r:3d}  val loss {v:.5f}  best r{best_r} {best:.5f}  ({time.time()-t0:.0f}s)')
            if r - best_r >= PAT_R: break
        stop[tag] = {'best_round': best_r, 'stopped_round': r, 'hit_max': r == ROUNDS_MAX and r - best_r < PAT_R}
        json.dump(stop[tag], open(f'{CK}/{tag}_stop.json', 'w'))
        g.load_state_dict(best_state)
        P_fa = np.stack([predict(g, D[i][2]) * scale[i] for i in srv])
        gen = torch.Generator().manual_seed(s); P_ft = []
        for i in srv:
            m = GRUF(); m.load_state_dict(best_state); fit_es(m, D[i][0], D[i][1], EP_FT, PAT_FT, gen, q)
            P_ft.append(predict(m, D[i][2]) * scale[i])
        np.savez(out_npz, servers=srv, hours=idx_te, y_true=Y[srv][:, VA:T], fedavg=P_fa, fedavg_ft=np.stack(P_ft),
                 last_value=Y[srv][:, idx_te - 1], seasonal_naive_24h=Y[srv][:, idx_te - 24], y_train_max=Y[srv, :TR].max(1))
        print(f'   {tag}: FedAvg best r{best_r} (stopped r{r}) -> forecasts saved ({time.time()-t0:.0f}s)')

# ---- discovery summary (forecast side only; simulators run in Cell 10)
def stats(P, Yt, ymax_tr):
    e = P - Yt; nb = e.mean(1)
    peak = Yt >= np.percentile(Yt, 90, axis=1, keepdims=True)
    return {'median_mae': float(np.median(np.abs(e).mean(1))), 'mean_signed_err': float(e.mean()),
            'node_bias_share': float((nb ** 2).mean() / (e ** 2).mean()),
            'peak_under_mag': float(np.mean(np.maximum(-e[peak], 0)))}
summary = {'config': {'E_local': E_LOCAL, 'BS': BS, 'LR': LR, 'rounds_max': ROUNDS_MAX}, 'stop': stop}
print(f'\n{"forecaster":22s} {"median MAE":>12s} {"signed err":>12s} {"bias share":>12s} {"peak under":>12s}   (mean of 3 seeds)')
rows = {}
for name, key, ln in [('seasonal_naive_24h', 'seasonal_naive_24h', 'mse'), ('reactive_last_hour', 'last_value', 'mse'),
                      ('fedavg_mse', 'fedavg', 'mse'), ('fedavg_ft_mse', 'fedavg_ft', 'mse'),
                      ('fedavg_pin90', 'fedavg', 'pin90'), ('fedavg_ft_pin90', 'fedavg_ft', 'pin90')]:
    per = []
    for s in SEEDS:
        F = np.load(f'{FC9}/s{s}_{ln}_forecasts.npz'); per.append(stats(F[key], F['y_true'], F['y_train_max']))
    rows[name] = {k: [p[k] for p in per] for k in per[0]}
    m = {k: np.mean(v) for k, v in rows[name].items()}
    print(f'{name:22s} {m["median_mae"]:12.5f} {m["mean_signed_err"]:12.5f} {m["node_bias_share"]:12.3f} {m["peak_under_mag"]:12.5f}')
summary['forecasters'] = rows
print('\nFedAvg stopping:', {k: (v['best_round'], v['stopped_round'], 'HIT MAX' if v['hit_max'] else 'plateau') for k, v in stop.items()})
json.dump(summary, open(OUT, 'w'), indent=2); print('Saved ->', OUT)
