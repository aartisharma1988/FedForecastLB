# Source: Colab notebook used for every result in the manuscript; this file is that cell unchanged
# except that notebook shell commands (lines starting with "!") are commented out.
# Run in Google Colab, in the order of the file numbers. Results go to /content/drive/MyDrive/FedForecastLB.

# Cell 4 — FedForecastLB pilot (b) prep: regenerate and save per-hour test forecasts on ECW-08 (v1)
import os, json, copy, numpy as np, torch, torch.nn as nn

ROOT = '/content/drive/MyDrive/FedForecastLB'; RES = f'{ROOT}/results'
CK3  = f'{ROOT}/checkpoints/cell3_v1'
FC   = f'{ROOT}/forecasts/cell4_v1'; os.makedirs(FC, exist_ok=True)
SRC  = f'{ROOT}/data/ecw/ECW_08.npy'; C1J = f'{RES}/cell1_baselines_ecw08_v1.json'
for p in [SRC, C1J] + [f'{CK3}/s{s}_fedavg_conv_best.pt' for s in (0, 1, 2)]:
    assert os.path.exists(p), f'missing {p}'
print('forecast dir:', FC, '| files:', sorted(os.listdir(FC)))

c1 = json.load(open(C1J))
Y = np.load(SRC, allow_pickle=False)[..., 0].astype(np.float32); N_SRV, T = Y.shape
TR, VA, W, SEEDS = 504, 576, 24, [0, 1, 2]
HID, LR, BS, EP_FT, PAT_FT = 32, 1e-3, 32, 30, 5            # identical to Cell 3
dev = 'cpu'                                                  # CPU keeps the refit identical to Cell 3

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
            ((m(xs[j], tf[j]) - ys[j]) ** 2).mean().backward(); opt.step()

@torch.no_grad()
def mse(m, d): m.eval(); return float(((m(d[0], d[1]) - d[2]) ** 2).mean())
@torch.no_grad()
def predict(m, d): m.eval(); return m(d[0], d[1]).numpy()

def fit_es(m, tr, va, max_ep, patience, gen):
    best, state, bad = mse(m, va), copy.deepcopy(m.state_dict()), 0
    for ep in range(1, max_ep + 1):
        train_epochs(m, tr, 1, gen); v = mse(m, va)
        if v < best - 1e-7: best, state, bad = v, copy.deepcopy(m.state_dict()), 0
        else:
            bad += 1
            if bad >= patience: break
    m.load_state_dict(state)

idx = np.arange(VA, T)
for s in SEEDS:
    out = f'{FC}/s{s}_test_forecasts.npz'
    if os.path.exists(out): print(f'[resume] seed {s} forecasts already saved'); continue
    srv = np.array(c1['seeds'][str(s)]['servers'])
    scale = {i: float(Y[i, :TR].mean()) + 1e-6 for i in srv}
    best_state = torch.load(f'{CK3}/s{s}_fedavg_conv_best.pt'); gen = torch.Generator().manual_seed(s)
    P_ft = np.zeros((len(srv), T - VA), dtype=np.float32)
    for k, i in enumerate(srv):
        tr, va, te = windows(Y[i], scale[i], 0, TR), windows(Y[i], scale[i], TR, VA), windows(Y[i], scale[i], VA, T)
        m = GRUF(); m.load_state_dict(best_state); fit_es(m, tr, va, EP_FT, PAT_FT, gen)
        P_ft[k] = predict(m, te) * scale[i]
    Yt = Y[srv][:, VA:T]
    mae_new = float(np.median(np.abs(P_ft - Yt).mean(1)))
    mae_c3  = float(np.median([v['mae'] for v in json.load(open(f'{CK3}/s{s}_fedavg_conv_ft.json')).values()]))
    print(f'seed {s}: refit median MAE {mae_new:.6f} vs Cell 3 {mae_c3:.6f}  (diff {abs(mae_new - mae_c3):.2e})')
    np.savez(out, servers=srv, hours=idx, y_true=Yt,
             last_value=Y[srv][:, idx - 1], seasonal_naive_24h=Y[srv][:, idx - 24], fedavg_ft=P_ft,
             y_train_max=Y[srv, :TR].max(1))
    print(f'   saved -> {out}')
print('forecast files:', sorted(os.listdir(FC)))
