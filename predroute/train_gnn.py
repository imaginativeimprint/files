"""Step 2 (no root): train the GNN to predict utilisation h seconds ahead; compare with baselines."""
import argparse, glob, json
import numpy as np, torch
from sklearn.metrics import f1_score
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
import gnn

ap = argparse.ArgumentParser()
ap.add_argument('--k', type=int, default=5); ap.add_argument('--horizon', type=int, default=3)
ap.add_argument('--epochs', type=int, default=60); ap.add_argument('--thr', type=float, default=0.8)
a = ap.parse_args()
links = [tuple(l) for l in json.load(open('data/links.json'))]
ei = gnn.build_edge_index(links)
import os
seed_of = lambda f: int(f.split('_')[-1].split('.')[0])
files = sorted([f for f in glob.glob('data/util_*.npy') if os.path.exists(f.replace('util_', 'commit_'))], key=seed_of)
print(len(files), 'runs with committed-load data (runs without it are skipped); split by seed so every split mixes policies')
assert len(files) >= 4, 'collect more runs first'
n = len(files); tr, va, te = files[:int(n * .7)], files[int(n * .7):int(n * .85)], files[int(n * .85):]
if not va: va = tr[-1:]; tr = tr[:-1]
if not te: te = va


def windows(f, k, h):
    u = np.load(f).astype(np.float32); c = np.load(f.replace('util_', 'commit_')).astype(np.float32)
    ts = range(k - 1, len(u) - h)
    X = [np.concatenate([u[t - k + 1:t + 1].T, c[t][:, None]], axis=1) for t in ts]   # [L, k+1]
    Y = [u[t + h] for t in ts]
    return np.array(X), np.array(Y)


def ds(fs):
    X, Y = zip(*[windows(f, a.k, a.horizon) for f in fs]); X, Y = np.concatenate(X), np.concatenate(Y)
    return X, Y, [Data(x=torch.from_numpy(x), edge_index=ei, y=torch.from_numpy(y)) for x, y in zip(X, Y)]


Xtr, Ytr, dtr = ds(tr); Xva, Yva, dva = ds(va); Xte, Yte, dte = ds(te)
print(f'train {len(dtr)}  val {len(dva)}  test {len(dte)} samples | horizon {a.horizon}s | congestion rate in test {(Yte > a.thr).mean():.3f}')
model = gnn.LinkLoadGNN(a.k + 1); opt = torch.optim.Adam(model.parameters(), 1e-3)
best, bs = 1e9, None
for ep in range(a.epochs):
    model.train()
    for b in DataLoader(dtr, batch_size=64, shuffle=True):
        opt.zero_grad(); loss = torch.nn.functional.mse_loss(model(b.x, b.edge_index), b.y); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        v = np.mean([torch.nn.functional.l1_loss(model(b.x, b.edge_index), b.y).item() for b in DataLoader(dva, batch_size=64)])
    if v < best: best, bs = v, {k_: x.clone() for k_, x in model.state_dict().items()}
    if ep % 10 == 0: print(f'epoch {ep} val MAE {v:.4f}')
model.load_state_dict(bs); model.eval()


def pred(X):
    with torch.no_grad():
        return np.concatenate([model(b.x, b.edge_index).numpy() for b in DataLoader([Data(x=torch.from_numpy(x), edge_index=ei) for x in X], batch_size=64)])


P = pred(Xte); y = Yte.reshape(-1); k = a.k
res = {'GNN (util lags + committed load)': P,
       'Persistence (last util)': Xte[:, :, k - 1].reshape(-1),
       'Committed load only (no ML)': Xte[:, :, k].reshape(-1),
       'Moving average': Xte[:, :, :k].mean(-1).reshape(-1)}
print(f'\nTEST  (k={k}, horizon={a.horizon}s, congestion = util > {a.thr})')
for name, p in res.items():
    print(f'{name:34s} MAE {np.abs(p - y).mean():.4f}   congestion-F1 {f1_score(y > a.thr, p > a.thr, zero_division=0):.3f}')
gnn.save('model.pt', model, a.k, a.horizon, links); print('saved model.pt')
