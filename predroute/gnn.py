"""GNN over the 'link graph': node = directed link, edge = links sharing a switch."""
import numpy as np, torch, torch.nn as nn
from torch_geometric.nn import SAGEConv


def build_edge_index(links):
    e = [(i, j) for i, (a, b) in enumerate(links) for j, (c, d) in enumerate(links) if i != j and {a, b} & {c, d}]
    return torch.tensor(e, dtype=torch.long).t().contiguous()


class LinkLoadGNN(nn.Module):
    def __init__(self, in_dim, hid=64):
        super().__init__()
        self.c1, self.c2 = SAGEConv(in_dim, hid), SAGEConv(hid, hid)
        self.head = nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, 1))

    def forward(self, x, edge_index):
        h = torch.relu(self.c1(x, edge_index)); h = torch.relu(self.c2(h, edge_index))
        return self.head(h).squeeze(-1)        # predicted next-second utilisation of every link


def save(path, model, k, h, links):
    torch.save({'state': model.state_dict(), 'k': k, 'h': h, 'links': [list(l) for l in links]}, path)


def load(path):
    ck = torch.load(path, map_location='cpu')
    m = LinkLoadGNN(ck['k'] + 1); m.load_state_dict(ck['state']); m.eval()     # k lagged utilisations + committed load
    return {'model': m, 'k': ck['k'], 'h': ck.get('h', 1), 'ei': build_edge_index([tuple(l) for l in ck['links']])}


@torch.no_grad()
def predict(bundle, hist, commit, n_links):
    k = bundle['k']; w = np.zeros((k, n_links), dtype=np.float32)
    tail = np.array(hist[-k:], dtype=np.float32)
    if len(tail): w[k - len(tail):] = tail
    x = np.concatenate([w.T, np.asarray(commit, dtype=np.float32)[:, None]], axis=1)      # [L, k+1]
    out = bundle['model'](torch.from_numpy(x), bundle['ei']).numpy()
    return np.clip(out, 0, None).tolist()
