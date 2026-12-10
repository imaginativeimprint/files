"""Step 3 (root): compare routing policies on identical traffic."""
import argparse, json, os
import numpy as np, pandas as pd
import mesh

ap = argparse.ArgumentParser()
ap.add_argument('--policies', nargs='+', default=['spf', 'ecmp', 'leastload', 'commitload', 'gnn'])
ap.add_argument('--seeds', type=int, default=10); ap.add_argument('--first_seed', type=int, default=100)
ap.add_argument('--flows', type=int, default=40); ap.add_argument('--gap', type=float, default=1.5)
ap.add_argument('--live', action='store_true', help='write live.json for dashboard.html')
a = ap.parse_args()
os.makedirs('results', exist_ok=True)
bundle = None
if 'gnn' in a.policies:
    import gnn; bundle = gnn.load('model.pt')
frows, srows, index = [], [], []
for s in range(a.first_seed, a.first_seed + a.seeds):          # seeds not used in training
    for p in a.policies:
        print(f'seed {s} policy {p}', flush=True)
        fr = []
        u, _, rows, links = mesh.run(p, s, a.flows, a.gap, bundle, live='live.json' if a.live else None, frames_out=fr)
        json.dump(dict(policy=p, seed=s, links=[list(l) for l in links], frames=fr), open(f'results/frames_{p}_{s}.json', 'w'))
        index.append(dict(policy=p, seed=s, file=f'frames_{p}_{s}.json')); json.dump(index, open('results/index.json', 'w'))
        d = pd.DataFrame(rows); frows.append(d)
        srows.append(dict(policy=p, seed=s, congested_sec=int((u.max(axis=1) > mesh.CONG_THR).sum()),
                          mean_max_util=u.max(axis=1).mean(), thr=d.thr.mean(), loss=d.loss.mean(),
                          jitter=d.jitter.mean(), rtt=d.rtt.mean()))
        pd.concat(frows).to_csv('results/flows.csv', index=False); pd.DataFrame(srows).to_csv('results/summary.csv', index=False)
