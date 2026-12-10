"""Step 1 (root): generate your own dataset of link utilisation under varied routing."""
import argparse, json, os
import numpy as np
import mesh

ap = argparse.ArgumentParser()
ap.add_argument('--runs', type=int, default=12); ap.add_argument('--flows', type=int, default=40)
ap.add_argument('--gap', type=float, default=1.5)
a = ap.parse_args()
os.makedirs('data', exist_ok=True)
pols = ['spf', 'ecmp', 'random']              # diverse routing -> diverse load patterns
for s in range(a.runs):
    p = pols[s % len(pols)]
    print(f'run {s+1}/{a.runs}: policy={p} seed={s}', flush=True)
    u, c, rows, links = mesh.run(p, s, a.flows, a.gap)
    np.save(f'data/util_{p}_{s}.npy', u); np.save(f'data/commit_{p}_{s}.npy', c)
    json.dump([list(l) for l in links], open('data/links.json', 'w'))
    print(f'   saved {u.shape}, congested seconds={(u.max(axis=1) > mesh.CONG_THR).sum()}')
