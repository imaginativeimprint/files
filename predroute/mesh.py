"""PredRoute-X core: 3x3 Mininet mesh, flow installer, traffic generator, policies, runner.
Run Mininet scripts as root:  sudo ./venv/bin/python <script>.py"""
import json, os, random, re, shutil, subprocess, time
from itertools import islice
import numpy as np
import networkx as nx

N, BW, HBW, DELAY = 3, 10, 100, '2ms'        # grid size, inter-switch Mbps, host-link Mbps, link delay
CONG_THR = 0.8                                 # "micro-congestion" = a link above 80% utilisation in a 1 s window


def make_net():
    from mininet.net import Mininet
    from mininet.link import TCLink
    from mininet.node import OVSSwitch
    from mininet.topo import Topo

    class Mesh(Topo):
        def build(self):
            sw = {}
            for r in range(N):
                for c in range(N):
                    i = r * N + c + 1
                    sw[(r, c)] = self.addSwitch(f's{i}')
                    h = self.addHost(f'h{i}', ip=f'10.0.0.{i}/24')
                    self.addLink(h, sw[(r, c)], bw=HBW)
            for r in range(N):
                for c in range(N):
                    if c < N - 1: self.addLink(sw[(r, c)], sw[(r, c + 1)], bw=BW, delay=DELAY)
                    if r < N - 1: self.addLink(sw[(r, c)], sw[(r + 1, c)], bw=BW, delay=DELAY)

    net = Mininet(topo=Mesh(), link=TCLink, controller=None, switch=OVSSwitch, autoSetMacs=True)
    net.start()
    net.staticArp()                            # no ARP broadcasts -> no storms in the mesh
    return net


class Fabric:
    """Tables built from a running Mininet net: switch graph, ports, interfaces, directed link order."""
    def __init__(self, net):
        self.G = nx.Graph(); self.port = {}; self.intf = {}; self.hport = {}
        for l in net.links:
            a, b = l.intf1, l.intf2
            na, nb = a.node.name, b.node.name
            if na.startswith('s') and nb.startswith('s'):
                self.G.add_edge(na, nb)
                self.port[(na, nb)] = a.node.ports[a]; self.intf[(na, nb)] = a.name
                self.port[(nb, na)] = b.node.ports[b]; self.intf[(nb, na)] = b.name
            else:
                s = a if na.startswith('s') else b
                self.hport[s.node.name] = s.node.ports[s]
        self.links = sorted(self.port)         # fixed directed-link order used everywhere

    def read_tx(self):
        out = []
        for l in self.links:
            with open(f'/sys/class/net/{self.intf[l]}/statistics/tx_bytes') as f:
                out.append(int(f.read()))
        return out

    def install(self, path, src, dst, hard):
        sip, dip = f'10.0.0.{src}', f'10.0.0.{dst}'
        for pth, a, b in ((path, sip, dip), (path[::-1], dip, sip)):
            for i, u in enumerate(pth):
                out = self.port[(u, pth[i + 1])] if i < len(pth) - 1 else self.hport[u]
                subprocess.run(['ovs-ofctl', 'add-flow', u,
                                f'priority=100,hard_timeout={hard},ip,nw_src={a},nw_dst={b},actions=output:{out}'],
                               check=True, stdout=subprocess.DEVNULL)


def schedule(seed, n_flows=40, gap=1.5, rate=(2, 6), dur=(8, 20)):
    """Same seed -> same flows for every policy (fair comparison)."""
    rnd = random.Random(seed); t = 0.0; flows = []
    for i in range(n_flows):
        t += rnd.expovariate(1 / gap)
        s, d = rnd.sample(range(1, N * N + 1), 2)
        flows.append(dict(id=i, t=round(t, 2), src=s, dst=d, rate=round(rnd.uniform(*rate), 1), dur=int(rnd.uniform(*dur))))
    return flows


def commit_vec(active, now, n_links):
    """Committed load per directed link = sum of requested rates of flows currently routed over it (as fraction of BW)."""
    v = [0.0] * n_links
    for a in active:
        if a['end'] > now:
            for i in a['idx']:
                v[i] += a['rate'] / BW
    return v


def predict_load(bundle, hist, commit, n_links):
    import gnn
    return gnn.predict(bundle, hist, commit, n_links)


def choose(policy, fab, f, hist, bundle=None, rnd=random, commit=None):
    a, b = f's{f["src"]}', f's{f["dst"]}'
    if policy == 'spf':
        return nx.shortest_path(fab.G, a, b)
    if policy == 'ecmp':
        ps = list(nx.all_shortest_paths(fab.G, a, b))
        return ps[(f['id'] * 7 + f['src']) % len(ps)]
    cands = list(islice(nx.shortest_simple_paths(fab.G, a, b), 4))
    if policy == 'random':
        return rnd.choice(cands)
    L = len(fab.links)
    cur = hist[-1] if hist else [0.0] * L
    commit = commit if commit is not None else [0.0] * L
    if policy == 'leastload':   load = cur                                   # reactive: measured utilisation only
    elif policy == 'commitload': load = [max(c, m) for c, m in zip(cur, commit)]   # strong non-ML baseline
    else:                       load = predict_load(bundle, hist, commit, L)   # GNN: predicted utilisation
    idx = {l: i for i, l in enumerate(fab.links)}
    add = f['rate'] / BW
    score = lambda p: max(load[idx[(u, v)]] + add for u, v in zip(p, p[1:])) + 0.02 * len(p)
    return min(cands, key=score)               # path with the lowest predicted bottleneck


def start_flow(net, f, outdir):
    src, dst = net.get(f'h{f["src"]}'), net.get(f'h{f["dst"]}')
    port = 5300 + f['id']                      # unique iperf3 port per flow
    dst.cmd(f'iperf3 -s -p {port} -1 -D')
    src.cmd(f'(sleep 0.5; iperf3 -c {dst.IP()} -p {port} -u -b {f["rate"]}M -t {f["dur"]} -J > {outdir}/flow{f["id"]}.json 2>&1) &')
    src.cmd(f'(ping -c {f["dur"]} -i 1 {dst.IP()} > {outdir}/ping{f["id"]}.txt 2>&1) &')


def parse_flow(fid, outdir):
    thr = loss = jit = rtt = float('nan')
    try:
        s = json.load(open(f'{outdir}/flow{fid}.json'))['end']['sum']
        thr, loss, jit = s['bits_per_second'] / 1e6, s.get('lost_percent', 0.0), s.get('jitter_ms', 0.0)
    except Exception:
        pass
    try:
        rtt = float(re.search(r'= [\d.]+/([\d.]+)/', open(f'{outdir}/ping{fid}.txt').read()).group(1))
    except Exception:
        pass
    return thr, loss, jit, rtt


def _mean(xs):
    xs = [x for x in xs if x == x]                 # drop NaN
    return round(sum(xs) / len(xs), 2) if xs else None


def make_frame(el, util, commit, flows, nxt, paths, hist, acc):
    """One dashboard frame: link utilisation, active flows and running statistics."""
    active = [dict(id=f['id'], src=f['src'], dst=f['dst'], rate=f['rate'], path=paths[f['id']])
              for f in flows[:nxt] if f['t'] + f['dur'] > el]
    return dict(t=round(el, 1), util=[round(x, 3) for x in util], commit=[round(x, 3) for x in commit],
                flows=active, started=nxt, cong=int(sum(1 for r in hist if max(r) > CONG_THR)),
                loss=_mean(acc['loss']), rtt=_mean(acc['rtt']), thr=_mean(acc['thr']))


def write_live(path, payload):
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(payload, fh)
    os.replace(tmp, path); os.chmod(path, 0o644)


def run(policy, seed, n_flows=40, gap=1.5, bundle=None, base='/tmp/predroute', live=None, frames_out=None):
    """One experiment: returns (utilisation [T, L], committed load [T, L], per-flow rows, links)."""
    outdir = f'{base}/{policy}_{seed}'
    shutil.rmtree(outdir, ignore_errors=True); os.makedirs(outdir)
    net = make_net(); fab = Fabric(net)
    flows = schedule(seed, n_flows, gap); rnd = random.Random(seed + 999)
    hist, chist, paths, active = [], [], {}, []
    parsed, acc = set(), dict(thr=[], loss=[], rtt=[])
    lidx = {l: i for i, l in enumerate(fab.links)}; L = len(fab.links)
    prev = fab.read_tx(); t0 = tprev = time.time(); nxt = 0
    end = flows[-1]['t'] + flows[-1]['dur'] + 3
    try:
        while True:
            time.sleep(max(0.0, t0 + len(hist) + 1 - time.time()))   # 1 Hz sampling
            now = time.time(); dt = now - tprev; cur = fab.read_tx()
            hist.append([(c - p) * 8 / 1e6 / dt / BW for c, p in zip(cur, prev)])
            prev, tprev = cur, now; el = now - t0
            chist.append(commit_vec(active, el, L))
            while nxt < len(flows) and flows[nxt]['t'] <= el:
                f = flows[nxt]; nxt += 1
                commit = commit_vec(active, el, L)
                p = choose(policy, fab, f, hist, bundle, rnd, commit)
                fab.install(p, f['src'], f['dst'], f['dur'] + 10)
                start_flow(net, f, outdir); paths[f['id']] = p
                active.append(dict(end=el + f['dur'], rate=f['rate'], idx=[lidx[(u, v)] for u, v in zip(p, p[1:])]))
            for f in flows[:nxt]:                      # collect results of finished flows for the dashboard
                if f['id'] not in parsed and f['t'] + f['dur'] + 2 < el:
                    parsed.add(f['id']); th, lo, _, rt = parse_flow(f['id'], outdir)
                    acc['thr'].append(th); acc['loss'].append(lo); acc['rtt'].append(rt)
            frame = make_frame(el, hist[-1], chist[-1], flows, nxt, paths, hist, acc)
            if frames_out is not None: frames_out.append(frame)
            if live: write_live(live, dict(policy=policy, seed=seed, end=round(end, 1),
                                           links=[list(l) for l in fab.links], frame=frame))
            if el > end: break
        rows = []
        for f in flows:
            thr, loss, jit, rtt = parse_flow(f['id'], outdir)
            rows.append(dict(policy=policy, seed=seed, **f, hops=len(paths[f['id']]) - 1, thr=thr, loss=loss, jitter=jit, rtt=rtt))
        links = fab.links
    finally:
        net.stop()
    return np.array(hist, dtype=float), np.array(chist, dtype=float), rows, links
