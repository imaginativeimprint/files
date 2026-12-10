# PredRoute-X starter (Mininet + PyTorch Geometric)

GNN predicts next-second utilisation of every link in a 3x3 mesh; the policy `gnn` routes each new flow over the
candidate path with the lowest *predicted* bottleneck. It is compared with `spf` (shortest path), `ecmp`,
`leastload` (reactive, measured load) and `commitload` (non-ML baseline using the controller's committed load) on identical traffic.

## Setup (Ubuntu VM or native Linux; Mininet will not run on plain Windows)
    sudo apt update && sudo apt install -y mininet openvswitch-switch iperf3 python3-venv python3-pip
    sudo service openvswitch-switch start
    python3 -m venv --system-site-packages venv      # IMPORTANT: lets the venv see apt's `mininet` module
    source venv/bin/activate
    pip install torch torch_geometric networkx numpy pandas scikit-learn matplotlib
    sudo mn --test pingall                            # Mininet sanity check (leave with: sudo mn -c if it hangs)

## Run order (always call Mininet scripts as root with the venv's python)
    sudo ./venv/bin/python smoke_test.py              # 0. must show "0% packet loss"
    sudo ./venv/bin/python collect.py --runs 12       # 1. build dataset  (~18 min; add --flows 10 for a quick test)
    ./venv/bin/python train_gnn.py --horizon 3        # 2. train + baselines table (MAE, congestion F1)
    sudo ./venv/bin/python run_policy.py --seeds 10   # 3. compare policies  (~1 h; use --seeds 2 first)
    ./venv/bin/python eval.py                         # 4. tables + plots in results/

## Files
mesh.py (topology, flow installer, traffic, policies, runner) | gnn.py (model) | collect.py | train_gnn.py |
run_policy.py | eval.py | smoke_test.py

## Notes
* Tested here: schedule, policy logic, parsers, windowing (without Mininet/PyTorch). NOT tested on a real Mininet:
  run smoke_test.py first and fix any port/interface issue before anything else.
* "Micro-congestion" is defined as any link above 80% utilisation in a 1-second window (mesh.CONG_THR).
* Closed-loop shift: the model is trained on spf/ecmp/random routing but used under its own routing. If results
  are weak, collect a second dataset under `gnn`/`leastload` and retrain.
* If the GNN does not beat "persistence" in train_gnn.py, increase flow churn (--gap 1.0), use longer runs, or
  add node features (queue length, flow count). Report this honestly; it is still a valid result.
* Rubric: the brief asks for real-captured or simulated *benchmark* datasets. Your own Mininet data is simulated;
  add a public dataset experiment too (e.g. BNN-UPC GNNet datasets generated with OMNeT++) and ask your faculty.

## Dashboard (dashboard.html)
Serve the project folder as a normal user (not root), then open the page in a browser:
    cd ~/predroute && python3 -m http.server 8000
    # in Kali Firefox:  http://localhost:8000/dashboard.html
    # from the Mac:     http://<VM_IP>:8000/dashboard.html
* Live mode: `sudo ./venv/bin/python run_policy.py --policies spf gnn --seeds 1 --first_seed 100 --live`
  (the page polls live.json every second and colours each link by utilisation).
* Replay & compare: every run_policy.py run saves results/frames_<policy>_<seed>.json and results/index.json.
  Pick recordings A and B (same seed = identical traffic) and watch them play side by side.
