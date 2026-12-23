import argparse
from pathlib import Path

import jax
import numpy as np

from nbox import metrics, node
from nbox.data import HELD_OUT_CURRENTS, load_impedance, load_runs, make_batch
from nbox.storage import count, load_params, save_params
from nbox.training import ImpedanceLoss, closed_loop_loss, open_loop_loss, optimize

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data")
parser.add_argument("--out", required=True)
parser.add_argument("--hidden", type=int, default=32)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--batch", type=int, default=16)
parser.add_argument("--d1-only", action="store_true")
parser.add_argument("--step-scale", type=float, default=1.0)
args = parser.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)


def minibatches(batch, rng):
    n = batch["t"].shape[0]
    return lambda: {k: v[np.sort(rng.choice(n, min(args.batch, n), replace=False))] for k, v in batch.items()}


def run_stage(name, params, loss, steps, lr, **kw):
    path = out / f"{name}.npz"
    if path.exists():
        print(f"{name}: loaded", flush=True)
        return load_params(path)
    steps = max(int(round(steps * args.step_scale)), 1)
    params = optimize(params, list(params), loss, steps, lr, log=lambda s: print(f"{name}: {s}", flush=True),
                      every=max(steps // 20, 1), **kw)
    save_params(path, params)
    return params


runs = load_runs(args.data, ["D1"], "train")
batch = make_batch(runs)
params = node.init_params(jax.random.PRNGKey(args.seed), args.hidden)
params = run_stage("1_open_loop_d1", params, open_loop_loss(node), 4000, 3e-3, sampler=lambda: batch)
params = run_stage("2_closed_loop_d1", params, closed_loop_loss(node), 1500, 1e-3, sampler=lambda: batch)

if not args.d1_only:
    batch = make_batch(load_runs(args.data, ["D1", "D2", "D3"], "train"))
    rng = np.random.default_rng(args.seed)
    waveform = closed_loop_loss(node, 5.0, 0.2)
    params = run_stage("3_closed_loop_d1_d3", params, waveform, 1000, 1e-3, sampler=minibatches(batch, rng))
    points = load_impedance(args.data, exclude=HELD_OUT_CURRENTS, fmax_mhz=200.0, floor_ratio=0.0125)
    impedance = ImpedanceLoss(node, points, 0.5, 0.01, 0.0005)
    for i, steps in enumerate((2000, 4000, 4000, 4000)):
        params = run_stage(f"{4 + i}_impedance", params, lambda p, b, s: waveform(p, b, None) + impedance(p, None, s),
                           steps, 1e-3, refresh=impedance.refresh, sampler=minibatches(batch, rng))

save_params(out / "final.npz", params)
errors = metrics.current_errors(metrics.device_simulator(node, params), load_runs(args.data, ["D1", "D2", "D3"], "test"))
print(f"{count(params)} parameters, mean current error on the held-out waveforms {sum(errors.values()) / len(errors):.2f}%")
