import argparse
from pathlib import Path

import jax

from nbox import gru, metrics
from nbox.data import load_runs
from nbox.storage import count, save_params
from nbox.training import optimize

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data")
parser.add_argument("--out", required=True)
parser.add_argument("--hidden", type=int, default=64)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--steps", type=int, default=1500)
args = parser.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
params = gru.init_params(jax.random.PRNGKey(args.seed), args.hidden)
params = optimize(params, list(params), gru.training_loss(load_runs(args.data, ["D1"], "train")), args.steps, 3e-3, log=print)
save_params(out / "final.npz", params)
errors = metrics.current_errors(gru.device_simulator(params), load_runs(args.data, ["D1"], "test"))
print(f"{count(params)} parameters, mean current error on the held-out waveforms {sum(errors.values()) / len(errors):.2f}%")
