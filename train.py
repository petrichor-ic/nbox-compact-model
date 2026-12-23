import argparse
import json
from pathlib import Path

import jax

from nbox import metrics, proposed
from nbox.data import FIRST_SWEEP_CURRENTS, HELD_OUT_CURRENTS, load_impedance, load_runs, make_batch
from nbox.shared import SharedNetwork
from nbox.storage import count, load_params, save_params
from nbox.training import ImpedanceLoss, closed_loop_loss, optimize, static_loss, thermal_loss

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data")
parser.add_argument("--out", required=True)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--model", choices=("proposed", "shared", "shared-t1"), default="proposed")
parser.add_argument("--d1-only", action="store_true")
parser.add_argument("--no-d2-d3", action="store_true")
parser.add_argument("--no-impedance", action="store_true")
parser.add_argument("--no-networks", action="store_true")
parser.add_argument("--no-heat-capacity", action="store_true")
parser.add_argument("--no-local-corrections", action="store_true")
parser.add_argument("--latent-nodes", type=int, default=1)
parser.add_argument("--final-steps", type=int, default=1000)
parser.add_argument("--step-scale", type=float, default=1.0)
args = parser.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
(out / "arguments.json").write_text(json.dumps(vars(args), indent=1))
model = proposed if args.model == "proposed" else SharedNetwork(t1_only=args.model == "shared-t1")
d1_only = args.d1_only or args.model != "proposed"


def trainable(params, keys=None):
    keys = [k for k in (keys or params) if k in params]
    return [k for k in keys if k not in model.NETWORK_KEYS] if args.no_networks else keys


def run_stage(name, params, keys, loss, steps, lr, **kw):
    path = out / f"{name}.npz"
    if path.exists():
        print(f"{name}: loaded", flush=True)
        return load_params(path)
    steps = max(int(round(steps * args.step_scale)), 1)
    with open(out / f"{name}.log", "w") as f:
        def log(text):
            print(f"{name}: {text}", flush=True)
            f.write(text + "\n")
            f.flush()

        params = optimize(params, keys, loss, steps, lr, log=log, every=max(steps // 20, 1), **kw)
    save_params(path, params)
    return params


def batch_of(datasets):
    return make_batch(load_runs(args.data, datasets, "train"))


def closed_loop(name, params, datasets, lr=1e-3, points=None, **weights):
    batch, waveform = batch_of(datasets), closed_loop_loss(model, **weights)
    if points is None:
        return run_stage(name, params, trainable(params), waveform, 300, lr, sampler=lambda: batch)
    impedance = ImpedanceLoss(model, points, 0.5, 0.01, 0.0)
    return run_stage(name, params, trainable(params), lambda p, b, s: waveform(p, b, None) + impedance(p, None, s),
                     300, lr, refresh=impedance.refresh, sampler=lambda: batch)


def train_d1():
    runs = load_runs(args.data, ["D1"], "train")
    params = model.init_params(jax.random.PRNGKey(args.seed))
    if args.no_networks:
        params = proposed.zero_networks(params)
    params = run_stage("1_static", params, trainable(params, model.ELECTRICAL_KEYS), static_loss(model, runs), 12000, 3e-3)
    params = run_stage("2_thermal", params, trainable(params, model.THERMAL_KEYS), thermal_loss(model, make_batch(runs)), 1500, 2e-2)
    return closed_loop("3_closed_loop_d1", params, ["D1"])


def train_full(params):
    voltage = {"w_voltage": 5.0}
    datasets, low = ["D1"], {}
    if not args.no_d2_d3:
        params = closed_loop("4_closed_loop_d2", params, ["D1", "D2"], **voltage)
        datasets, low = ["D1", "D2", "D3"], {"w_low_current": 0.2}
        params = closed_loop("5_closed_loop_d3", params, datasets, **voltage, **low)
    extended = proposed.add_latent_nodes(params, args.latent_nodes)
    thermal = run_stage("6_latent_thermal", extended, trainable(extended, model.THERMAL_KEYS),
                        thermal_loss(model, batch_of(datasets)), 1000, 2e-2)
    electrical, points = params, None
    if not args.no_impedance:
        points = load_impedance(args.data, only=FIRST_SWEEP_CURRENTS, exclude=HELD_OUT_CURRENTS[:3])
        electrical = closed_loop("7_impedance", params, datasets, 3e-4, points, **voltage, **low)
    merged = {k: electrical[k] if k in model.ELECTRICAL_KEYS else v for k, v in thermal.items()}
    if args.no_impedance:
        return closed_loop("8_merged", merged, datasets, 3e-4, **voltage, **low)
    params = closed_loop("8_merged", merged, datasets, 3e-4, points)
    if not args.no_heat_capacity and not args.no_networks:
        params = proposed.add_heat_capacity_network(params)
    if not args.no_local_corrections and not args.no_networks:
        params = proposed.add_local_corrections(params)
    points = load_impedance(args.data, exclude=HELD_OUT_CURRENTS, fmax_mhz=200.0, floor_ratio=0.0125)
    fit = ImpedanceLoss(model, points, 1.0, 0.01, 0.0005)
    return run_stage("9_dc_impedance", params, trainable(params), fit, args.final_steps, 5e-4, refresh=fit.refresh)


params = train_d1()
if not d1_only:
    params = train_full(params)
save_params(out / "final.npz", params)
errors = metrics.current_errors(metrics.device_simulator(model, params), load_runs(args.data, ["D1", "D2", "D3"], "test"))
print(f"{count({k: params[k] for k in trainable(params)})} trained parameters, mean current error on the held-out waveforms {sum(errors.values()) / len(errors):.2f}%")
