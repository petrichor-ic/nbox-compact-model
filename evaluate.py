import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nbox import gru, metrics, node, proposed
from nbox.data import load_impedance, load_lif, load_runs
from nbox.shared import SharedNetwork
from nbox.small_signal import SmallSignal
from nbox.storage import count, load_params

CIRCUITS = ((15.0, 58.0), (10.0, 58.0), (20.0, 58.0), (15.0, 20.0), (15.0, 100.0))
MODELS = {"proposed": proposed, "shared": SharedNetwork(), "shared-t1": SharedNetwork(t1_only=True), "node": node}

parser = argparse.ArgumentParser()
parser.add_argument("weights", nargs="?", default="weights/proposed.npz")
parser.add_argument("--data", default="data")
parser.add_argument("--model", choices=(*MODELS, "gru"), default="proposed")
parser.add_argument("--datasets", nargs="+", default=["D1", "D2", "D3"])
parser.add_argument("--out")
args = parser.parse_args()

data = Path(args.data)
params = load_params(args.weights)
result = {"weights": args.weights, "model": args.model, "parameters": count(params)}
print(f"{args.model}: {result['parameters']} parameters")
if args.model == "gru":
    device, lif = gru.device_simulator(params), gru.lif_simulator(params)
else:
    model = MODELS[args.model]
    device, lif = metrics.device_simulator(model, params), metrics.lif_simulator(model, params)

datasets = [d for d in args.datasets if (data / d / "runs.csv").exists() and any((data / d).glob("*_*.csv"))]
if datasets:
    for split in ("train", "test"):
        e = metrics.current_errors(device, load_runs(data, datasets, split))
        result[f"current_error_{split}_percent"] = e
        v = np.array(list(e.values()))
        print(f"current error, {split} ({len(v)} waveforms): mean {v.mean():.2f}%, worst {v.max():.2f}%")

if any((data / "LIF").glob("LIF_*.csv")):
    rows = metrics.lif_errors(lif, load_lif(data))
    result["lif"] = rows
    for r in rows:
        f = [f"{r[k]:.3f} MHz" if r[k] is not None else "no spiking" for k in ("f_reference_MHz", "f_model_MHz")]
        print(f"{r['name']}: reference {f[0]}, model {f[1]}" + (f", error {r['error_percent']:+.2f}%" if r["error_percent"] is not None else ""))
    e = np.abs([r["error_percent"] for r in rows if r["error_percent"] is not None])
    if len(e):
        print(f"spiking frequency error ({len(e)} circuits): mean {e.mean():.2f}%, worst {e.max():.2f}%")

if args.model != "gru":
    reference = pd.read_csv(data / "LIF" / "boundaries.csv") if (data / "LIF" / "boundaries.csv").exists() else None
    result["oscillation_boundaries"] = []
    for Rs, C in CIRCUITS:
        b = SmallSignal(model).oscillation_boundary(params, Rs, C)
        row = {"Rs_kohm": Rs, "C_pF": C, **(b or {})}
        text = f"Rs {Rs:g} kOhm, C {C:g} pF: " + (f"oscillation boundary {b['Vin_V']:.4f} V, {b['I_uA']:.2f} uA, {b['f_MHz']:.2f} MHz" if b else "no boundary found")
        if b and reference is not None:
            hit = reference[np.isclose(reference.Rs_ohm, 1e3 * Rs) & np.isclose(reference.C_F, 1e-12 * C, atol=1e-15)]
            if len(hit):
                row["difference_mV"] = 1e3 * (b["Vin_V"] - float(hit.Vin_V.iloc[0]))
                text += f", difference {row['difference_mV']:+.2f} mV"
        result["oscillation_boundaries"].append(row)
        print(text)
    if (data / "impedance" / "impedance.csv").exists():
        rows = metrics.impedance_errors(model, params, load_impedance(data))
        result["impedance"] = rows
        e, held = np.array([r["impedance_percent"] for r in rows]), np.array([r["held_out"] for r in rows])
        print(f"impedance error up to 200 MHz: mean {e.mean():.2f}% ({len(e)} points), held-out {e[held].mean():.2f}% ({held.sum()} points)")
        print(f"largest DC voltage deviation: {max(abs(r['voltage_mV']) for r in rows):.3f} mV")

if args.out:
    Path(args.out).write_text(json.dumps(result, indent=1))
