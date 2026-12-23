from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd

HELD_OUT_CURRENTS = (95.0, 82.0, 77.0, 50.0, 25.0)
FIRST_SWEEP_CURRENTS = (68.5, 71.9, 75.0, 75.2, 76.0, 76.5, 77.0, 77.5, 78.0, 78.3, 78.55, 78.6, 79.0, 79.5, 80.0,
                        82.0, 85.0, 90.0, 91.85, 95.0, 110.0, 130.0, 160.0)


def load_runs(root, datasets, split):
    runs = []
    for name in datasets:
        folder = Path(root) / name
        table = pd.read_csv(folder / "runs.csv")
        for _, row in table[table.split == split].iterrows():
            d = pd.read_csv(folder / f"{row['name']}.csv")
            wave = np.loadtxt(folder / "waves" / f"{row['name']}.txt", comments="%")
            I, V = d.I_A.values * 1e6, d.Vdevice_V.values
            Pf = d.Pfil_W.values * 1e6
            runs.append({
                "name": row["name"], "RL": float(row["R_L_ohm"]) / 1e3, "t": d.t_s.values * 1e9, "V": V, "I": I,
                "T1": d.Tfil_mean_K.values, "T2": d.Tlayer_mean_K.values, "P": I * V, "Pf": Pf,
                "Ps": np.maximum(I * V - Pf, 0.0), "wt": wave[:, 0] * 1e9, "wv": wave[:, 1],
            })
    return runs


def make_batch(runs):
    n = max(len(r["t"]) for r in runs)
    nw = max(len(r["wt"]) for r in runs)
    keys = ("t", "V", "I", "T1", "T2", "Pf", "Ps")
    B = {k: np.zeros((len(runs), n)) for k in keys}
    B["mask"] = np.zeros((len(runs), n))
    B["wt"], B["wv"] = np.zeros((len(runs), nw)), np.zeros((len(runs), nw))
    for i, r in enumerate(runs):
        m, mw = len(r["t"]), len(r["wt"])
        for k in keys:
            B[k][i, :m], B[k][i, m:] = r[k], r[k][-1]
        B["mask"][i, :m] = 1.0
        B["wt"][i, :mw], B["wt"][i, mw:] = r["wt"], r["wt"][-1] + 1e3 * (1 + np.arange(nw - mw))
        B["wv"][i, :mw], B["wv"][i, mw:] = r["wv"], r["wv"][-1]
    B["RL"] = np.array([r["RL"] for r in runs])
    B["Imax"] = np.array([np.abs(r["I"]).max() for r in runs])
    B["dT1max"] = np.array([r["T1"].max() - 300.0 for r in runs])
    B["dT2max"] = np.array([r["T2"].max() - 300.0 for r in runs])
    return {k: jnp.asarray(v) for k, v in B.items()}


def near(value, currents, tolerance=0.05):
    return any(abs(value - c) < tolerance for c in currents)


def load_impedance(root, only=None, exclude=(), fmax_mhz=np.inf, floor_ratio=0.0):
    folder = Path(root) / "impedance"
    table = pd.read_csv(folder / "impedance.csv")
    points = pd.read_csv(folder / "operating_points.csv")
    table = table[table.f_MHz <= fmax_mhz]
    rows = []
    for I0, g in table.groupby("I_uA"):
        if near(I0, exclude) or (only is not None and not near(I0, only)):
            continue
        op = points.iloc[int(np.argmin(np.abs(points.I_uA.values - I0)))]
        rows.append((I0, g.f_MHz.values, g.ReZ.values + 1j * g.ImZ.values, op.Vdev_V, op.Tfil_mean_K, op.Tlayer_mean_K))
    D = dict(zip(("I", "f", "Z", "V", "T1", "T2"), (jnp.asarray(np.stack(c)) for c in zip(*rows))))
    D["floor"] = jnp.maximum(100.0, floor_ratio * 1e6 * D["V"] / D["I"])
    return D


def load_lif(root):
    folder = Path(root) / "LIF"
    cases = []
    for _, row in pd.read_csv(folder / "runs.csv").iterrows():
        d = pd.read_csv(folder / f"{row['name']}.csv")
        cases.append({"name": row["name"], "Rs": float(row["Rs_ohm"]) / 1e3, "C": float(row["C_F"]) * 1e12,
                      "t": d.t_s.values * 1e9, "Vin": d.Vin_V.values, "I": d.Idev_A.values * 1e6})
    return cases
