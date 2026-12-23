import jax
import jax.numpy as jnp
import numpy as np

from . import circuits
from .data import HELD_OUT_CURRENTS, near
from .small_signal import SmallSignal


def spike_frequency(t, I):
    level = 0.5 * I.max()
    s = t[np.where((I[:-1] < level) & (I[1:] >= level))[0]]
    if len(s) < 2:
        return float("nan"), len(s)
    return 1e3 / np.mean(np.diff(s[1:] if len(s) > 2 else s)), len(s)


def is_spiking(I):
    tail = I[len(I) // 2:]
    return bool(tail.max() - tail.min() > 20.0)


def device_simulator(model, params):
    f = jax.jit(lambda t, wt, wv, RL: circuits.series_resistor(model, params, t, wt, wv, RL, substeps=4))
    return lambda run: (run["t"], np.asarray(f(run["t"], run["wt"], run["wv"], run["RL"])[1]))


def lif_simulator(model, params):
    f = jax.jit(lambda t, Vin, Rs, C: circuits.lif_neuron(model, params, t, t, Vin, Rs, C))
    return lambda case: (case["t"], np.asarray(f(case["t"], case["Vin"], case["Rs"], case["C"])[1]))


def current_errors(simulate, runs):
    out = {}
    for r in runs:
        _, I = simulate(r)
        out[r["name"]] = 100 * float(np.sqrt(np.mean((I - r["I"]) ** 2)) / np.abs(r["I"]).max())
    return out


def lif_errors(simulate, cases):
    rows = []
    for c in cases:
        t, I = simulate(c)
        on_model, on_ref = is_spiking(I), is_spiking(c["I"])
        f_model = float(spike_frequency(t, I)[0]) if on_model else None
        f_ref = float(spike_frequency(c["t"], c["I"])[0]) if on_ref else None
        error = 100 * (f_model / f_ref - 1) if on_model and on_ref and np.isfinite(f_model) else None
        rows.append({"name": c["name"], "f_reference_MHz": f_ref, "f_model_MHz": f_model, "error_percent": error})
    return rows


def impedance_errors(model, params, D, fmax_mhz=200.0):
    ss = SmallSignal(model)
    states = ss.walk(params, D["I"])
    rows = []
    for i, z in enumerate(states):
        keep = np.asarray(D["f"][i]) <= fmax_mhz
        Zm, Zr = np.asarray(ss.impedance(params, z, D["f"][i]))[keep], np.asarray(D["Z"][i])[keep]
        rel = np.abs(Zm - Zr) ** 2 / (np.abs(Zr) + 100.0) ** 2
        I0 = float(D["I"][i])
        rows.append({"I_uA": I0, "held_out": near(I0, HELD_OUT_CURRENTS), "impedance_percent": 100 * float(np.sqrt(rel.mean())),
                     "voltage_mV": 1e3 * float(z[-1] - D["V"][i])})
    return rows
