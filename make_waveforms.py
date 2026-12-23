import argparse
import csv
from pathlib import Path

import numpy as np

from nbox.data import FIRST_SWEEP_CURRENTS

OFFSET = 1e-4
FIELDS = ("name", "split", "R_L_ohm", "t_end_s", "dt_out_s", "max_step_s", "description")
FREQUENCIES_MHZ = (0.1, 0.3162, 1.0, 1.995, 3.162, 5.012, 7.0, 8.0, 8.85, 10.0, 12.59, 15.0, 19.95, 31.62, 50.12, 100.0,
                   199.5, 316.2, 1000.0)
OTHER_CURRENTS = (2.0, 5.0, 10.0, 14.0, 16.0, 17.0, 18.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 65.0)
LIF_CIRCUITS = (("LIF_Vin1p00", 1.0, 15e3, 58e-12, 2e-6), ("LIF_Vin1p20", 1.2, 15e3, 58e-12, 2e-6),
                ("LIF_Vin1p50", 1.5, 15e3, 58e-12, 2e-6), ("LIF_Vin1p65", 1.65, 15e3, 58e-12, 5e-6),
                ("LIF_Vin1p70", 1.7, 15e3, 58e-12, 5e-6), ("LIF_Vin1p75", 1.75, 15e3, 58e-12, 5e-6),
                ("LIF_Vin1p50_Rs20k", 1.5, 20e3, 58e-12, 2e-6), ("LIF_Vin1p50_C20p", 1.5, 15e3, 20e-12, 2e-6),
                ("LIF_Vin1p50_C100p", 1.5, 15e3, 100e-12, 2e-6), ("LIF_Vin1p50_Rs10k", 1.5, 10e3, 58e-12, 2e-6))


def tag(x):
    return f"{x:g}".replace(".", "p")


def tag2(x):
    return f"{x:.2f}".replace(".", "p")


def triangle(peak, rise):
    end = 2 * rise + 30.0
    return [0, rise, 2 * rise, end], [0, peak, 0, 0]


def pulse(peak, width, edge):
    t = [0, 5.0, 5.0 + edge, 5.0 + edge + width, 5.0 + 2 * edge + width]
    return t + [t[-1] + 40.0], [0, 0, peak, peak, 0, 0]


def pulse_train(peak, n, width, edge, gap):
    t, v, t0 = [0, 5.0], [0, 0], 5.0
    for k in range(n):
        t += [t0 + edge, t0 + edge + width, t0 + 2 * edge + width]
        v += [peak, peak, 0]
        t0 += 2 * edge + width + gap
        if k < n - 1:
            t.append(t0)
            v.append(0)
    return t + [t[-1] + 40.0], v + [0]


def random_levels(seed, low, high):
    rng = np.random.default_rng(seed)
    t, v = [0.0, 5.0], [0.0, 0.0]
    while t[-1] < 280.0:
        ramp, level, hold = rng.uniform(1.0, 10.0), rng.uniform(low, high), rng.uniform(2.0, 30.0)
        t += [t[-1] + ramp, t[-1] + ramp + hold]
        v += [level, level]
    t, v = np.array(t), np.array(v)
    k = t < 280.0
    return np.r_[t[k], 280.0, 282.0, 300.0], np.r_[v[k], np.interp(280.0, t, v), 0.0, 0.0]


def near_hold(seed, base):
    rng = np.random.default_rng(seed)
    t, v = [0.0, 20.0, 150.0], [0.0, base, base]
    while t[-1] < 700.0:
        ramp, level, hold = rng.uniform(1, 10), base * (1 + rng.uniform(-0.06, 0.06)), rng.uniform(2, 30)
        t += [t[-1] + ramp, t[-1] + ramp + hold]
        v += [level, level]
    t, v = np.array(t), np.array(v)
    k = t < 700.0
    return np.r_[t[k], 700.0, 702.0, 750.0], np.r_[v[k], np.interp(700.0, t, v), 0, 0]


def ramp_down(peak, duration):
    return [0, 20, 100, 100 + duration, 150 + duration], [0, peak, peak, 0, 0]


def sine_burst(base, amplitude, f_mhz):
    t = np.arange(150.0, 750.0 + 1e-9, 0.5)
    v = base + amplitude * np.sin(2 * np.pi * f_mhz * 1e-3 * (t - 150.0))
    return np.r_[0, 20, t, 752, 800], np.r_[0, base, v, 0, 0]


def switch_on_then(t, v, end):
    return np.array([0.0, 2.0, 30.0] + [32.0 + a for a in t] + [end - 3.0, end - 1.0, end]), np.array([0.0, 1.2, 1.2] + list(v) + [v[-1], 0.0, 0.0])


def wander(seed, low, high, end=600.0):
    rng = np.random.default_rng(seed)
    t, v = [0.0], [rng.uniform(low, high)]
    while t[-1] < end - 40:
        ramp, level, hold = rng.uniform(2, 20), rng.uniform(low, high), rng.uniform(5, 60)
        t += [t[-1] + ramp, t[-1] + ramp + hold]
        v += [level, level]
    k = np.array(t) < end - 40
    return switch_on_then(list(np.array(t)[k]), list(np.array(v)[k]), end)


def dataset_1():
    runs = []

    def add(name, split, RL, wave, description, dt=0.2, step="2.5e-10"):
        runs.append((name, split, RL, wave, description, dt, step))

    for RL in (2, 5, 10):
        add(f"A_tri_1us_RL{RL}k", "train", RL, triangle(2.0, 1000.0), "triangle 0-2-0 V, 1 us edges", 1.0, "free")
    for rise in (50, 10):
        add(f"A_tri_{rise}ns_RL5k", "train", 5, triangle(2.0, float(rise)), f"triangle 0-2-0 V, {rise} ns edges")
    for a in (0.6, 0.78, 0.9, 1.2, 1.5, 1.8, 2.0):
        add(f"B_pulse_{tag2(a)}V_w20_e2", "train", 5, pulse(a, 20.0, 2.0), f"pulse {a:g} V, 20 ns, 2 ns edges")
    for w in (5, 100):
        add(f"B_pulse_1p50V_w{w}_e2", "train", 5, pulse(1.5, float(w), 2.0), f"pulse 1.5 V, {w} ns, 2 ns edges")
    for e in (0.5, 10):
        add(f"B_pulse_1p50V_w20_e{tag(e)}", "train", 5, pulse(1.5, 20.0, e), f"pulse 1.5 V, 20 ns, {e:g} ns edges")
    for RL in (2, 10):
        add(f"B_pulse_1p50V_w20_e2_RL{RL}k", "train", RL, pulse(1.5, 20.0, 2.0), "pulse 1.5 V, 20 ns, 2 ns edges")
    for a in (1.2, 1.5):
        for gap in (1, 3, 10):
            add(f"C_train8_{tag2(a)}V_w5_gap{gap}", "train", 5, pulse_train(a, 8, 5.0, 1.0, float(gap)),
                f"8 pulses {a:g} V, 5 ns, 1 ns edges, {gap} ns gap")
    for seed, RL in zip(range(1, 9), (2, 5, 10, 5, 2, 5, 10, 5)):
        add(f"D_rpwl_s{seed}_RL{RL}k", "train", RL, random_levels(seed, 0.0, 2.0), f"random levels 0-2 V, seed {seed}")
    add("E_tri_neg2V_50ns", "train", 5, triangle(-2.0, 50.0), "triangle 0 to -2 to 0 V, 50 ns edges")
    add("E_rpwl_bipolar_s9", "train", 5, random_levels(9, -2.0, 2.0), "random levels -2 to 2 V, seed 9")
    add("X01_pulse_1p65V_w30_e2", "test", 5, pulse(1.65, 30.0, 2.0), "pulse 1.65 V, 30 ns, 2 ns edges")
    add("X02_train8_1p35V_w5_gap5", "test", 5, pulse_train(1.35, 8, 5.0, 1.0, 5.0), "8 pulses 1.35 V, 5 ns, 1 ns edges, 5 ns gap")
    for i, seed, RL in ((3, 101, 5), (4, 102, 5), (5, 103, 7.5)):
        add(f"X0{i}_rpwl_s{seed}_RL{tag(RL)}k", "test", RL, random_levels(seed, 0.0, 2.0), f"random levels 0-2 V, seed {seed}")
    t = np.arange(0.0, 500.025, 0.05)
    add("X06_cos_20MHz_0p85", "test", 5, (t, 0.85 * (1 - np.cos(2 * np.pi * 0.02 * t))), "0.85 V (1 - cos), 20 MHz")
    add("X07_tri_20ns_RL7p5k", "test", 7.5, triangle(2.0, 20.0), "triangle 0-2-0 V, 20 ns edges")
    return runs


def dataset_2():
    runs = []
    for i, (RL, base) in enumerate(((15, 1.6), (15, 1.8), (15, 2.05), (20, 1.9), (20, 2.2), (20, 2.5)), 1):
        runs.append((f"H0{i}_hold_RL{RL}k_b{tag2(base)}_s{200 + i}", "train", RL, near_hold(200 + i, base), f"{base:.2f} V +-6%, seed {200 + i}"))
    for name, RL, peak, duration in (("R01_down300_RL5k", 5, 2.0, 300), ("R02_down300_RL10k", 10, 2.0, 300),
                                     ("R03_down300_RL15k", 15, 2.4, 300), ("R04_down1us_RL15k", 15, 2.4, 1000)):
        runs.append((name, "train", RL, ramp_down(peak, duration), f"{peak:g} V, then ramp to 0 V in {duration} ns"))
    for i, f in ((1, 7), (2, 15)):
        runs.append((f"S0{i}_sine{f}MHz_RL15k_b1p80", "train", 15, sine_burst(1.8, 0.05, float(f)), f"1.80 V + 0.05 V sine, {f} MHz"))
    for i, RL, base in ((1, 15, 1.85), (2, 20, 2.0)):
        runs.append((f"Y0{i}_hold_RL{RL}k_b{tag2(base)}_s{300 + i}", "test", RL, near_hold(300 + i, base), f"{base:.2f} V +-6%, seed {300 + i}"))
    return [(*r, 0.5, "2.5e-10") for r in runs]


def dataset_3():
    def drop(v):
        return switch_on_then([0.0], [v], 300.0)

    runs = []
    for i, (RL, v) in enumerate([(1, v) for v in (0.64, 0.66, 0.67, 0.68, 0.69, 0.70, 0.72)] + [(2, v) for v in (0.70, 0.72, 0.74)], 1):
        runs.append((f"W{i:02d}_drop_RL{RL}k_{tag(v)}", "train", RL, drop(v), f"1.2 V for 30 ns, then {v:g} V"))
    for i, seed in ((1, 401), (2, 402)):
        runs.append((f"Z0{i}_wander_RL1k_s{seed}", "train", 1, wander(seed, 0.62, 0.74), f"1.2 V for 30 ns, then random 0.62-0.74 V, seed {seed}"))
    runs.append(("Z03_tri_RL1k_400ns", "train", 1, switch_on_then([0.0, 200.0, 400.0], [0.75, 0.62, 0.75], 500.0), "1.2 V for 30 ns, then 0.75-0.62-0.75 V in 400 ns"))
    runs.append(("U01_drop_RL1k_0p675", "test", 1, drop(0.675), "1.2 V for 30 ns, then 0.675 V"))
    runs.append(("U02_wander_RL1k_s501", "test", 1, wander(501, 0.62, 0.74), "1.2 V for 30 ns, then random 0.62-0.74 V, seed 501"))
    return [(*r, 0.5, "2.5e-10") for r in runs]


def write_table(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    root = Path(parser.parse_args().data)
    for name, runs, digits in (("D1", dataset_1(), 12), ("D2", dataset_2(), 6), ("D3", dataset_3(), 6)):
        (root / name / "waves").mkdir(parents=True, exist_ok=True)
        rows = []
        for run, split, RL, (t, v), description, dt, step in runs:
            lines = [f"{a * 1e-9:.{digits}g} {b + OFFSET:.{digits}g}" for a, b in zip(np.asarray(t, float), np.asarray(v, float))]
            (root / name / "waves" / f"{run}.txt").write_text("\n".join(lines) + "\n", encoding="ascii")
            rows.append((run, split, f"{1e3 * RL:g}", f"{t[-1] * 1e-9:.6g}", f"{dt * 1e-9:g}", step, description))
        write_table(root / name / "runs.csv", FIELDS, rows)
        print(f"{name}: {len(rows)} waveforms")
    (root / "LIF").mkdir(exist_ok=True)
    write_table(root / "LIF" / "runs.csv", ("name", "Vin_V", "Rs_ohm", "C_F", "t_end_s", "dt_out_s"),
                [(n, V, f"{Rs:g}", f"{C:g}", f"{T:g}", "5e-10") for n, V, Rs, C, T in LIF_CIRCUITS])
    (root / "impedance").mkdir(exist_ok=True)
    write_table(root / "impedance" / "sweep.csv", ("I_uA", "f_MHz"),
                [(I, f) for I in sorted(OTHER_CURRENTS + FIRST_SWEEP_CURRENTS) for f in FREQUENCIES_MHZ])
