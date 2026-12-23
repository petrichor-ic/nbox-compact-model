import argparse
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OFFSET = 1e-4
LIF_PERIOD = 197.517e-9
LIF_FOURTH_SPIKE = 1179.732e-9
MODEL_PERIOD = 197.963e-9
SPLIT_LOAD_PERIOD = 199.132e-9
SPLIT_LOAD_VOLTAGE = 0.6471
PATTERNS = {"J": "..###...#....#.#..#..##..", "L": "#....#....#....#....#####", "X": "#...#.#.#...#...#.#.#...#"}
PAIRS = (("P0_uncoupled_1p5_1p2", 1.5, 1.2, None, None, 0.0, 2e-6), ("P1_R20k_same_d0p45", 1.5, 1.5, 20e3, None, 0.45 * LIF_PERIOD, 2.5e-6),
         ("P2_C5p_same_d0p5", 1.5, 1.5, None, 5e-12, 0.5 * LIF_PERIOD, 6e-6), ("P3_C5p_same_1p2_d0p5", 1.2, 1.2, None, 5e-12, 0.5 / 3.769e6, 4e-6),
         ("P4_R10k_1p5_1p45", 1.5, 1.45, 10e3, None, 0.0, 4e-6), ("P5_R10k_1p5_1p39", 1.5, 1.39, 10e3, None, 0.0, 8e-6),
         ("P6_R10k_1p5_1p37", 1.5, 1.37, 10e3, None, 0.0, 10e-6), ("P7_R20k_1p5_1p65", 1.5, 1.65, 20e3, None, 0.0, 8e-6),
         ("P8_C5p_same_d0p2", 1.5, 1.5, None, 5e-12, 39.5034e-9, 6e-6))


def pwl(points):
    return " ".join(f"{t * 1e9:.9g}n {v:.9g}" for t, v in points)


def step(V, delay, offset=OFFSET):
    if delay <= 0:
        return [(0, offset), (1e-9, V + offset)]
    return [(0, offset), (delay, offset), (delay + 1e-9, V + offset)]


def head(links=False):
    lines = ["simulator lang=spectre", "global 0", 'ahdl_include "../nbox_ts.va"']
    return lines + ['ahdl_include "../glink.va"'] * links + [""]


def tail(stop, saves, maxstep=1e-9):
    return ["", "opts options reltol=1e-4 vabstol=1e-7 iabstol=1e-13 gmin=1e-15",
            f"tran1 tran stop={stop * 1e9:.9g}n maxstep={maxstep * 1e9:.6g}n errpreset=conservative", "save " + " ".join(saves), ""]


def lif(k, points, Rs=15e3, C=58e-12):
    return [f"VIN{k} (s{k} 0) vsource type=pwl wave=[{pwl(points)}]", f"RS{k} (s{k} a{k}) resistor r={Rs:.9g}",
            f"CP{k} (a{k} 0) capacitor c={C:.9g}", f"X{k} (a{k} 0) nbox_ts"]


def split_load(k, delay, offset=0.0, Vin=1.5, R=7.5e3, C=58e-12, Cpar=1e-12):
    return [f"VIN{k} (s{k} 0) vsource type=pwl wave=[{pwl(step(Vin, delay, offset))}]", f"RT{k} (s{k} a{k}) resistor r={R:.9g}",
            f"X{k} (a{k} b{k}) nbox_ts", f"C{k} (a{k} b{k}) capacitor c={C:.9g}", f"CPA{k} (a{k} 0) capacitor c={Cpar:.9g}",
            f"CPB{k} (b{k} 0) capacitor c={Cpar:.9g}", f"RB{k} (b{k} 0) resistor r={R:.9g}"]


def link(j, p, q, r, close, voltage):
    u0 = voltage * ((p[0] == "a") - (q[0] == "a"))
    return f"L{j} ({p} {q}) glink r={r:.9g} cs=10p tc={close} tcr=10n u0={u0:.6g}"


def link_nodes(i, k, positive):
    return [(f"a{i}", f"a{k}"), (f"b{i}", f"b{k}")] if positive else [(f"a{i}", f"b{k}"), (f"b{i}", f"a{k}")]


def phase_response():
    yield "prc_reference", head() + lif(1, [(0.0, OFFSET), (1e-9, 1.5 + OFFSET), (2e-6, 1.5 + OFFSET)]) + tail(2e-6, ["a1", "X1:p"], 0.5e-9)
    for phase in np.arange(0.05, 1.0, 0.1):
        t0 = LIF_FOURTH_SPIKE + phase * LIF_PERIOD
        points = [(0.0, 0.0), (1e-9, 1.5), (t0, 1.5), (t0 + 1e-9, 1.7), (t0 + 21e-9, 1.7), (t0 + 22e-9, 1.5), (2e-6, 1.5)]
        yield f"prc_phase{phase:.2f}".replace(".", "p"), head() + lif(1, [(t, v + OFFSET) for t, v in points]) + tail(2e-6, ["a1", "X1:p"], 0.5e-9)


def coupled_pairs():
    for name, V1, V2, R, C, delay, stop in PAIRS:
        lines = head() + lif(1, step(V1, 0)) + lif(2, step(V2, delay))
        lines += [f"RC (a1 a2) resistor r={R:.9g}"] if R else []
        lines += [f"CC (a1 a2) capacitor c={C:.9g}"] if C else []
        yield "pair_" + name, lines + tail(stop, ["a1", "a2", "X1:p", "X2:p"], 0.5e-9)


def synchronization_range():
    for R in (10e3, 20e3, 40e3):
        for V2 in np.round(np.arange(1.30, 1.7001, 0.01), 3):
            lines = head() + lif(1, step(1.5, 0)) + lif(2, step(V2, 0)) + [f"RC (a1 a2) resistor r={R:.9g}"]
            yield f"range_R{R / 1e3:.0f}k_V{V2:.2f}".replace(".", "p"), lines + tail(20e-6, ["X1:p", "X2:p"])


def capacitive_coupling():
    for C in (1e-12, 2e-12, 5e-12, 10e-12, 20e-12):
        for d in (0.1, 0.2, 0.3, 0.4, 0.5):
            lines = head() + lif(1, step(1.5, 0)) + lif(2, step(1.5, d * MODEL_PERIOD)) + [f"CC (a1 a2) capacitor c={C:.9g}"]
            yield f"capacitive_C{C * 1e12:g}p_d{d:.1f}".replace(".", "p"), lines + tail(10e-6, ["X1:p", "X2:p"])


def split_load_pairs():
    for sign in ("positive", "negative"):
        for R in (50e3, 100e3, 200e3):
            for d in (0.1, 0.25, 0.4):
                lines = head(True) + split_load(1, 0.0) + split_load(2, d * SPLIT_LOAD_PERIOD)
                lines += [link(j, p, q, R, "1u", SPLIT_LOAD_VOLTAGE) for j, (p, q) in enumerate(link_nodes(1, 2, sign == "positive"))]
                yield f"split_{sign}_R{R / 1e3:.0f}k_d{d:.2f}".replace(".", "p"), lines + tail(10e-6, ["X1:p", "X2:p"])
        lines = head(True) + split_load(1, 0.0, OFFSET) + split_load(2, 0.25 * 199.0e-9, OFFSET)
        lines += [link(j, p, q, 25e3, "1u", 0.647) for j, (p, q) in enumerate(link_nodes(1, 2, sign == "positive"))]
        yield f"split_{sign}_R25k_d0p25_fem", lines + tail(8e-6, ["a1", "b1", "a2", "b2", "X1:p", "X2:p"], 0.5e-9)


def all_to_all():
    for R in (50, 60, 70, 80, 90, 100, 110, 120, 130, 150, 200, 300, 500):
        lines, j = head(), 0
        for k, dV in enumerate(np.linspace(-0.06, 0.06, 10)):
            lines += lif(k + 1, step(1.5 + dV, 0))
        for a in range(10):
            for b in range(a + 1, 10):
                lines.append(f"RC{j} (a{a + 1} a{b + 1}) resistor r={1e3 * R:.9g}")
                j += 1
        yield f"network_R{R}k", lines + tail(20e-6, [f"X{k + 1}:p" for k in range(10)])


def associative_memory():
    P = np.array([[1.0 if c == "#" else -1.0 for c in PATTERNS[k]] for k in PATTERNS])
    W = P.T @ P / 3.0
    np.fill_diagonal(W, 0.0)
    rng = np.random.default_rng(2026)
    for flips in (2, 4, 6, 8):
        for name, pattern in zip(PATTERNS, P):
            for trial in range(5):
                x = pattern.copy()
                x[rng.choice(25, flips, replace=False)] *= -1
                lines, j = head(True), 0
                for k in range(25):
                    lines += split_load(k, 0.0 if x[k] > 0 else SPLIT_LOAD_PERIOD / 2)
                for i in range(25):
                    for k in range(i + 1, 25):
                        if abs(W[i, k]) < 1e-9:
                            continue
                        for p, q in link_nodes(i, k, W[i, k] > 0):
                            lines.append(link(j, p, q, 50e3 / abs(W[i, k]), "2u", SPLIT_LOAD_VOLTAGE))
                            j += 1
                yield f"memory_{name}_flips{flips}_trial{trial}", lines + tail(16e-6, [f"X{k}:p" for k in range(25)])


GROUPS = (phase_response, coupled_pairs, synchronization_range, capacitive_coupling, split_load_pairs, all_to_all, associative_memory)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(HERE / "oscillators"))
    out = Path(parser.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    for group in GROUPS:
        n = 0
        for name, lines in group():
            (out / f"{name}.scs").write_text("\n".join(lines))
            n += 1
        print(f"{group.__name__}: {n} netlists")
