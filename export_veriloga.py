import argparse
from pathlib import Path

import numpy as np

from nbox.proposed import BUMP_CENTERS, BUMP_WIDTH, KB
from nbox.storage import load_params

TEMPLATE = """`include "constants.vams"
`include "disciplines.vams"

module nbox_ts(p, n);
    inout p, n;
    electrical p, n;
    electrical {nodes};
    parameter real tamb = 300.0;
    parameter real cpar = 0.0;
    real {reals};

    analog begin
{body}
    end
endmodule
"""


def num(x):
    return repr(float(x))


def bumps(a, T):
    if a is None:
        return ""
    w = num(BUMP_WIDTH)
    return "".join(f" + ({num(k)})*exp(-(({T} - {num(c)})/{w})*(({T} - {num(c)})/{w}))" for k, c in zip(np.asarray(a), BUMP_CENTERS))


def thermal_network(params):
    def value(k):
        return np.exp(np.asarray(params[k], dtype=float))

    capacitances = [("t1", value("log_c1")), ("t3", value("log_c3")), ("t2", value("log_c2"))]
    fixed = [("t1", "t2", value("log_g12")), ("t3", "t2", value("log_g32")), ("t3", None, value("log_g3a")), ("t2", None, value("log_g2a"))]
    scaled = [("t1", "t3", value("log_g13"))]
    if "ps_w" not in params:
        return capacitances, fixed, scaled, [("t3", 1.0)]
    share = value("ps_w") / value("ps_w").sum()
    latent = [f"tx{j + 1}" for j in range(len(np.asarray(params["log_cx"])))]
    fixed.append(("t1", None, value("log_g1a")))
    for j, x in enumerate(latent):
        g = value("log_gx")[j]
        capacitances.append((x, value("log_cx")[j]))
        scaled.append(("t1", x, g[0]))
        fixed += [("t3", x, g[1]), ("t2", x, g[2]), (x, None, value("log_gxa")[j])]
    for k, (a, b) in enumerate(zip(*np.triu_indices(len(latent), 1))):
        fixed.append((latent[a], latent[b], value("log_gxx")[k]))
    return capacitances, fixed, scaled, [("t3", share[0]), ("t2", share[1])] + [(x, share[2 + j]) for j, x in enumerate(latent)]


def to_veriloga(params):
    capacitances, fixed, scaled, sources = thermal_network(params)
    reals = ["T1", "T2", "u0", "u1", "uk", "Gf", "Rsk", "Rd", "Id", "Pf", "Ps", "kf", "kc"]
    body = ["T1 = max(tamb + V(t1), 200.0);", "T2 = max(tamb + V(t2), 200.0);", "u0 = 1000.0 / T1;", "u1 = (T2 - tamb) / 100.0;", "uk = T1 / 1000.0;"]

    def network(name, layers, inputs):
        for i, layer in enumerate(layers):
            w, b = np.asarray(layer["w"]), np.asarray(layer["b"])
            outputs = []
            for j in range(w.shape[1]):
                expression = num(b[j]) + " + " + " + ".join(f"({num(w[k, j])})*{inputs[k]}" for k in range(w.shape[0]))
                variable = f"{name}{i}_{j}"
                reals.append(variable)
                body.append(f"{variable} = {expression if i == len(layers) - 1 else f'tanh({expression})'};")
                outputs.append(variable)
            inputs = outputs
        return inputs[0]

    g = network("hg", params["g_nn"], ["u0", "u1"])
    body.append(f"Gf = limexp({num(params['lnG0'])} - {num(params['Ea'])} / (2.0 * {KB!r} * T1) + {g}{bumps(params.get('g_rbf'), 'T1')});")
    body.append(f"Rsk = exp({num(params['log_Rs'])} + {network('hr', params['r_nn'], ['uk'])});")
    body.append(f"kf = exp({network('hk', params['k_nn'], ['uk'])}{bumps(params.get('k_rbf'), 'T1')});")
    body.append(f"kc = exp({network('hc', params['c_nn'], ['uk'])});" if "c_nn" in params else "kc = 1.0;")
    body += ["Rd = 1e3 * Rsk + 1e6 / Gf;", "Id = V(p, n) / Rd;", "Pf = 1e12 * Id * Id / Gf;", "Ps = 1e9 * Id * Id * Rsk;",
             "I(p, n) <+ Id + cpar * ddt(V(p, n));"]
    for node, c in capacitances:
        body.append(f"I({node}) <+ {num(c * 1e-9)}{' * kc' if node == 't1' else ''} * ddt(V({node}));")
    for a, b, g in fixed:
        branch = a if b is None else f"{a}, {b}"
        body.append(f"I({branch}) <+ {num(g)} * V({branch});")
    for a, b, g in scaled:
        body.append(f"I({a}, {b}) <+ {num(g)} * kf * V({a}, {b});")
    body.append("I(t1) <+ -Pf;")
    body += [f"I({node}) <+ -{num(share)} * Ps;" for node, share in sources]
    return TEMPLATE.format(nodes=", ".join(c[0] for c in capacitances), reals=", ".join(reals), body="\n".join("        " + line for line in body))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", nargs="?", default="weights/proposed.npz")
    parser.add_argument("--out", default="spectre/nbox_ts.va")
    args = parser.parse_args()
    Path(args.out).write_text(to_veriloga(load_params(args.weights)))
