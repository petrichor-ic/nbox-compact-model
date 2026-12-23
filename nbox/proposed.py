import jax
import jax.numpy as jnp
import numpy as np

from .networks import mlp, mlp_init

KB = 8.617333262e-5
TAMB = 300.0
BUMP_CENTERS = np.linspace(300.0, 500.0, 9)
BUMP_WIDTH = 25.0

NETWORK_KEYS = ("g_nn", "r_nn", "k_nn", "c_nn")
ELECTRICAL_KEYS = ("lnG0", "Ea", "g_nn", "log_Rs", "r_nn")
THERMAL_KEYS = ("log_c1", "log_c3", "log_c2", "log_g13", "k_nn", "log_g12", "log_g32", "log_g3a", "log_g2a",
                "log_g1a", "log_cx", "log_gx", "log_gxa", "log_gxx", "ps_w", "c_nn", "k_rbf")


def init_params(key):
    k1, k2, k3 = jax.random.split(key, 3)
    return {
        "lnG0": jnp.array(np.log(6.5) + 0.31 / (2 * KB * 300.0)),
        "Ea": jnp.array(0.31),
        "g_nn": mlp_init(k1, (2, 16, 16, 1)),
        "log_Rs": jnp.array(np.log(1.2)),
        "r_nn": mlp_init(k2, (1, 8, 1)),
        "log_c1": jnp.array(np.log(0.2)),
        "log_c3": jnp.array(np.log(0.5)),
        "log_c2": jnp.array(np.log(3.0)),
        "log_g13": jnp.array(np.log(0.15)),
        "k_nn": mlp_init(k3, (1, 8, 1)),
        "log_g12": jnp.array(np.log(0.02)),
        "log_g32": jnp.array(np.log(0.2)),
        "log_g3a": jnp.array(np.log(0.3)),
        "log_g2a": jnp.array(np.log(5.0)),
    }


def zero_networks(params):
    params = dict(params)
    for k in NETWORK_KEYS:
        if k in params:
            last = params[k][-1]
            params[k] = params[k][:-1] + [{"w": jnp.zeros_like(last["w"]), "b": jnp.zeros_like(last["b"])}]
    return params


def add_latent_nodes(params, n):
    new = {
        "log_g1a": jnp.array(np.log(1e-4)),
        "log_cx": jnp.array(np.log(0.05 * 10.0 ** np.arange(n))),
        "log_gx": jnp.full((n, 3), np.log(1e-4)),
        "log_gxa": jnp.full((n,), np.log(1e-4)),
        "log_gxx": jnp.full((n * (n - 1) // 2,), np.log(1e-4)),
        "ps_w": jnp.array([0.0] + [-8.0] * (1 + n)),
    }
    return {**new, **params}


def add_heat_capacity_network(params):
    return {"c_nn": mlp_init(jax.random.PRNGKey(7), (1, 8, 1)), **params}


def add_local_corrections(params):
    n = len(BUMP_CENTERS)
    return {"g_rbf": jnp.zeros(n), "k_rbf": jnp.zeros(n), **params}


def n_latent(params):
    return params["log_cx"].shape[0] if "log_cx" in params else 0


def n_states(params):
    return 3 + n_latent(params)


def bumps(a, T1):
    return (a * jnp.exp(-((jnp.asarray(T1)[..., None] - BUMP_CENTERS) / BUMP_WIDTH) ** 2)).sum(-1)


def log_conductance(params, T1, T2):
    x = jnp.stack([1000.0 / T1, (T2 - TAMB) / 100.0], axis=-1)
    y = params["lnG0"] - params["Ea"] / (2 * KB * T1) + mlp(params["g_nn"], x)[..., 0]
    return y + bumps(params["g_rbf"], T1) if "g_rbf" in params else y


def spreading_resistance(params, T1, T2=None):
    return jnp.exp(params["log_Rs"] + mlp(params["r_nn"], (T1 / 1000.0)[..., None])[..., 0])


def heat_loss_factor(params, T1, T2=None):
    y = mlp(params["k_nn"], (T1 / 1000.0)[..., None])[..., 0]
    return jnp.exp(y + bumps(params["k_rbf"], T1) if "k_rbf" in params else y)


def heat_capacity_factor(params, T1):
    if "c_nn" not in params:
        return 1.0
    return jnp.exp(mlp(params["c_nn"], (T1 / 1000.0)[..., None])[..., 0])


def thermal_network(params, y, Pf, Ps, kf, kc):
    T1, T3, T2, x = y[0], y[1], y[2], y[3:]
    c = {k: jnp.exp(params["log_" + k]) for k in ("c1", "c2", "c3", "g13", "g12", "g32", "g3a", "g2a")}
    q13 = kf * c["g13"] * (T1 - T3)
    q12 = c["g12"] * (T1 - T2)
    q32 = c["g32"] * (T3 - T2)
    q1 = Pf - q13 - q12
    q3 = q13 - q32 - c["g3a"] * (T3 - TAMB)
    q2 = q12 + q32 - c["g2a"] * (T2 - TAMB)
    if "ps_w" not in params:
        return jnp.stack([q1 / (c["c1"] * kc), (q3 + Ps) / c["c3"], q2 / c["c2"]])
    n = n_latent(params)
    share = jax.nn.softmax(params["ps_w"])
    gx = jnp.exp(params["log_gx"]) * jnp.stack([kf, 1.0, 1.0])
    qx = gx * (jnp.stack([T1, T3, T2])[None, :] - x[:, None])
    G = jnp.zeros((n, n)).at[np.triu_indices(n, 1)].set(jnp.exp(params["log_gxx"]))
    G = G + G.T
    qxx = G @ x - G.sum(1) * x
    d1 = (q1 - jnp.exp(params["log_g1a"]) * (T1 - TAMB) - qx[:, 0].sum()) / (c["c1"] * kc)
    d3 = (q3 + share[0] * Ps - qx[:, 1].sum()) / c["c3"]
    d2 = (q2 + share[1] * Ps - qx[:, 2].sum()) / c["c2"]
    dx = (share[2:] * Ps + qx.sum(1) + qxx - jnp.exp(params["log_gxa"]) * (x - TAMB)) / jnp.exp(params["log_cx"])
    return jnp.concatenate([jnp.stack([d1, d3, d2]), dx])


def heat_flow(params, y, Pf, Ps):
    return thermal_network(params, y, Pf, Ps, heat_loss_factor(params, y[0], y[2]), heat_capacity_factor(params, y[0]))


def initial_state(params):
    return jnp.full((n_states(params),), TAMB)


def resistance(params, y):
    return spreading_resistance(params, y[0], y[2]) + 1e3 * jnp.exp(-log_conductance(params, y[0], y[2]))


def rhs(params, y, V):
    I = 1e3 * V / resistance(params, y)
    Pf = I * I * jnp.exp(-log_conductance(params, y[0], y[2]))
    Ps = 1e-3 * I * I * spreading_resistance(params, y[0], y[2])
    return heat_flow(params, y, Pf, Ps)


def temperatures(ys):
    return ys[..., 0], ys[..., 2]


def dc_guess(params, I0):
    return jnp.concatenate([jnp.array([650.0, 450.0, 400.0] + [400.0] * n_latent(params)), jnp.array([0.625])])
