import jax
import jax.numpy as jnp
import numpy as np

CURRENT_SCALE = 100.0


def init_params(key, hidden):
    k = jax.random.split(key, 4)

    def normal(a, b, kk):
        return jax.random.normal(kk, (a, b)) / np.sqrt(a)

    return {"Wx": normal(3, 3 * hidden, k[0]), "Wh": normal(hidden, 3 * hidden, k[1]), "b": jnp.zeros(3 * hidden),
            "W1": normal(hidden + 3, 32, k[2]), "b1": jnp.zeros(32), "W2": normal(32, 1, k[3]) * 0.1, "b2": jnp.zeros(1)}


def cell(p, h, V, dt):
    n = h.shape[-1]
    x = jnp.stack([V, V * V, dt + 0.0 * V], -1)
    gx, gh = x @ p["Wx"] + p["b"], h @ p["Wh"]
    r = jax.nn.sigmoid(gx[..., :n] + gh[..., :n])
    z = jax.nn.sigmoid(gx[..., n:2 * n] + gh[..., n:2 * n])
    c = jnp.tanh(gx[..., 2 * n:] + r * gh[..., 2 * n:])
    h = (1 - z) * c + z * h
    y = jnp.tanh(jnp.concatenate([h, x], -1) @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"]
    return h, CURRENT_SCALE * y[..., 0]


def rest(p):
    return jnp.zeros(p["Wh"].shape[0])


def newton(g, x, steps=8):
    def body(x, _):
        return x - g(x) / (jax.grad(g)(x) + 1e-12), None

    return jax.lax.scan(body, x, None, length=steps)[0]


def driven_by_voltage(p, V, dt):
    return jax.lax.scan(lambda h, x: cell(p, h, *x), rest(p), (V, dt))[1]


def series_resistor(p, vs, dt, RL):
    def f(carry, x):
        h, V = carry
        s, d = x
        V = newton(lambda v: v + 1e-3 * RL * cell(p, h, v, d)[1] - s, V)
        h, I = cell(p, h, V, d)
        return (h, V), I

    return jax.lax.scan(f, (rest(p), 0.0), (vs, dt))[1]


def lif_neuron(p, vin, Rs, C, dt=0.2):
    gs, cn = 1e3 / Rs, C * 1e3

    def f(carry, s):
        h, Va = carry
        V = newton(lambda v: cn * (v - Va) / dt - gs * (s - v) + cell(p, h, v, dt)[1], Va)
        h, I = cell(p, h, V, dt)
        return (h, V), I

    return jax.lax.scan(f, (rest(p), 0.0), vin)[1]


def steps_of(t):
    return np.diff(t, prepend=t[0])


def device_simulator(p):
    f = jax.jit(series_resistor)
    return lambda r: (r["t"], np.asarray(f(p, jnp.asarray(np.interp(r["t"], r["wt"], r["wv"])), jnp.asarray(steps_of(r["t"])), r["RL"])))


def lif_simulator(p, dt=0.2):
    f = jax.jit(lif_neuron)

    def simulate(c):
        t = np.arange(0.0, c["t"][-1] + 1e-9, dt)
        return t, np.asarray(f(p, jnp.asarray(np.interp(t, c["t"], c["Vin"])), c["Rs"], c["C"]))

    return simulate


def training_loss(runs):
    n = max(len(r["t"]) for r in runs)

    def pad(a, fill):
        return np.concatenate([a, np.full(n - len(a), fill)])

    V = jnp.array([pad(r["V"], r["V"][-1]) for r in runs])
    I = jnp.array([pad(r["I"], r["I"][-1]) for r in runs])
    dt = jnp.array([pad(steps_of(r["t"]), 0.0) for r in runs])
    mask = jnp.array([pad(np.ones(len(r["t"])), 0.0) for r in runs])
    scale = jnp.array([np.abs(r["I"]).max() for r in runs])

    def loss(p, batch, aux):
        e = (jax.vmap(lambda v, d: driven_by_voltage(p, v, d))(V, dt) - I) / scale[:, None]
        return jnp.mean((e ** 2 * mask).sum(1) / mask.sum(1))

    return loss
