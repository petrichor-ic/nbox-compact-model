import jax
import jax.numpy as jnp
import numpy as np

from .circuits import integrate
from .networks import mlp, mlp_init

N_STATES = 5
T1_SCALE, T2_SCALE = 500.0, 100.0
CONTINUATION = False


def init_params(key, hidden=16):
    k1, k2 = jax.random.split(key)
    return {
        "g0": jnp.array(np.log(6.5)),
        "G_nn": mlp_init(k1, (N_STATES, hidden, hidden, 1), scale_last=1e-2),
        "F_nn": mlp_init(k2, (N_STATES + 2, hidden, hidden, N_STATES), scale_last=1e-2),
        "log_rate": jnp.log(jnp.array([0.5, 0.2, 0.1, 0.05, 0.02])),
    }


def n_states(params):
    return N_STATES


def initial_state(params):
    return jnp.zeros(N_STATES)


def conductance(params, s):
    return jnp.exp(params["g0"] + mlp(params["G_nn"], s)[..., 0])


def resistance(params, s):
    return 1e3 / conductance(params, s)


def rhs(params, s, V):
    x = jnp.concatenate([s, jnp.stack([V, V * V])])
    return jnp.exp(params["log_rate"]) * (mlp(params["F_nn"], x) - mlp(params["F_nn"], jnp.zeros(N_STATES + 2)))


def temperatures(ss):
    return 300.0 + T1_SCALE * ss[..., 0], 300.0 + T2_SCALE * ss[..., 1]


def dc_guess(params, I0, t_end=2e4, n=300):
    t = jnp.concatenate([jnp.zeros(1), jnp.geomspace(1e-2, t_end, n)])
    s = integrate(lambda tt, s: rhs(params, s, I0 / conductance(params, s)), initial_state(params), t, 2)[-1]
    return jnp.concatenate([s, (I0 / conductance(params, s))[None]])
