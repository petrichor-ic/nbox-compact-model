import jax
import jax.numpy as jnp
import numpy as np

from . import proposed
from .networks import mlp_init
from .proposed import KB, TAMB

HIDDEN = (16, 16)
ELECTRICAL_KEYS = ("lnG0", "Ea", "trunk", "head_e", "log_Rs")
THERMAL_KEYS = ("log_c1", "log_c3", "log_c2", "log_g13", "head_k", "log_g12", "log_g32", "log_g3a", "log_g2a")


class SharedNetwork:
    ELECTRICAL_KEYS = ELECTRICAL_KEYS
    THERMAL_KEYS = THERMAL_KEYS
    NETWORK_KEYS = ("trunk", "head_e", "head_k")

    def __init__(self, t1_only=False):
        self.t1_only = t1_only

    def init_params(self, key):
        params = proposed.init_params(key)
        for k in ("g_nn", "r_nn", "k_nn"):
            params.pop(k)
        k1, k2, k3 = jax.random.split(jax.random.fold_in(key, 11), 3)
        scale = np.sqrt(1.0 / HIDDEN[-1])
        params["trunk"] = mlp_init(k1, (2,) + HIDDEN, scale_last=1.0)
        params["head_e"] = {"w": jax.random.normal(k2, (HIDDEN[-1], 2)) * scale * 1e-3, "b": jnp.zeros((2,))}
        params["head_k"] = {"w": jax.random.normal(k3, (HIDDEN[-1], 1)) * scale * 1e-3, "b": jnp.zeros((1,))}
        return params

    def features(self, params, T1, T2):
        x = jnp.stack([1000.0 / T1, (T2 - TAMB) / 100.0], axis=-1)
        for layer in params["trunk"]:
            x = jnp.tanh(x @ layer["w"] + layer["b"])
        return x

    def reduced(self, T1, T2):
        return TAMB + 0.0 * T1 if self.t1_only else T2

    def log_conductance(self, params, T1, T2):
        head = params["head_e"]
        return params["lnG0"] - params["Ea"] / (2 * KB * T1) + (self.features(params, T1, T2) @ head["w"] + head["b"])[..., 0]

    def spreading_resistance(self, params, T1, T2):
        head = params["head_e"]
        return jnp.exp(params["log_Rs"] + (self.features(params, T1, self.reduced(T1, T2)) @ head["w"] + head["b"])[..., 1])

    def heat_flow(self, params, y, Pf, Ps):
        head = params["head_k"]
        kf = jnp.exp((self.features(params, y[0], self.reduced(y[0], y[2])) @ head["w"] + head["b"])[..., 0])
        return proposed.thermal_network(params, y, Pf, Ps, kf, 1.0)

    def resistance(self, params, y):
        return self.spreading_resistance(params, y[0], y[2]) + 1e3 * jnp.exp(-self.log_conductance(params, y[0], y[2]))

    def rhs(self, params, y, V):
        I = 1e3 * V / self.resistance(params, y)
        Pf = I * I * jnp.exp(-self.log_conductance(params, y[0], y[2]))
        Ps = 1e-3 * I * I * self.spreading_resistance(params, y[0], y[2])
        return self.heat_flow(params, y, Pf, Ps)

    n_states = staticmethod(proposed.n_states)
    initial_state = staticmethod(proposed.initial_state)
    temperatures = staticmethod(proposed.temperatures)
    dc_guess = staticmethod(proposed.dc_guess)
