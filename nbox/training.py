import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import circuits
from .small_signal import SmallSignal


def optimize(params, keys, loss, steps, lr, refresh=None, sampler=None, log=None, every=100):
    free = {k: params[k] for k in keys}
    schedule = optax.exponential_decay(lr, max(steps // 3, 1), 0.3)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(schedule))
    state = opt.init(free)

    @jax.jit
    def step(free, state, batch, aux):
        value, grad = jax.value_and_grad(lambda f: loss({**params, **f}, batch, aux))(free)
        update, state = opt.update(grad, state, free)
        return optax.apply_updates(free, update), state, value

    aux, start = None, time.time()
    for i in range(steps):
        if refresh is not None and i % 10 == 0:
            aux = refresh({**params, **free}, aux)
        new, state, value = step(free, state, sampler() if sampler else None, aux)
        if not np.isfinite(float(value)):
            log(f"step {i}: non-finite loss, stage stopped")
            break
        free = new
        if log and (i % every == 0 or i == steps - 1):
            log(f"step {i:6d}  loss {float(value):.4e}  {time.time() - start:.0f} s")
    return {**params, **free}


def static_loss(model, runs):
    I, P, Pf, T1, T2 = (np.concatenate([r[k] for r in runs]) for k in ("I", "P", "Pf", "T1", "T2"))
    a, b = np.abs(I) > 2.0, np.abs(I) > 20.0
    lnG = jnp.log(I[a] ** 2 / Pf[a])
    lnR = jnp.log(1e3 * (P[b] - Pf[b]) / I[b] ** 2)
    T1a, T2a, T1b, T2b = (jnp.asarray(x) for x in (T1[a], T2[a], T1[b], T2[b]))

    def loss(params, batch, aux):
        e1 = model.log_conductance(params, T1a, T2a) - lnG
        e2 = jnp.log(model.spreading_resistance(params, T1b, T2b)) - lnR
        return jnp.mean(e1 ** 2) + 0.3 * jnp.mean(e2 ** 2)

    return loss


def waveform_error(x, y, scale, mask):
    return (((x - y) / scale[:, None]) ** 2 * mask).sum(1) / mask.sum(1)


def thermal_loss(model, batch):
    def loss(params, _, aux):
        T1, T2 = jax.vmap(lambda t, Pf, Ps: circuits.driven_by_power(model, params, t, Pf, Ps))(batch["t"], batch["Pf"], batch["Ps"])
        e1 = waveform_error(T1, batch["T1"], batch["dT1max"], batch["mask"])
        e2 = waveform_error(T2, batch["T2"], batch["dT2max"], batch["mask"])
        return jnp.mean(e1) + 0.3 * jnp.mean(e2)

    return loss


def trajectory_error(I, T1, T2, B):
    return (waveform_error(I, B["I"], B["Imax"], B["mask"]) + 0.5 * waveform_error(T1, B["T1"], B["dT1max"], B["mask"])
            + 0.1 * waveform_error(T2, B["T2"], B["dT2max"], B["mask"]))


def open_loop_loss(model):
    def loss(params, B, aux):
        I, T1, T2 = jax.vmap(lambda t, V: circuits.driven_by_voltage(model, params, t, V))(B["t"], B["V"])
        return jnp.mean(trajectory_error(I, T1, T2, B))

    return loss


def closed_loop_loss(model, w_voltage=0.0, w_low_current=0.0):
    def loss(params, B, aux):
        V, I, T1, T2 = jax.vmap(lambda t, wt, wv, RL: circuits.series_resistor(model, params, t, wt, wv, RL))(
            B["t"], B["wt"], B["wv"], B["RL"])
        e = trajectory_error(I, T1, T2, B)
        on = B["mask"] * (B["I"] > 30.0) * (B["I"] < 150.0) * (B["RL"][:, None] >= 10.0)
        low = B["mask"] * (B["I"] > 5.0) * (B["I"] < 150.0) * (B["RL"][:, None] <= 2.0)
        e = e + w_voltage * ((V - B["V"]) ** 2 * on).sum(1) / jnp.maximum(on.sum(1), 1.0)
        e = e + w_low_current * (((I - B["I"]) / 100.0) ** 2 * low).sum(1) / jnp.maximum(low.sum(1), 1.0)
        return jnp.mean(e)

    return loss


class ImpedanceLoss:
    def __init__(self, model, points, w_impedance, w_voltage, w_temperature):
        self.model, self.points, self.ss = model, points, SmallSignal(model)
        self.weights = jnp.array([w_impedance, w_voltage, w_temperature])
        self.newton = jax.jit(jax.vmap(self.ss.operating_point, (None, 0, 0)))
        self.start = jax.jit(jax.vmap(lambda p, I0: self.ss.operating_point(p, model.dc_guess(p, I0), I0, 4), (None, 0)))

    def refresh(self, params, states):
        I = self.points["I"]
        if not getattr(self.model, "CONTINUATION", True):
            states = self.start(params, I) if states is None else self.newton(params, states, I)
            bad = ~jnp.isfinite(states).all(1)
            return jnp.where(bad[:, None], self.start(params, I), states) if bool(bad.any()) else states
        if states is None:
            states = self.ss.walk(params, I)
        return self.newton(params, self.newton(params, states, I), I)

    def terms(self, params, states):
        def one(z, D):
            z = self.ss.operating_point(params, jax.lax.stop_gradient(z), D["I"], 2)
            e = jnp.abs(self.ss.impedance(params, z, D["f"]) - D["Z"]) ** 2 / (jnp.abs(D["Z"]) + D["floor"]) ** 2
            T1, T2 = self.model.temperatures(z[:-1])
            return jnp.stack([jnp.mean(e), (1e3 * (z[-1] - D["V"])) ** 2, (T1 - D["T1"]) ** 2 + (T2 - D["T2"]) ** 2])

        return jax.vmap(one)(states, self.points)

    def __call__(self, params, batch, states):
        return jnp.mean(self.terms(params, states) @ self.weights)
