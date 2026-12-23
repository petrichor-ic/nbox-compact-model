import jax
import jax.numpy as jnp


def integrate(f, y0, t, substeps):
    eye = jnp.eye(y0.shape[0])

    def interval(y, bounds):
        t0, t1 = bounds
        h = (t1 - t0) / substeps

        def substep(y, j):
            tm = t0 + (j + 0.5) * h
            J = jax.jacfwd(lambda yy: f(tm, yy))(y)
            return y + h * jnp.linalg.solve(eye - 0.5 * h * J, f(tm, y)), None

        y, _ = jax.lax.scan(substep, y, jnp.arange(substeps))
        return y, y

    _, ys = jax.lax.scan(interval, y0, (t[:-1], t[1:]))
    return jnp.concatenate([y0[None], ys], 0)


def driven_by_power(model, params, t, Pf, Ps, substeps=2):
    ys = integrate(lambda tt, y: model.heat_flow(params, y, jnp.interp(tt, t, Pf), jnp.interp(tt, t, Ps)),
                   model.initial_state(params), t, substeps)
    return model.temperatures(ys)


def driven_by_voltage(model, params, t, V, substeps=2):
    ys = integrate(lambda tt, y: model.rhs(params, y, jnp.interp(tt, t, V)), model.initial_state(params), t, substeps)
    I = 1e3 * V / jax.vmap(lambda y: model.resistance(params, y))(ys)
    return (I, *model.temperatures(ys))


def series_resistor(model, params, t, wt, wv, RL, substeps=2):
    def current(tt, y):
        return 1e3 * jnp.interp(tt, wt, wv) / (RL + model.resistance(params, y))

    def f(tt, y):
        return model.rhs(params, y, jnp.interp(tt, wt, wv) - 1e-3 * current(tt, y) * RL)

    ys = integrate(f, model.initial_state(params), t, substeps)
    I = jax.vmap(current)(t, ys)
    V = jnp.interp(t, wt, wv) - 1e-3 * I * RL
    return (V, I, *model.temperatures(ys))


def lif_neuron(model, params, t, wt, wv, Rs=15.0, C=58.0, substeps=4):
    n = model.n_states(params)
    gs, cn = 1e3 / Rs, C * 1e3

    def f(tt, y):
        VA = y[n]
        I = 1e3 * VA / model.resistance(params, y[:n])
        dV = (gs * (jnp.interp(tt, wt, wv) - VA) - I) / cn
        return jnp.concatenate([model.rhs(params, y[:n], VA), dV[None]])

    ys = integrate(f, jnp.concatenate([model.initial_state(params), jnp.zeros(1)]), t, substeps)
    VA = ys[:, n]
    I = 1e3 * VA / jax.vmap(lambda y: model.resistance(params, y))(ys[:, :n])
    return (VA, I, *model.temperatures(ys[:, :n]))
