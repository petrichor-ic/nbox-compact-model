import jax
import jax.numpy as jnp
import numpy as np


class SmallSignal:
    def __init__(self, model):
        self.model = model

    def current(self, params, x, V):
        return 1e3 * V / self.model.resistance(params, x)

    def residual(self, params, z, I0):
        x, V = z[:-1], z[-1]
        return jnp.concatenate([self.model.rhs(params, x, V), (self.current(params, x, V) - I0)[None] / 10.0])

    def operating_point(self, params, z, I0, steps=6):
        for _ in range(steps):
            J = jax.jacfwd(lambda zz: self.residual(params, zz, I0))(z)
            z = z - jnp.linalg.solve(J, self.residual(params, z, I0))
        return z

    def impedance(self, params, z, f_mhz):
        x, V = z[:-1], z[-1]
        A = jax.jacfwd(lambda xx: self.model.rhs(params, xx, V))(x)
        b = jax.jacfwd(lambda vv: self.model.rhs(params, x, vv))(V)
        c = jax.grad(lambda xx: self.current(params, xx, V))(x)
        d = jax.grad(lambda vv: self.current(params, x, vv))(V)
        s = 2j * jnp.pi * jnp.asarray(f_mhz) * 1e-3
        eye = jnp.eye(x.shape[0])
        Y = d + jax.vmap(lambda si: c @ jnp.linalg.solve(si * eye - A, b.astype(complex)))(s)
        return 1e6 / Y

    def lif_loop(self, params, z, Rs, C, f0, steps=4):
        def total(f):
            w = 2 * jnp.pi * f * 1e6
            return self.impedance(params, z, jnp.atleast_1d(f))[0] + 1e3 * Rs / (1 + 1j * w * 1e3 * Rs * C * 1e-12)

        f = jnp.asarray(f0)
        for _ in range(steps):
            f = f - jnp.imag(total(f)) / jax.grad(lambda x: jnp.imag(total(x)))(f)
        return jnp.real(total(f)), f

    def walk(self, params, currents, steps=12):
        currents = np.asarray(currents)
        order = np.argsort(-currents)
        solve = jax.jit(lambda p, z, I0: self.operating_point(p, z, I0, steps))
        z = self.model.dc_guess(params, currents[order[0]])
        out = [None] * len(currents)
        for i in order:
            z = solve(params, z, currents[i])
            out[i] = z
        return jnp.stack(out)

    def oscillation_boundary(self, params, Rs, C):
        op = jax.jit(lambda z, I0: self.operating_point(params, self.operating_point(params, z, I0), I0))
        loop = jax.jit(lambda z, f0: self.lif_loop(params, z, Rs, C, f0))
        z = self.model.dc_guess(params, 130.0)
        for I0 in np.linspace(130.0, 60.0, 15):
            z = op(z, I0)
        f0 = 8.8 * np.sqrt(58.0 / C)
        previous = None
        for I0 in np.arange(60.0, 110.0, 1.0):
            z = op(z, I0)
            h, f = (float(x) for x in loop(z, f0))
            if previous is not None and np.isfinite(previous[1]) and np.sign(previous[1]) != np.sign(h):
                a, ha, za = previous
                b, hb, zb, fb = I0, h, z, f
                for _ in range(30):
                    c = b - hb * (b - a) / (hb - ha)
                    zc = op(za, c)
                    hc, fc = (float(x) for x in loop(zc, fb))
                    a, ha, za, b, hb, zb, fb = b, hb, zb, c, hc, zc, fc
                    if abs(hc) < 1e-6:
                        break
                return {"Vin_V": float(zb[-1]) + 1e-3 * Rs * b, "I_uA": float(b), "f_MHz": fb}
            previous = (I0, h, z)
        return None
