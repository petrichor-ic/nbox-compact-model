import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


def mlp_init(key, sizes, scale_last=1e-3):
    layers, keys = [], jax.random.split(key, len(sizes) - 1)
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        w = jax.random.normal(keys[i], (a, b)) * np.sqrt(1.0 / a)
        if i == len(sizes) - 2:
            w = w * scale_last
        layers.append({"w": w, "b": jnp.zeros((b,))})
    return layers


def mlp(layers, x):
    for layer in layers[:-1]:
        x = jnp.tanh(x @ layer["w"] + layer["b"])
    return x @ layers[-1]["w"] + layers[-1]["b"]
