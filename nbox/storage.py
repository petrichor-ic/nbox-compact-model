import jax
import jax.numpy as jnp
import numpy as np


def flatten(tree, prefix=""):
    if isinstance(tree, dict):
        items = tree.items()
    elif isinstance(tree, (list, tuple)):
        items = enumerate(tree)
    else:
        return {prefix: np.asarray(tree)}
    out = {}
    for k, v in items:
        out.update(flatten(v, f"{prefix}/{k}" if prefix else str(k)))
    return out


def unflatten(flat):
    root = {}
    for path, value in flat.items():
        node, keys = root, path.split("/")
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = jnp.asarray(value)

    def listify(node):
        if not isinstance(node, dict):
            return node
        if node and all(k.isdigit() for k in node):
            return [listify(node[k]) for k in sorted(node, key=int)]
        return {k: listify(v) for k, v in node.items()}

    return listify(root)


def save_params(path, params):
    np.savez(path, **flatten(params))


def load_params(path):
    with np.load(path) as f:
        return unflatten({k: f[k] for k in f.files})


def count(params):
    return int(sum(np.size(x) for x in jax.tree_util.tree_leaves(params)))
