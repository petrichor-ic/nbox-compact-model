"""Generate the README figure from the bundled weights. Run as python -m docs.plot_example."""

from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from nbox import circuits, proposed
from nbox.storage import load_params


def main():
    params = load_params("weights/proposed.npz")
    # A_tri_1us_RL5k and LIF_Vin1p50. The sources include a 0.1 mV offset.
    t = jnp.linspace(0.0, 2030.0, 4061)
    voltage, current, *_ = circuits.series_resistor(
        proposed, params, t, jnp.array([0., 1000., 2000., 2030.]),
        jnp.array([0.0001, 2.0001, 0.0001, 0.0001]), 5.0, substeps=4,
    )
    time = jnp.linspace(0.0, 2000.0, 4001)
    _, spikes, *_ = circuits.lif_neuron(
        proposed, params, time, jnp.array([0., 1., 2000.]),
        jnp.array([0.0001, 1.5001, 1.5001]), Rs=15.0, C=58.0, substeps=4,
    )
    if not np.isfinite([voltage, current]).all() or not np.isfinite(spikes).all():
        raise ValueError("Non-finite simulation output")

    navy, teal, orange = "#192F50", "#00796E", "#C54B1C"
    plt.rcParams.update({"font.size": 10, "text.color": navy, "axes.labelcolor": navy,
                         "xtick.color": navy, "ytick.color": navy, "axes.edgecolor": "#B1C3D0"})
    fig, (iv, lif) = plt.subplots(1, 2, figsize=(10, 3.55), layout="constrained")
    for ax in (iv, lif):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#E3EBF0", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_ylabel("Device current (µA)")
    iv.set_title("Triangular drive  ·  5 kΩ", loc="left", pad=12, weight="bold")
    iv.plot(voltage[:2001], current[:2001], color=teal, lw=2, label="Rising source")
    iv.plot(voltage[2000:], current[2000:], color=orange, lw=1.8, ls="--", label="Falling source")
    iv.set_xlabel("Device voltage (V)")
    iv.legend(frameon=False, fontsize=9)
    lif.set_title("LIF response  ·  1.5 V, 15 kΩ, 58 pF", loc="left", pad=12, weight="bold")
    lif.plot(time / 1000, spikes, color=teal, lw=1.5)
    lif.set_xlabel("Time (µs)")
    lif.set_xlim(0, 2)
    fig.savefig(Path(__file__).with_name("response.png"), dpi=180, facecolor="white")


if __name__ == "__main__":
    main()
