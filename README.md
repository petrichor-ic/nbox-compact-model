# NbOx threshold memristor compact model

**English** · [简体中文](README_CN.md) · [Data format](data/README.md) · [Training recipes](docs/training.md)

This repository accompanies *Physics-Embedded Neural Compact Model of an NbOx Threshold Memristor from Multiphysics Finite-Element Data*.

The model couples Joule heating to temperature-dependent filament conductance and spreading resistance. Small neural networks correct the electrical and thermal relations. The same **450 fitted parameters** are available as [JAX weights](weights/proposed.npz) and a [two-terminal Verilog-A module](spectre/nbox_ts.va) for Cadence Spectre.

![Predicted device current under a triangular voltage drive and in a leaky integrate-and-fire circuit](docs/response.png)

*Model predictions at 300 K.* Left, a 0–2–0 V source ramp with 1 µs edges drives the device through 5 kΩ. The horizontal axis shows the voltage across the device. Right, a leaky integrate-and-fire (LIF) circuit responds to a 1.5 V step. Both sources include a 0.1 mV offset.

## Quick start

Run the following commands from the repository root with Python 3.12 or 3.13. The pretrained example runs on a CPU without Spectre or finite-element data.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python evaluate.py --out result.json
```

On Windows PowerShell, replace the activation command with `.\.venv\Scripts\Activate.ps1`.

The first run compiles JAX functions. Look for `proposed: 450 parameters` followed by **five LIF circuit cases**. For each boundary found, `result.json` records the supply voltage (`Vin_V`), bias current (`I_uA`) and small-signal frequency (`f_MHz`). These are model predictions. Reference errors require the corresponding simulation files.

For example, the 15 kΩ, 58 pF circuit gives a boundary near **1.7995 V** at **78.51 µA** and **8.81 MHz**. This is the frequency at the boundary, distinct from the firing rate under the 1.5 V drive shown above.

To regenerate the figure, install the optional plotting dependency and run the example.

```bash
python -m pip install matplotlib
python -m docs.plot_example
```

## Circuit simulation

The bundled module `nbox_ts(p, n)` works directly in Spectre. Keep `tamb=300` K, the training condition. The optional parallel capacitance `cpar` is in farads and defaults to zero. For a complete example, see [lif_1p50.scs](spectre/lif/lif_1p50.scs).

With a licensed `spectre` executable on your PATH, Bash, Python 3 and GNU xargs, run the four LIF examples in parallel.

```bash
bash spectre/run_all.sh lif 4
```

Inspect the logs in `spectre/lif/raw/`, check `spectre/lif/failed.txt` and look for four CSV files in `spectre/lif/csv/`. The CSV time column is in ns.

| Group | Examples |
| --- | --- |
| [device](spectre/device/) | 11 held-out voltage waveforms with series loads |
| [lif](spectre/lif/) | LIF circuits driven at 1.0, 1.2, 1.5 and 1.8 V |
| [neurons](spectre/neurons/) | 31 netlists covering 23 two-channel neuron behaviors |
| [oscillators](spectre/make_oscillator_netlists.py) | Run `python spectre/make_oscillator_netlists.py` to generate 261 netlists for phase response, coupling, synchronization, networks and associative memory |

## Training and validation

**Finite-element (FEM) results are not included.** Run `python make_waveforms.py` to generate voltage inputs, run lists and the impedance sweep. Run the FEM simulations separately and supply the [required CSV files](data/README.md). The default training run uses D1–D3 and impedance data. LIF traces are for validation.

```bash
python train.py --out runs/seed0 --seed 0
python evaluate.py runs/seed0/final.npz --out runs/seed0/result.json
python export_veriloga.py runs/seed0/final.npz --out runs/seed0/nbox_ts.va
```

The explicit export path preserves the bundled module. See [training recipes](docs/training.md) for the nine stages, ablations, shared-network, neural ODE and GRU baselines, and model units.

### Reported results for the bundled weights

These values come from the original FEM comparison. Running the quick start alone cannot reproduce them.

| Metric | Reference set | Reported error |
| --- | --- | ---: |
| Device current | 11 held-out waveforms | 0.70% mean |
| LIF firing frequency | 9 circuits with frequency comparisons | 0.25% mean absolute, 0.42% maximum |
| Complex impedance, 0.1–200 MHz | All 37 operating points | 1.6% mean |
| Complex impedance, 0.1–200 MHz | 5 held-out points within the 37 | 1.9% mean |
| DC device voltage | 37 operating points | 0.04 mV maximum absolute |

[Current error](nbox/metrics.py) is the waveform RMSE divided by the peak absolute reference current. The impedance metric normalizes the complex error at each frequency by the reference magnitude plus 100 Ω, then takes the RMS over frequency. The LIF run list contains ten cases. A frequency comparison requires spiking in both traces.

## Code guide

| Task | Source |
| --- | --- |
| Inspect the electrothermal equations and correction networks | [proposed.py](nbox/proposed.py), [networks.py](nbox/networks.py) |
| Simulate transients, DC operating points and impedance | [circuits.py](nbox/circuits.py), [small_signal.py](nbox/small_signal.py) |
| Load datasets, train and evaluate | [data.py](nbox/data.py), [training.py](nbox/training.py), [evaluate.py](evaluate.py) |
| Compare baseline models | [shared.py](nbox/shared.py), [node.py](nbox/node.py), [gru.py](nbox/gru.py) |
