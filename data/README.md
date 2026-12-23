# Data format

[English](../README.md) · [简体中文](../README_CN.md) · [Training recipes](../docs/training.md)

Run `python make_waveforms.py` from the repository root. It generates stimuli and simulation lists. You must supply the finite-element model and run the simulations separately. Add the simulation results as CSV files with the columns below. Extra columns are ignored.

| Folder | Written by `make_waveforms.py` | To be added |
|---|---|---|
| `D1`, `D2`, `D3` | `runs.csv`, `waves/<name>.txt` | `<name>.csv` for each run |
| `LIF` | `runs.csv` | `<name>.csv` for each circuit, optional `boundaries.csv` |
| `impedance` | `sweep.csv` | `impedance.csv`, `operating_points.csv` |

## D1, D2 and D3: transient waveforms

| Dataset | Training | Held out | Main use |
| --- | ---: | ---: | --- |
| D1 | 34 | 7 | Initial electrical and thermal fits |
| D2 | 12 | 2 | Behavior near the holding condition and during ramp-down |
| D3 | 13 | 2 | Low-resistance loads after turn-on |

A voltage source drives the device through the series resistor `R_L_ohm`. The source waveform is the two-column file `waves/<name>.txt` (time in s, voltage in V, linear interpolation). `runs.csv` gives the split (`train` or `test`), the end time, the output interval and the largest time step (`free` means no limit).

| Column of `<name>.csv` | Meaning |
|---|---|
| `t_s` | time |
| `Vdevice_V` | voltage across the device |
| `I_A` | device current |
| `Tfil_mean_K` | mean temperature of the filament |
| `Tlayer_mean_K` | mean temperature of the whole oxide layer |
| `Pfil_W` | Joule heat in the filament |

## LIF: circuit validation

The ten LIF cases are for validation. The input resistor `Rs_ohm` connects the source to the device, and the capacitor `C_F` is in parallel with the device. The source rises from 0.1 mV to `Vin_V` + 0.1 mV in 1 ns and then stays constant.

| Column of `<name>.csv` | Meaning |
|---|---|
| `t_s` | time |
| `Vin_V` | source voltage |
| `Idev_A` | device current |

`boundaries.csv` has the columns `Rs_ohm`, `C_F` and `Vin_V`, where `Vin_V` is the source voltage at the oscillation boundary of the circuit. If it is present, `evaluate.py` prints the deviation of the model.

## impedance: DC and small-signal data

`sweep.csv` lists 37 currents and 19 frequencies per current (703 rows). The full sweep extends to 1 GHz. The reported impedance metric uses only frequencies up to 200 MHz.

| File | Columns |
|---|---|
| `impedance.csv` | `I_uA`, `f_MHz`, `ReZ`, `ImZ` (device impedance in ohm) |
| `operating_points.csv` | `I_uA`, `Vdev_V`, `Tfil_mean_K`, `Tlayer_mean_K` |

All operating points need the same number of frequencies, and the currents must agree with `sweep.csv` within 0.05 µA. The points at 95, 82, 77, 50 and 25 µA are held out from the last training stage.
