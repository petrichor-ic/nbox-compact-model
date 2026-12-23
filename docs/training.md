# Training recipes and parameter reference

[English](../README.md) · [简体中文](../README_CN.md) · [Data format](../data/README.md)

Run the commands from the repository root after preparing the FEM results. The default configuration uses 59 training waveforms and 11 test waveforms. LIF circuits are reserved for evaluation.

## Staged optimization

| Stage | Fitted | Data | Steps |
|---|---|---|---|
| 1 | electrical relations | D1 | 12,000 |
| 2 | thermal network | D1 | 1,500 |
| 3 | whole model, closed loop | D1 | 300 |
| 4 | whole model, closed loop | D1, D2 | 300 |
| 5 | whole model, closed loop | D1 to D3 | 300 |
| 6 | thermal network with the latent node | D1 to D3 | 1,000 |
| 7 | stage 5 model with impedance and DC voltage | D1 to D3, impedance | 300 |
| 8 | electrical part of stage 7 with thermal part of stage 6 | D1 to D3, impedance | 300 |
| 9 | DC and impedance fit | 32 operating points | 1,000 |

Each stage writes a checkpoint. Rerun the same command to reuse completed stages. Use a fresh output directory after changing the dataset, seed, step count or model options. A short run with `--step-scale 0.01` still needs the input data. The original desktop CPU run took about 80 minutes for stages 4–9.

## Variants and baselines

| Model | Command |
|---|---|
| Proposed model | `python train.py --out runs/seed0 --seed 0` |
| D1-only model | `python train.py --out runs/d1 --d1-only` |
| Physics only (D1) | `python train.py --out runs/physics --d1-only --no-networks` |
| Without neural networks, all data | `python train.py --out runs/no_networks --no-networks` |
| Skip impedance fitting in stages 7–9, retain the stage 8 waveform fit | `python train.py --out runs/no_impedance --no-impedance` |
| Without D2 and D3 | `python train.py --out runs/no_d2_d3 --no-d2-d3` |
| Without the heat-capacity factor | `python train.py --out runs/no_kc --no-heat-capacity` |
| Without the localized corrections | `python train.py --out runs/no_local --no-local-corrections` |
| Without the latent node | `python train.py --out runs/no_latent --latent-nodes 0` |
| Other length of the last stage | `python train.py --out runs/last500 --final-steps 500` |
| Shared network (D1), all outputs depend on T1 and T2 | `python train.py --out runs/shared --model shared` |
| Shared network (D1), resistance and heat loss depend on T1 | `python train.py --out runs/shared_t1 --model shared-t1` |
| NODE, D1 | `python train_node.py --out runs/node_d1 --hidden 32 --d1-only` |
| NODE, D1 to D3 and impedance | `python train_node.py --out runs/node_h32 --hidden 32` |
| GRU (D1) | `python train_gru.py --out runs/gru --hidden 128 --steps 1500` |

## Units and parameter names

Inside the code, time is in ns, voltage in V, current in µA, power in µW, temperature in K, resistance in kΩ, heat capacity in 10⁻¹⁵ J/K and thermal conductance in µW/K.

| Name | Meaning |
|---|---|
| `lnG0`, `Ea` | conductance prefactor (logarithm) and activation energy in eV |
| `log_Rs` | reference spreading resistance |
| `g_nn`, `r_nn`, `k_nn`, `c_nn` | networks for the conductance, spreading resistance, heat-loss factor and heat-capacity factor |
| `g_rbf`, `k_rbf` | localized low-temperature corrections of the conductance and heat-loss factor |
| `log_c1`, `log_c2`, `log_c3`, `log_cx` | heat capacities of the filament, oxide layer, surrounding region and latent node |
| `log_g12`, `log_g13`, `log_g32`, `log_gx`, `log_gxx` | thermal conductances between nodes |
| `log_g1a`, `log_g2a`, `log_g3a`, `log_gxa` | thermal conductances to ambient |
| `ps_w` | distribution of the heat of the spreading resistance over the nodes |

## Evaluation examples

```bash
python evaluate.py runs/d1/final.npz --datasets D1
python evaluate.py runs/shared/final.npz --model shared --datasets D1
python evaluate.py runs/shared_t1/final.npz --model shared-t1 --datasets D1
python evaluate.py runs/node_h32/final.npz --model node
python evaluate.py runs/gru/final.npz --model gru --datasets D1
```

`--datasets` selects the transient datasets. LIF and impedance checks run separately when their files are present. GRU evaluation skips small-signal analysis. Both `train.py` and `train_node.py` read the D1, D2 and D3 test files for their final summary, even with `--d1-only`. The checkpoint is saved before that summary.
