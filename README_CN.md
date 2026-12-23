# NbOx 阈值忆阻器紧凑模型

[English](README.md) · **简体中文** · [有限元数据格式](data/README.md) · [训练配置与参数表](docs/training.md)

本仓库提供论文 *Physics-Embedded Neural Compact Model of an NbOx Threshold Memristor from Multiphysics Finite-Element Data* 的配套代码。

模型通过焦耳热和温度相关的电导、扩展电阻描述器件的电热反馈，并用小型神经网络修正电学与热学关系。仓库提供同一组 **450 个拟合参数**的两种实现，可用 [JAX 权重](weights/proposed.npz) 在 Python 中计算，也可将[双端 Verilog-A 模块](spectre/nbox_ts.va) 直接接入 Cadence Spectre 电路。

![模型预测的三角波驱动下器件伏安特性与 LIF 神经元电流响应](docs/response.png)

*300 K 下的模型预测。* 左图中，电压源经 5 kΩ 电阻驱动器件，电压从 0 V 升至 2 V，再降至 0 V，升降各用 1 µs。横轴表示器件两端的电压。右图为漏积分发放（LIF）电路在 1.5 V 阶跃激励下的器件电流。两组激励均叠加了 0.1 mV 偏置。

## 快速运行

在仓库根目录下使用 Python 3.12 或 3.13 执行以下命令。这个示例只需 CPU，无需安装 Spectre 或准备有限元数据。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python evaluate.py --out result.json
```

Windows PowerShell 用户请把第二行换成 `.\.venv\Scripts\Activate.ps1`。

首次运行时，JAX 需要编译计算函数。终端先显示 `proposed: 450 parameters`，随后给出 **5 组 LIF 电路**的振荡边界计算结果。找到边界时，`result.json` 会记录输入电压 `Vin_V`、工作点电流 `I_uA` 和小信号频率 `f_MHz`。要计算预测误差，还需要对应的参考数据。

例如，15 kΩ、58 pF 电路的振荡边界约为 **1.7995 V**，对应工作点电流 **78.51 µA**、小信号频率 **8.81 MHz**。该频率对应边界工作点，不能直接用来表示上图中 1.5 V 激励下的发放频率。

如需重绘上图，请安装可选的绘图库并运行示例。

```bash
python -m pip install matplotlib
python -m docs.plot_example
```

## 在 Spectre 中仿真

可直接调用双端模块 `nbox_ts(p, n)`。环境温度请保持为训练时的 `tamb=300` K。可选并联电容 `cpar` 的单位为 F，默认为 0。接线方式见 [1.5 V LIF 网表](spectre/lif/lif_1p50.scs)。

在已配置 Spectre 许可证、能从命令行调用 `spectre`，且装有 Bash、Python 3 和 GNU xargs 的环境中，运行下列命令可并行执行 4 个 LIF 示例。

```bash
bash spectre/run_all.sh lif 4
```

运行后查看 `spectre/lif/raw/` 中的日志和 `spectre/lif/failed.txt` 中的失败记录，并确认 `spectre/lif/csv/` 下有 4 个波形文件。CSV 时间列的单位为 ns。

| 网表组 | 仿真内容 |
| --- | --- |
| [device](spectre/device/) | 11 条留出波形经串联电阻驱动器件 |
| [lif](spectre/lif/) | 输入电压为 1.0、1.2、1.5 和 1.8 V 的 LIF 电路 |
| [neurons](spectre/neurons/) | 31 份网表，覆盖双通道神经元的 23 种行为 |
| [oscillators](spectre/make_oscillator_netlists.py) | 执行 `python spectre/make_oscillator_netlists.py` 生成 261 份网表，涵盖相位响应、耦合、同步、振荡器网络和联想记忆 |

## 训练与验证

**仓库未附有限元仿真结果。** 按以下顺序准备数据和训练模型。

1. 执行 `python make_waveforms.py`，生成激励波形、仿真清单和阻抗扫描表。
2. 使用有限元软件完成仿真，按[数据格式说明](data/README.md)放入 CSV 结果文件。默认训练使用 D1、D2、D3 和阻抗数据，LIF 波形用于验证。
3. 运行以下命令完成训练、评估和 Verilog-A 导出。

```bash
python train.py --out runs/seed0 --seed 0
python evaluate.py runs/seed0/final.npz --out runs/seed0/result.json
python export_veriloga.py runs/seed0/final.npz --out runs/seed0/nbox_ts.va
```

指定导出路径可以保留仓库自带的 Verilog-A 模块。重复运行同一条训练命令时，脚本会加载已完成阶段的权重。更换数据集、随机种子或训练配置时，请另选输出目录。九阶段训练、消融实验、共享网络、神经 ODE 和 GRU 的命令见[训练配置与参数表](docs/training.md)。

## 原始有限元数据上的评估结果

下表沿用原项目报告的结果。仅运行快速示例无法复现这些误差。

| 指标 | 参考数据 | 报告误差 |
| --- | --- | ---: |
| 器件电流 | 11 条留出波形 | 平均 0.70% |
| LIF 发放频率 | 9 组可比较频率的电路 | 平均绝对误差 0.25%，最大 0.42% |
| 复阻抗（0.1–200 MHz） | 全部 37 个工作点 | 平均 1.6% |
| 复阻抗（0.1–200 MHz） | 其中 5 个留出工作点 | 平均 1.9% |
| 器件直流电压 | 37 个工作点 | 最大绝对偏差 0.04 mV |

[误差计算代码](nbox/metrics.py)对每条波形的电流均方根误差按参考电流绝对值的峰值归一化。阻抗误差在各频点按参考阻抗幅值加 100 Ω 归一化，再沿频率维度取均方根。LIF 仿真清单共有 10 组，只有参考波形与模型波形都出现发放时才能比较频率。

## 代码索引

| 任务 | 源文件 |
| --- | --- |
| 查看电热耦合方程及神经网络 | [proposed.py](nbox/proposed.py)、[networks.py](nbox/networks.py) |
| 计算瞬态响应、直流工作点和阻抗 | [circuits.py](nbox/circuits.py)、[small_signal.py](nbox/small_signal.py) |
| 读取数据、训练和评估 | [data.py](nbox/data.py)、[training.py](nbox/training.py)、[evaluate.py](evaluate.py) |
| 查看对比模型 | [shared.py](nbox/shared.py)、[node.py](nbox/node.py)、[gru.py](nbox/gru.py) |
