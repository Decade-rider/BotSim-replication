# BotSim 计算复现

本项目用 Python、Mesa 和 NetworkX 重建 BotSim，研究社交网络中三类机器人如何改变人类智能体转入坏状态的时间。原模型由 Lynnette Hui Xian Ng 和 Kathleen M. Carley 用 NetLogo 实现，发表于 *Journal of Artificial Societies and Social Simulation* 29(1), 4 (2026)。[原论文](https://www.jasss.org/29/1/4.html)

当前结果覆盖实验 1–3 的两种节点放置方式。只有坏机器人时，两种放置下的全部运行都达到全员转坏。加入纠错机器人后，集中放置仅有 3/225 次在 100 tick 内全员转坏，随机放置为 0/225。原论文报告纠错机器人延缓了全员转坏，并在实验 2 达到了这一终点。**复现与原文的差异同时体现在终点发生率和发生时间上。**

[ODD 模型描述](#odd-模型描述) · [仓库目录](#仓库目录) · [实验结果](#实验结果) · [运行示例](#从一次模拟开始)

## ODD 模型描述

以下按 ODD 协议概述当前模型的七个要素。完整说明列出了各角色的行为规则、原论文与复现的差异，以及对应的代码位置。[完整 ODD 文档](docs/ODD.md) · [Grimm 等（2020）](https://www.jasss.org/23/2/7.html)

### 概述（Overview）

**1. 目的与待检验模式。** 纠正已有的坏信息和主动发布好信息，分别能否推迟或阻止坏状态人类过半、全员转坏？实验 1 观察只有坏机器人时的传播过程，实验 2、3 分别加入纠错机器人和好机器人。每项实验都比较集中放置与随机放置。

**2. 实体、状态变量与尺度。** 静态网络的每个节点容纳一个智能体。1,000 名人类各自记录好、坏两类信息的累计消费量，状态可双向翻转。三类机器人的状态固定。每条消息由原创者、生成步和批内序号共同标识。一次完整更新为 1 tick，主实验最多运行 100 tick。

**3. 过程与调度。** 每步依次进行信息生成、消费与转换、传播、状态更新。所有智能体完成同一阶段后再进入下一阶段。当步投递的消息留到下一步处理，因此第 1 步发出的消息最早在第 2 步末改变接收者的状态。

### 设计概念（Design concepts）

**4. 个体行为与群体结果。** 人类的当前状态决定其传播范围。好状态人类可以转发两类信息，坏状态人类只转发坏信息。邻居收到的消息又会影响其后续状态。群体何时过半、是否全员转坏，由这些局部互动共同决定。

### 细节（Details）

**5. 初始化。** 人类初始均为好状态。坏机器人数按人类数的 α₁ 倍计算，纠错机器人和好机器人数分别按坏机器人数的 α₂ 和 α₃ 倍计算。复现采用 Watts–Strogatz 小世界网络，每个节点初始连接四个近邻，重连概率为 0.05。同一组参数和种子下，两种放置共用一张图，只改变角色在节点上的分布。

**6. 输入数据。** 主实验从 TOML 文件读取参数，每个组合使用 15 个种子（1001、2001、…、15001）。运行中的消息由智能体生成。原论文的表格和图中读数用于比较模拟结果。[实验配置](configs/)

**7. 子模型。** 人类、坏机器人和好机器人每步各以 0.4 的概率原创。触发时，人类生成一条与自身状态一致的消息，坏机器人生成两条坏信息，好机器人生成两条好信息。坏机器人还会把收到的好信息改为坏信息。当前版本的纠错机器人把坏信息改为好信息，只转发好信息。历史版本还允许它原创。[纠错规则对照](outputs/runs/20261208_ic_correction/实验2对照.md)

人类以 0.8 的概率逐条消费来信。每条符合转发条件的消息以 0.8 的概率分别投递给各邻居。同一步内，接收者对同一消息只保留最先收到的副本。人类累计消费 72 条与当前状态相反的信息后翻转，两类计数同时清零。

## 仓库目录

| 目录或文件 | 用途 |
|---|---|
| [botsim/](botsim/) | 模型实现。读 [model.py](botsim/model.py) 可了解人类和机器人如何生成、消费、传播信息及更新状态。[network.py](botsim/network.py) 构建网络，[params.py](botsim/params.py) 定义默认参数并读取实验配置。 |
| [configs/](configs/) | 实验 1–5 各有一份 TOML 文件，列出固定参数、机器人比例的变化范围和每组重复次数。例如，[实验 2 配置](configs/exp2_vary_ic_bots.toml) 给出纠错机器人的比例范围。 |
| [scripts/](scripts/) | 运行与分析入口。[run_single.py](scripts/run_single.py) 运行一次模拟，[run_experiments.py](scripts/run_experiments.py) 按配置批量运行，[paper_figures.py](scripts/paper_figures.py) 从逐次结果绘图。 |
| [outputs/](outputs/) | 已完成实验的逐次 CSV、统计汇总和图表。各批次的用途见下表。 |
| [docs/](docs/) | [ODD 模型描述](docs/ODD.md) 说明个体行为、调度顺序和重建假设。[复现实验说明](docs/replication.md) 列出实验参数、完成状态和重跑命令。[historical-ic.patch](docs/historical-ic.patch) 用于复核早期纠错机器人的原创规则。 |
| [native/](native/) | Windows 批量仿真使用的 C++ 加速内核、构建脚本及[编译说明](native/README.md)。 |
| [tests/](tests/) | [模型测试](tests/test_model.py) 检查智能体行为与状态更新，[实验测试](tests/test_experiments.py) 检查参数组合、种子和结果输出。 |
| [pyproject.toml](pyproject.toml)、[uv.lock](uv.lock) | 前者声明 Python 版本和依赖，后者固定复现环境中的依赖版本。 |
| [CITATION.cff](CITATION.cff)、[LICENSE](LICENSE) | 软件引用信息和复现代码的 MIT 许可证。 |

### 在哪里找实验数据

| `outputs/` 下的位置 | 内容 |
|---|---|
| [runs/20261208_ic_correction/](outputs/runs/20261208_ic_correction/) | **下文结果表和图 3 的数据来源。** [clustered/](outputs/runs/20261208_ic_correction/clustered/) 和 [random/](outputs/runs/20261208_ic_correction/random/) 分别保存集中放置和随机放置的实验 1–3。每个目录的 `exp*.csv` 每行对应一次运行，`summary.csv` 按实验汇总，`paper_figures/` 保存图 3 和各比例的均值。 |
| [runs/20261206_formal/](outputs/runs/20261206_formal/) | 集中放置的历史正式批次，覆盖实验 1–4。实验 2、4 采用修正前的纠错规则。[批次总结](outputs/runs/20261206_formal/实验1至4总结.md) 列出各实验达到终点的次数和均值。 |
| [runs/20261207_random_exp1_3/](outputs/runs/20261207_random_exp1_3/) | 随机放置的历史批次，保存实验 1–3 的逐次记录。[diagnostics/](outputs/runs/20261207_random_exp1_3/diagnostics/) 包含消息传播路径和网络结构对照。 |
| [exp1_placement/](outputs/exp1_placement/) | 实验 1 的放置方式对照。[comparison.csv](outputs/exp1_placement/comparison.csv) 按坏机器人比例列出两种放置的结果，以及与论文图 3 读图值的差异。 |
| [threshold_scan/](outputs/threshold_scan/) | 论文图 5 的阈值敏感性实验，每行记录一个阈值和种子对应的首次过半结果。 |

实验 5 已配置，完整正式批次尚待运行。核对实验 2 的版本差异可读[纠错规则修正前后对照](outputs/runs/20261208_ic_correction/实验2对照.md)。比较 0.05 分别用作重连概率和独立节点对连边概率时的结果，可读[网络对照](outputs/runs/20261207_random_exp1_3/diagnostics/network_p/网络对照.md)。

## 实验结果

每次运行含 1,000 名人类，观察至全员转坏或第 100 个 tick。下表按实验汇总全部比例，每档比例使用 15 个种子。“首次过半”指处于坏状态的人类首次超过 500 人，“全员转坏”指同一步末 1,000 人全部处于坏状态。时间均值只计入观察到该终点的运行。

| 实验 | 节点放置 | 运行数 | 首次过半次数 | 过半均值（tick） | 全员转坏次数 | 全坏均值（tick） |
|---|---|---:|---:|---:|---:|---:|
| 1 · 改变坏机器人比例 | 集中 | 150 | 150 | 10.85 | 150 | 20.83 |
| | 随机 | 150 | 150 | 7.87 | 150 | 12.00 |
| 2 · 改变纠错机器人比例 | 集中 | 225 | 225 | 13.82 | 3 | 23.67 |
| | 随机 | 225 | 225 | 9.84 | 0 | — |
| 3 · 改变好机器人比例 | 集中 | 300 | 300 | 14.12 | 27 | 37.59 |
| | 随机 | 300 | 300 | 9.71 | 97 | 23.52 |

论文表 3 中，实验 1 首次过半和全员转坏分别为 13.51、22.82 tick。集中放置的两个均值均更接近论文。实验 3 中，原文报告好机器人与坏机器人的比例达到 1.6 后，坏状态人类未过半。本次复现中，两种放置各有 75 次运行落在该区间，全部达到过半。[论文表 3](https://www.jasss.org/29/1/4.html) · [集中放置逐次数据](outputs/runs/20261208_ic_correction/clustered/) · [随机放置逐次数据](outputs/runs/20261208_ic_correction/random/)

![集中放置下，三类机器人各比例对应的过半与全员转坏时间](outputs/runs/20261208_ic_correction/clustered/paper_figures/figure3.png)

图中点为达到终点的运行均值，曲线描述点的变化趋势。三个横坐标分别为坏机器人/人类、纠错机器人/坏机器人、好机器人/坏机器人。图 3 展示各自比例在 0–1 的部分，上表则覆盖完整实验范围。[随机放置图 3](outputs/runs/20261208_ic_correction/random/paper_figures/figure3.png) · [各比例有效运行数](outputs/runs/20261208_ic_correction/clustered/paper_figures/figure3_means.csv)

## 从一次模拟开始

在仓库根目录执行下列命令。复现实验使用 Python 3.13.6，依赖版本由 `uv.lock` 固定。[uv 安装指南](https://docs.astral.sh/uv/getting-started/installation/)

```shell
uv sync --locked --python 3.13
uv run python -m scripts.run_single --alpha1 0.2 --seed 42
uv run pytest
```

单次运行输出两个终点及结束时的好、坏状态人数，加上 `--verbose` 可查看逐 tick 人数。以下命令直接从随仓发布的逐次 CSV 重绘图 3，输出 PNG、PDF 和条件均值表。将 `clustered` 改为 `random` 即可重绘随机放置结果。

```shell
uv run python -m scripts.paper_figures --figure3-only --run-dir outputs/runs/20261208_ic_correction/clustered --output-dir outputs/local/clustered
```

## 引用与许可

引用原模型时使用 Ng 与 Carley 的论文。引用本仓库的重建代码或模拟数据时，请注明复现作者 `Decade-rider` 及所用提交。GitHub 的 “Cite this repository” 可读取[软件引用信息](CITATION.cff)。

本项目的复现代码及配套软件文档采用 MIT 许可证。分发代码或其实质性部分时，请保留版权声明与许可文本。[LICENSE](LICENSE)
