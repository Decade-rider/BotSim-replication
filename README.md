# BotSim 计算复现

本项目用 Python、Mesa 和 NetworkX 重建 BotSim，研究社交网络中三类机器人如何改变人类智能体转入坏状态的时间。原模型由 Lynnette Hui Xian Ng 和 Kathleen M. Carley 用 NetLogo 实现，发表于 *Journal of Artificial Societies and Social Simulation* 29(1), 4 (2026)。[原论文](https://www.jasss.org/29/1/4.html)

当前结果覆盖实验 1–3 的两种节点放置方式。只有坏机器人时，两种放置下的全部运行都达到全员转坏。加入纠错机器人后，集中放置仅有 3/225 次在 100 tick 内全员转坏，随机放置为 0/225。原论文报告纠错机器人延缓了全员转坏，并在实验 2 达到了这一终点。**复现与原文的差异同时体现在终点发生率和发生时间上。**

[ODD 模型描述](#odd-模型描述) · [仓库目录](#仓库目录) · [实验结果](#实验结果) · [运行示例](#从一次模拟开始)

## ODD 模型描述

以下按 ODD 协议概述当前模型的七个要素。完整说明列出了各角色的行为规则、原论文与复现的差异，以及对应的代码位置。[完整 ODD 文档](docs/ODD.md) · [Grimm 等（2020）](https://www.jasss.org/23/2/7.html)

### 概述（Overview）

**1. 目的与待检验模式。** 纠正已有的坏信息和主动发布好信息，分别能否推迟或阻止坏状态人类过半、全员转坏？原论文实验 1 观察只有坏机器人时的传播过程，实验 2、3 分别加入纠错机器人和好机器人。本仓库为这三项实验增加了集中放置与随机放置的配对比较。

**2. 实体、状态变量与尺度。** 原模型在静态双向网络中传播同一议题的好、坏两类信息。人类状态可双向翻转，三类机器人的状态固定。人类数在论文表 1 中为 100，复现采用实验正文和表 3 的 1,000。一次完整更新为 1 tick，主实验最多运行 100 tick。[角色定义](https://www.jasss.org/29/1/4.html#types-of-agents-and-information) · [表 3](https://www.jasss.org/29/1/4.html#tab:virtual_experiments)

**3. 过程与调度。** 原文图 2 依次列出信息生成、消费、传播和状态更新。Mesa 按创建顺序分阶段处理所有智能体，当步原创可当步发送，收到的消息在下一步才有机会计入消费量。固定执行顺序和队列处理是复现设定。[原文图 2](https://www.jasss.org/29/1/4.html#fig2)

### 设计概念（Design concepts）

**4. 个体行为与群体结果。** 人类的当前状态决定其传播范围。好状态人类可以转发两类信息，坏状态人类只转发坏信息。邻居收到的消息又会影响其后续状态。群体何时过半、是否全员转坏，由这些局部互动共同决定。

### 细节（Details）

**5. 初始化。** 本仓库将图 1 示例中的全好初态用于所有实验。坏机器人数按人类数的 α₁ 倍计算。α₂、α₃ 的分母在表 3 标签中为人类数，复现按角色定义取坏机器人数。论文指定静态小世界网络，表 1 把 0.05 称为初始连边概率。本仓库选用 Watts–Strogatz 网络，初始近邻数为 4，将 0.05 解释为重连概率。两种放置在相同参数和种子下共用一张图。[原文表 1](https://www.jasss.org/29/1/4.html#tab:key_parameters)

**6. 输入数据。** 主实验按论文每组重复 15 次。复现从 TOML 文件读取参数，固定使用种子 1001、2001、…、15001。运行中的消息由智能体生成。原论文的表格和图中读数用于比较模拟结果。[实验配置](configs/)

**7. 子模型。** 人类、坏机器人和好机器人每步各以 0.4 的概率原创。触发时，人类生成一条与自身状态一致的消息，坏机器人生成两条坏信息，好机器人生成两条好信息。坏机器人还会把收到的好信息改为坏信息。论文图 2 和讨论部分明确指出纠错机器人不原创，收到坏信息后将其改为好信息，只传播好信息。当前实验 2 遵循这一规则，历史实验 4 仍包含纠错机器人原创。[原文讨论](https://www.jasss.org/29/1/4.html#discussion) · [纠错规则对照](outputs/runs/20261208_ic_correction/实验2对照.md)

原文给出消费和传播概率各为 0.8。复现对全部来信逐条抽样，对每条可转发消息按邻居分别抽样，同一步内对同一接收者保留最先收到的副本。图 2 明确以累计消费的 72 条相反类型信息触发双向翻转。**翻转后同时清零两类计数**是复现补充的规则。[原文图 2](https://www.jasss.org/29/1/4.html#fig2) · [完整规则与实现依据](docs/ODD.md)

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

论文表 3 中，实验 1 首次过半和全员转坏分别为 13.51、22.82 tick。集中放置的两个均值均更接近论文。实验 3 中，表 3 和单因素结果报告 α₃ ≥ 1.6 时坏状态人类未过半。验证章节的表 7 则概括为有无有益机器人都会过半。按表 3 的比例条件核对，本次复现中两种放置各有 75 次运行落在该区间，全部达到过半。[论文表 3](https://www.jasss.org/29/1/4.html#tab:virtual_experiments) · [论文表 7](https://www.jasss.org/29/1/4.html#validation) · [集中放置逐次数据](outputs/runs/20261208_ic_correction/clustered/) · [随机放置逐次数据](outputs/runs/20261208_ic_correction/random/)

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
