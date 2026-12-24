# 基于 ReChorus 的 FHCL 推荐算法复现

本项目根据论文 *Fourier Kolmogorov-Arnold Network and Hypergraph Enhanced Contrastive Learning for Recommendation*，在 ReChorus 框架中实现 FHCL，并与框架中的 LightGCN、BPRMF 进行对比。使用的数据集为 Grocery_and_Gourmet_Food 和 MovieLens-1M，三个模型共享数据划分、训练负采样接口、验证选模规则和评测候选集。

## 1. 项目结构

```text
FHCL-ReChorus/
├── README.md
├── requirements.txt
├── run_experiments.py                # 按顺序执行实验
├── configs/experiment.json           # 模型、数据集与训练配置
├── ReChorus/
│   ├── src/models/general/FHCL.py    # FHCL 主模型
│   └── data/
│       ├── Grocery_and_Gourmet_Food/
│       └── MovieLens_1M/
├── scripts/                         # 数据处理、环境检查、测速与结果汇总
├── tests/                           # 模型与运行记录检查
├── provenance/                      # 数据来源与历史记录
├── figures/                         # 六张实验结果与训练诊断图片
└── results/
    ├── fhcl_v2/
    │   ├── standard/seed_2026/full/ # 当前版本六组正式实验结果
    │   └── short_validation/        # 两轮短验证过程记录
    ├── standard/seed_2026/full/     # 修复前结果，用于前后对比
    ├── cpu_check/seed_2026/full/    # 早期两轮流程检查记录
    └── performance/                # 早期短时测速与耗时估算
```

## 2. 环境与数据准备

本次运行环境：Windows、Python 3.10.11、PyTorch 2.14.1 CPU、NumPy 2.2.6、pandas 2.3.3、SciPy 1.15.3。完整版本记录见结果目录中的 `environment.json`。`requirements.txt` 使用依赖版本下限。

在 PowerShell 中进入项目并安装依赖：

```powershell
Set-Location 'D:\机器学习实验\理论大作业\FHCL-ReChorus'
python -m pip install -r requirements.txt
```

运行前需保留以下数据：

- `ReChorus/data/Grocery_and_Gourmet_Food/` 下的 `train.csv`、`dev.csv`、`test.csv`，直接来自提供的原框架。
- `ReChorus/data/MovieLens_1M/ml-1m.zip`，或已经解压的 `ml-1m/ratings.dat` 与 `ml-1m/movies.dat`。

MovieLens 原始压缩包来源为 [GroupLens 官方下载](https://files.grouplens.org/datasets/movielens/ml-1m.zip)，下载哈希记录见 [provenance/movielens_download.json](provenance/movielens_download.json)。数据准备脚本不会自动联网下载；文件缺失时，需先从官方下载并放入上述位置。`.gitignore` 排除了 MovieLens 原始数据、生成的交互 CSV、模型和实验结果，因此只克隆源码仓库并不足以获得这些文件。公开分发数据前请按 MovieLens 数据许可处理。

## 3. 查看结果与运行顺序

### 3.1 查看已经完成的实验

本次结果目录：

```text
results/fhcl_v2/standard/seed_2026/full/
```

可直接打开其中的 `metrics.csv` 查看成绩，无需再次运行训练入口。PowerShell 查看命令：

```powershell
Import-Csv 'results/fhcl_v2/standard/seed_2026/full/metrics.csv' | Format-Table
```

### 3.2 正式运行入口

```powershell
python -B run_experiments.py --profile standard --run-tag fhcl_v2_main --resume
```

入口依次执行以下步骤，任何一步失败都会停止，并记录已完成步骤的退出码：

1. 记录 Python、依赖包和 CPU/CUDA 环境。
2. 执行模型与运行记录检查，目前共 12 项测试。
3. 准备 MovieLens-1M 的 Top-K 数据，并使该数据集的 Reader 缓存失效。
4. Grocery：FHCL。
5. Grocery：LightGCN。
6. Grocery：BPRMF。
7. MovieLens-1M：FHCL。
8. MovieLens-1M：LightGCN。
9. MovieLens-1M：BPRMF。
10. 汇总指标，从推荐 CSV 重新计算指标，核对结果文件行数及指标一致性。

入口会执行环境记录、数据预处理和结果汇总，即使模型已完成并被跳过，也会重新执行这些辅助步骤。只想查看已有结果时直接读取文件。

### 3.3 重新训练与完成记录

`--resume` 表示跳过已经完整完成且身份匹配的模型/数据集组合。核对内容包括训练代码、数据、配置、命令，以及模型和日志哈希。不支持从中断批次或某一轮无缝续训；保存的检查点仅含模型权重，没有完整的优化器、随机状态和当前训练进度。

已有未完成或不匹配的输出会触发保护，不能自动覆盖。重新训练时使用新的目录名，例如：

```powershell
# 重新训练全部六组，保留现有正式结果。
python -B run_experiments.py --profile standard --run-tag fhcl_v2_repeat --resume

# 只重新训练 MovieLens 上的 FHCL。
python -B run_experiments.py --profile standard --dataset MovieLens_1M --model FHCL --run-tag fhcl_v2_ml_repeat --resume

# 流程检查配置：32 维、2 轮、批大小 8192。
python -B run_experiments.py --profile cpu_check --run-tag fhcl_v2_cpu_check --resume
```

每个 `--run-tag` 是一个目录名；若该名字已有冲突输出，需换一个未使用的名字。默认输出位置为 `results/<run-tag>/<profile>/seed_<seed>/full/`，默认 `run-tag` 为 `fhcl_v2`。

本次使用 CPU。CUDA 运行需配备受支持的显卡与对应 PyTorch，并使用新的结果目录；本项目尚未验证 CUDA 环境中的完整实验：

```powershell
python -B run_experiments.py --profile standard --device cuda --run-tag fhcl_v2_cuda --resume
```

## 4. 本次正式配置

配置来源为 [configs/experiment.json](configs/experiment.json)，实际快照保存在结果目录的 `configuration.json`。

| 配置项 | 本次设置 |
| --- | --- |
| 实现版本、配置档 | `fhcl_v2`、`standard` |
| 训练随机种子 | 2026 |
| 嵌入维度 | 64 |
| 最大训练轮数、早停耐心值 | 30、8 |
| 主验证指标 | NDCG@10 |
| 训练批大小、评测批大小 | 4096、1024 |
| 优化器、学习率 | Adam、0.001 |
| CPU 计算线程、DataLoader 工作进程 | 2、0 |
| 每条训练交互负样本数 | 1 |
| FHCL、LightGCN 图层数 | 2 |
| FHCL 超边数、Fourier grid | 128、1 |
| FHCL 对比系数、对比温度 | 0.05、0.7 |
| FHCL 每次用户/物品对比锚节点上限 | 各 256 |
| FHCL 重建权重、归一化 KL 权重 | 0.01、0.01 |
| FHCL 期望 L0 权重 | 0.001 |
| FHCL 正则 | 显式 `2 × 1e-5 × Σ‖参数‖²`，优化器 weight_decay 为 0 |
| 基线正则 | 优化器 weight_decay 为 1e-5 |
| FHCL 推理门控 | `continuous`，Hard-Concrete 的零噪声确定性代理 |

配置中有阈值 0.7，但只用于可选的 `--denoise_eval_mode hard` 诊断模式，默认连续门控不会按该阈值二值化。

## 5. 数据与评价协议

| 数据集 | 训练交互数 | 验证交互数 | 测试交互数 |
| --- | ---: | ---: | ---: |
| Grocery_and_Gourmet_Food | 121892 | 14681 | 14681 |
| MovieLens-1M | 568731 | 2589 | 2877 |

Grocery 中部分候选列表含重复负物品，验证和测试还分别有 54、170 条目标物品未出现在训练目录中。因此这里的“99 个负样本”指 99 个候选位置，不代表 Grocery 的每行都有 99 个互不重复且训练中出现过的负物品。

MovieLens 由 [scripts/prepare_movielens.py](scripts/prepare_movielens.py) 从官方原始评分生成：评分至少 4 作为正反馈，执行正向交互迭代 5-core，按数据覆盖天数的 80%/90% 阈值划分训练/验证/测试，再剔除验证/测试中的冷用户和冷物品；ID 从 1 开始。每条验证/测试正反馈采样 99 个互不重复的负物品，并排除该用户在三个划分中的正反馈。预处理统计见 [provenance/movielens_split.json](provenance/movielens_split.json)。

该脚本参考框架 MovieLens notebook 的 Top-K 处理思路，但不是原 notebook 的逐行执行副本。负采样使用 `default_rng(2026)`，与 notebook 验证/测试分别采用种子 1、2 的实现不同。当前入口的 `--seed` 控制模型训练种子，不会改变数据准备脚本中固定的负采样种子 2026。

评价采用单正例加 99 个负样本位置的 sampled ranking，报告 HR、NDCG @10/20/50。正例名次按 `候选分数 >= 正例分数` 的数量计算，保留框架对并列分数的处理方式；同一数据集的三个模型使用相同的评测候选列表。所有图边及图重建候选只由训练交互确定，不把验证/测试交互边加入图；模型选择与早停使用验证 NDCG@10，不依据测试成绩选模。

该评价协议与论文原始数据集、全目录多正例评价不同，数值不能直接比较；单正例时与 HR 等价的 Recall 不再作为独立指标重复报告。

## 6. 正式结果

以下为测试集结果，来自 [metrics.csv](results/fhcl_v2/standard/seed_2026/full/metrics.csv)，全部指标取值在 0 到 1 之间。

| 数据集 | 模型 | HR@10 | NDCG@10 | HR@20 | NDCG@20 | HR@50 | NDCG@50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grocery | FHCL v2 | 0.3746 | 0.2066 | 0.4973 | 0.2375 | 0.7119 | 0.2797 |
| Grocery | LightGCN | 0.4517 | 0.2606 | 0.5792 | 0.2927 | 0.7955 | 0.3354 |
| Grocery | BPRMF | 0.4304 | 0.2498 | 0.5493 | 0.2798 | 0.7495 | 0.3193 |
| MovieLens-1M | FHCL v2 | 0.5228 | 0.2891 | 0.7202 | 0.3387 | 0.9433 | 0.3835 |
| MovieLens-1M | LightGCN | 0.5089 | 0.2878 | 0.6973 | 0.3355 | 0.9256 | 0.3812 |
| MovieLens-1M | BPRMF | 0.5645 | 0.3191 | 0.7449 | 0.3646 | 0.9552 | 0.4070 |

各组实际训练轮数与验证选出的检查点如下：

| 数据集 | 模型 | 已训练轮数 | 最佳验证轮数 |
| --- | --- | ---: | ---: |
| Grocery | FHCL v2 | 19，触发早停 | 12 |
| Grocery | LightGCN | 30 | 30 |
| Grocery | BPRMF | 30 | 30 |
| MovieLens-1M | FHCL v2 | 30 | 29 |
| MovieLens-1M | LightGCN | 30 | 26 |
| MovieLens-1M | BPRMF | 30 | 29 |

FHCL v2 在 Grocery 上低于两个基线；在 MovieLens 上略高于 LightGCN，低于 BPRMF。与原先版本相比，FHCL 的测试 NDCG@10 从 Grocery 的 0.1914 提高到 0.2066、MovieLens 的 0.2468 提高到 0.2891；但 Grocery HR@50 从 0.7233 降至 0.7119，不是所有指标都提高。

## 7. 实现约定与已知局限

主模型文件为 [ReChorus/src/models/general/FHCL.py](ReChorus/src/models/general/FHCL.py)，继承 `GeneralModel`，使用框架的 `BaseReader`、`BaseRunner`。

| 模块 | 当前实现 |
| --- | --- |
| Fourier KAN | 学习输入坐标的正弦、余弦基函数；在每条训练边的用户/物品表示乘积上变换，再双向归一化聚合，叠加残差与 LeakyReLU，对层表示求和。边分块只控制临时内存。 |
| VGAE | 图编码器生成均值和 log-standard-deviation，训练使用高斯重参数化，以同一潜变量解码连接概率；图重建负对数似然与 KL 分别加权。 |
| 生成图 | 使用训练边和约为训练边数 10% 的随机非边候选，过滤已存在的训练边后构造稀疏软权重图；评测图候选使用固定随机种子。 |
| 超图 | 两种视图的用户、物品分别学习依赖矩阵，采用 `H @ (H.T @ E)` 传播并加入非线性与残差，避免显式构造节点平方大小矩阵。 |
| 去噪 | 训练使用随机 Hard-Concrete 门控及期望 L0 惩罚；推理采用相同温度、拉伸和截断的零噪声确定性代理，保持边双向对称。|
| 对比学习 | 同一用户或物品跨视图作为正对；每次抽取有限锚节点，与另一视图全部非填充同类节点执行双向 InfoNCE。 |
| 联合目标 | 融合表示与两个视图各自的 BPR，加上重建、KL、L0、对比项和显式 L2；两个视图的最终推荐表示取均值。 |

相较早期实现，v2 使用稳定的 `softplus(negative-positive)` 计算单负样本 BPR；KL 按真实节点和嵌入坐标取均值；关闭 FHCL 优化器额外的 weight_decay，保留显式正则；训练日志记录各项加权损失与门控边保留率。

对比系数 0.05、重建/KL 权重各 0.01、L0 权重 0.001 是诊断后选择的训练起始值，不是作者给定的参数。对比系数从 0.7 调整，是因为首批次检查显示原系数下对比梯度明显大于推荐梯度。

完整训练仍发现了门控退化。MovieLens 最佳 FHCL 检查点（第 29 轮）推理时，去噪分支第 1 层非零门控边比例为 100%，第 2 层为 0%。第 2 层图传播失效，但由于保留初始/前层表示及另一视图，整个模型仍能输出有限预测。Grocery 最佳检查点两层非零门控比例均为 100%，仅凭非零比例也不能证明去噪模块有效。

模型测试和两个数据集各 8 次更新的短验证通过，这只验证当时的数值和流程，不能排除完整训练后出现退化，不能声称 v2 已解决所有去噪问题或所有模型已充分收敛。

## 8. 绘图与检查工具

独立绘图脚本 [scripts/plot_results.py](scripts/plot_results.py) 读取已完成实验的日志、`metrics.csv`、配置和运行历史。在项目根目录执行：

```powershell
python -B scripts/plot_results.py
```

默认读取 `results/fhcl_v2/standard/seed_2026/full/`，图片保存到项目根目录的 `figures/`：

| 文件名前缀 | 内容 |
| --- | --- |
| `metrics_comparison` | 两个数据集上三个模型的测试 HR、NDCG @10/20/50 |
| `validation_curves` | 各模型逐轮验证 NDCG@10，标出验证选出的最佳轮次 |
| `training_losses` | 各模型的训练损失变化；不同模型损失定义不同，不能直接比较数值优劣 |
| `runtime_comparison` | 各组训练和最终评测的实际耗时，采用对数刻度 |
| `fhcl_loss_components` | FHCL 每轮日志中已加权的各项损失分量 |
| `fhcl_gate_retention` | FHCL 每层非零门控边比例，区分训练最后一批和逐轮验证 |

已有图像默认不会覆盖；重新生成时可换输出目录，或使用 `--overwrite` 只覆盖脚本约定的输出文件：

```powershell
# 重新生成默认图像。
python -B scripts/plot_results.py --overwrite

# 自定义输入、输出位置和清晰度。
python -B scripts/plot_results.py --input results/fhcl_v2/standard/seed_2026/full --output figures/main_results --dpi 300
```

`--phase dev` 可将指标对比图切换为验证集，曲线始终使用验证指标。

```powershell
# 完整真实图上的短验证，每个数据集 8 次更新。
python -B scripts/validate_repair.py --steps 8
```

短验证会在 `results/fhcl_v2/short_validation/` 新建诊断 JSON，不能当作收敛模型成绩。 `scripts/benchmark_runtime.py` 用于估算批次耗时。

## 9. 结果文件与核验范围

结果目录下包含：

| 文件或目录 | 内容 |
| --- | --- |
| `metrics.csv` | 六组模型/数据集的验证与测试 HR、NDCG |
| `log/<dataset>/<model>.txt` | 配置、逐轮损失、验证指标、最佳轮数、最终测试指标与结束标记 |
| `log/<dataset>/<model>/rec-*.csv` | 按分数排序的验证/测试候选物品与分数；每行保留 100 个候选位置 |
| `checkpoints/<dataset>/<model>.pt` | 按验证 NDCG@10 选出的最佳模型权重 |
| `configuration.json`、`environment.json` | 实际训练配置与依赖环境 |
| `run_history.json` | 各步骤命令、工作目录、起止时间与退出码 |
| `<dataset>__<model>.json` | 完成记录、实验身份及模型/日志哈希 |
| `source_sha256.json` | 汇总结束时的源码及文档哈希快照，这是当时汇总时的历史记录，源码或文档后续变化不会自动更新它 |
| `verification.json` | 完成组合数、推荐文件行数及指标重算核对 |

 `results/standard/` 是调整前实现，作为报告中修复前后对比的补充依据保留。

以下四个目录为实验实施过程的补充材料：

| 目录 | 过程记录与用途 |
| --- | --- |
| `results/cpu_check/` | 保存早期实现下，两个数据集、三个模型各运行 2 轮的流程检查结果，嵌入为 32 维。 |
| `results/performance/` | 保存 64 维、批大小 4096 下六组模型/数据集的短时测速及耗时估算。 |
| `results/fhcl_v2/short_validation/` | 保存两轮 v2 短验证，每轮在两个数据集各更新 8 次，记录损失、梯度、验证指标和门控；两轮对比系数分别为 0.7、0.05。 |

## 10. 框架改动范围

本项目新增 FHCL，并对 LightGCN 的设备处理、邻接矩阵 buffer、评测 `no_grad`、UTF-8 日志和推荐 CSV 标量序列化作兼容调整；`BaseRunner` 增加了 FHCL 训练诊断日志。