# Project 2：基于 Matplotlib 的鸢尾花分类器可视化

本项目复现并扩展课程 Project 2 的全部任务：在统一的 Iris 数据与模型训练流程上，使用 Matplotlib 绘制二维决策区域、分类别概率图、三维决策平面、三维概率场，并实现保存参数状态的学习过程回放。实验报告位于 `report/`，全部结果可由一条命令重新生成。

**GitHub 仓库：** https://github.com/mw7662772-boop/python-project2

## 1. 项目功能

- **Task 1：分类器比较**
  - 在相同的花瓣长度 `x3`、花瓣宽度 `x4` 坐标和 105/45 分层训练—验证划分下，比较逻辑回归与随机森林。
  - 绘制离散预测区域与 150 朵观测花，以及 setosa、versicolor、virginica 三类独立概率面板。
  - 所有概率颜色条固定为 0–1，并按 `model.classes_` 对应概率列与类别。
- **Task 2：三维决策边界**
  - 使用全部 100 朵非 setosa 花，在原始厘米单位下拟合二分类逻辑回归。
  - 以萼片宽度 `x2`、花瓣长度 `x3`、花瓣宽度 `x4` 为坐标，求解并绘制 `P(virginica)=0.5` 的线性决策平面。
- **Task 3：三维概率场**
  - 在 `11 × 15 × 11 = 1815` 个三维探针位置计算并绘制 `q=P(virginica)`。
  - 探针颜色使用统一 0–1 色阶，观测样本以描边点叠加。
- **Task 4：学习过程回放（扩展）**
  - 直接读取 `learning_states.npz` 中 301 组 `(W,b)`，不重新训练保存状态模型。
  - 使用与 Task 1 相同的训练集标准化器和探针网格，生成 epoch 0、15、100、300 的决策区域快照、完整准确率曲线及 31 帧 GIF。
  - 回答“参数更新如何移动决策边界、训练与验证准确率如何变化”这一问题。

## 2. 代码结构

```text
project2/
├─ main.py                     # 数据划分、模型训练、指标记录与全部输出调度
├─ tasks.py                    # Task 1–4 绘图函数；与模型训练分离
├─ requirements.txt            # Python 依赖清单
├─ data/
│  ├─ learning_states.npz      # 301 个状态的权重与偏置
│  └─ learning_history.csv     # epoch、训练准确率、验证准确率
├─ task-sources/               # 题目提供的 Task 1–4 原始说明
├─ tests/
│  └─ test_tasks.py            # 坐标、概率、平面公式与回放终态测试
├─ outputs/                    # 程序生成的 PNG、GIF 与 metrics.json
└─ report/
   ├─ main.tex                       # 深圳大学模板实验报告
   ├─ 2025681083林若翀project2-最终版.pdf   # 按学号姓名命名的最终提交版
   └─ Experiment_Report.pdf          # 同内容的编译报告备份
```

核心函数：

| 函数 | 功能 |
| --- | --- |
| `plot_regions` | 填充二维预测类别区域并叠加观测点 |
| `plot_probabilities` | 绘制三类概率面板和统一色阶颜色条 |
| `plot_boundary_3d` | 根据 `w2*x2+w3*x3+w4*x4+b=0` 绘制三维平面 |
| `plot_probability_3d` | 绘制三维探针及其 virginica 概率 |
| `draw_frame` | 回放给定 `(W,b)` 状态对应的二维预测区域 |

## 3. 环境与运行

建议 Python 3.10 或更高版本。在项目根目录执行：

```bash
python -m pip install -r requirements.txt
python main.py --completed
```

`--completed` 会在任何必需绘图函数仍抛出 `NotImplementedError` 时返回非零退出码。正常运行结束应显示：

```text
Unfinished plotting calls: 0
```

如只需静态图、希望跳过 GIF 生成：

```bash
python main.py --completed --skip-animation
```

可通过 `--out` 指定其他输出目录，例如 `python main.py --completed --out outputs-new`。

## 4. 数据与评价设置

- Iris 数据由 `sklearn.datasets.load_iris()` 自动提供，无需额外下载。
- 二维模型仅使用 `X[:,2:4]`，即花瓣长度与宽度；`train_test_split` 使用 `random_state=42`、`test_size=0.3`、`stratify=y`，得到 105 条训练样本和 45 条验证样本。
- `StandardScaler` 只在二维训练集上拟合，并复用于验证数据、探针和学习状态回放。
- 随机森林固定 `n_estimators=100`、`random_state=42`；逻辑回归最大迭代次数分别为 500（三分类）和 1000（二分类）。
- 三维二分类模型使用全部 100 朵 versicolor/virginica 花，其图用于解释拟合模型的几何结构，不与二维模型的 45 条留出集准确率混用。
- Task 4 的 `.npz` 与 `.csv` 为题目随附数据，已保存在 `data/`，程序直接读取。

## 5. 输出与结果

| 文件 | 内容 |
| --- | --- |
| `outputs/logistic_regions.png` | 逻辑回归二维决策区域 |
| `outputs/logistic_probabilities.png` | 逻辑回归三类概率图 |
| `outputs/forest_regions.png` | 随机森林二维决策区域 |
| `outputs/forest_probabilities.png` | 随机森林三类概率图 |
| `outputs/boundary_3d.png` | 三维 0.5 概率决策平面 |
| `outputs/probability_3d.png` | 三维概率探针场 |
| `outputs/learning_replay.png` | Task 4 四个关键状态快照 |
| `outputs/learning_accuracy.png` | Task 4 训练/验证准确率曲线 |
| `outputs/learning_replay.gif` | Task 4 的 31 帧学习回放 |
| `outputs/metrics.json` | 准确率、误分类样本、三维模型系数与回放指标 |

在当前固定设置下，逻辑回归验证准确率为 **41/45 = 91.1%**，随机森林为 **43/45 = 95.6%**。Task 4 初始训练/验证准确率均为 26.7%，第 300 epoch 分别为 97.1% 和 91.1%；保存历史中的最佳验证准确率为 95.6%，首次出现在第 125 epoch。精确数值以重新运行后生成的 `metrics.json` 为准。

## 6. 测试与复现检查

```bash
python -m unittest discover -s tests -v
```

测试覆盖：

1. 二维坐标范围、概率列形状与概率归一性；
2. 三维平面上点的线性得分为 0、virginica 概率为 0.5；
3. 保存状态第 300 epoch 的训练/验证准确率与 CSV 历史一致。

## 7. 实验报告

报告使用题目提供的深圳大学 LaTeX 模板，正文不超过 8 页，包含 Task 1–4 图、方法、本人贡献、结果证据、分析反思及 GitHub 地址。安装 Tectonic 后可从项目根目录编译：

```bash
tectonic -X compile report/main.tex
```

报告封面已填写姓名林若翀、学号 2025681083、专业 25人工智能IEEE01，实验时间与提交时间均为 2026 年 12 月 10 日。GitHub 仓库当前为公开仓库，教师和助教可直接读取。

## 8. 本人实现说明

本人完成四个必需绘图函数、统一视觉编码、Task 4 学习回放扩展、指标记录、自动化测试及实验报告。模型训练与固定数据划分沿用题目给定流程；扩展部分的快照选择、准确率联动展示和 GIF 输出为本项目新增内容。
