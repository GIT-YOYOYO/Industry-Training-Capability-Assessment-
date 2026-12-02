# 职业技术培训能力不达标风险筛选

在学员参加培训**之前**，用 5 个维度的基线测评（x1–x5）预测其培训后是否“能力不达标”，
用于名额有限的强化辅导班筛选。项目的重点不是模型分数，而是：口径清楚、可复现、可解释、有质量门。

## 关键结论

- 入选模型：**逻辑回归**（验证集 PR-AUC 0.681）；测试集 PR-AUC **0.733**，自助 95% CI **[0.711, 0.757]**。
- 名额制（取风险最高 10%）：召回 **30.4%**、精确率 **84.3%**（随机抓 10% 只能召回约 10%，提升约 3 倍）。
- 复杂模型没有赢：LightGBM 与逻辑回归持平略低，说明信号近似线性；主要价值在可解释与可部署。

## 数据

- 文件：`data/raw/kaggledata225.xlsx`（原始数据不进 Git，见 `.gitignore`）。
- sha256：`ce96c556f88daea9d3157b89eadfee44996adc712a55f527e98e4747e02e4129`。
- 规模：32,165 行 × 15 列；剔除 y 侧缺失 10 行后 32,155 行，160 个培训中心。
- 来源：课程提供的 `kaggledata225.xlsx`。若从别处获取，请先核对 sha256。

## 环境与复现

需要 Python 3.13 与 [uv](https://docs.astral.sh/uv/)。

```bash
uv sync                                       # 按 uv.lock 锁定安装依赖
# 把 kaggledata225.xlsx 放到 data/raw/
uv run vtrain prepare                         # 清洗 -> 分组切分 -> 标签 -> manifest
uv run vtrain train                           # 训练/评估 -> reports/ 与 models/champion
uv run vtrain predict --input samples.csv     # 推理：预测 + 决策 + 解释
uv run python scripts/ci.py                   # 质量门：ruff + format + mypy + import-linter + pytest(覆盖率>=85%)
```

预期输出：

- `vtrain train` 末尾打印 `champion=logreg gate_passed=True`。
- `scripts/ci.py` 末尾打印 `[ALL GREEN] 质量门通过`，覆盖率 >= 85%。
- `reports/evaluation.md` 与 `reports/evaluation.json` 由代码生成，重跑内容一致（测试集按固定种子）。

`data/processed/` 下的 `train/val/test.parquet` 与 `manifest.json` 由 `prepare` 生成；
`reports/` 与 `models/champion/` 由 `train` 生成。

## 目录结构

```
.
├── pyproject.toml  uv.lock  .python-version
├── README.md  AGENTS.md
├── configs/
│   ├── base.yaml            全部口径数字（切分、种子、阈值、超参、门槛）
│   └── features.yaml        特征清单：x1-x5 入模，其余列禁用并写理由
├── src/vtrain/
│   ├── config.py            严格加载配置 + 指纹
│   ├── data/                契约、加载、清洗/切分/标签/manifest
│   ├── features/            特征选择器（训练/推理共用）
│   ├── models/              注册表 + 两个基线 + 逻辑回归 + LightGBM + 训练编排
│   ├── evaluation/          指标、决策规则、深入评估、报告
│   ├── explain/             线性 SHAP / TreeSHAP 可加性解释
│   ├── bundle/              模型包读写与核对
│   ├── tracking/            追踪协议 + JSONL/内存后端
│   ├── predict.py           推理函数
│   └── cli.py               prepare / train / predict / explain
├── .importlinter            分层契约：config 为叶子，低层不依赖 models/predict/cli
├── tests/{unit,acceptance,e2e,architecture}/
├── scripts/ci.py            一条命令的质量门（5 道）
├── docs/{design.md,adr/,specs/,ai-log.md,self-assessment.md}
├── reports/                 评估报告（代码生成）
├── data/  models/  runs/    不进 Git
└── samples.csv              推理示例输入
```

## 设计要点（详见 `docs/design.md`）

- **四口径**：样本、标签、时点与切分、决策，全部写死并可核对。
- **二分类**：`low_ability = 1 iff 培训后综合能力 y <= 训练集 25% 分位`；主指标 PR-AUC。
- **分组切分**：按培训中心 `schoolid` 分组，中心互不相交（ICC≈0.8，随机切分会泄漏）。
- **特征**：只用 x1–x5；禁用 `x`（x1–x5 的确定性线性组合，冗余）、`y1–y5`/`y`（目标泄漏）、
  标识符、`schooltype`（公平性）。
- **解释**：基准值 + 全部贡献 = 模型原始输出（对数几率），有测试守着。
- **质量门**：5 道（ruff / format / mypy / import-linter / pytest），覆盖率门槛只写在 `pyproject.toml`；
  训练门禁：主指标须超基线、切片差距须在容差内、解释须可加回，任一不过即报错。
- **分层契约**：`.importlinter` 强制 config 为叶子、低层不依赖 models/predict/cli。
- **规则本身有测试守着**：质量门命令与顺序、目录布局、`py.typed`、无占位、门槛不被放宽，
  都在 `tests/architecture/` 与 `tests/acceptance/`；`spec-guard-* → step-guard-*` 是先红后绿的证据。

## 个人分工

本项目由两名同学合作完成，按工作包划分，工作量各约 50%。

### 分工表

| 工作包 | 具体工作 | 负责人 |
|---|---|---|
| ① 口径与设计（5） | 场景、四口径、主指标与基线、不做什么、ADR | 胡浩然 |
| ② 数据准备（7） | 读表/契约、sha256、清洗、分组切分、标签阈值、manifest、特征契约+防泄漏 | 胡浩然 |
| ③ 建模（6） | 注册表、两基线、逻辑回归、LightGBM、训练编排、决策规则 | 胡浩然 |
| ④ 评估（6） | 指标、自助 CI、切片（改 ROC-AUC）、校准、错误分析、报告+门禁 | 李玺凯 |
| ⑤ 解释（4） | 线性 SHAP、TreeSHAP、加和测试、全局/单条解释 | 李玺凯 |
| ⑥ 交付与推理（5） | 模型包、加载核对、CLI、输入校验、读入格式 | 胡浩然 |
| ⑦ 工程与质量（8） | 配置、单元/验收/端到端测试、架构守门、5 道门、分层契约、追踪 | 李玺凯 |
| ⑧ 文档与发布（5） | design/specs、AGENTS+ai-log、self-assessment、Git 提交与 tag | 李玺凯 |

### 工作量核对

| 人 | 工作包 | 项数 | 占比 |
|---|---|---|---|
| 胡浩然 | ①+②+③+⑥ = 5+7+6+5 | 23 | 50% |
| 李玺凯 | ④+⑤+⑦+⑧ = 6+4+8+5 | 23 | 50% |

### 各自定位

- **胡浩然**：把问题口径定死，把数据变成“能用的模型包和推理入口”（数据 → 模型 → 交付）。
- **李玺凯**：让结果“可信、可解释、可复现、可检查”（评估 → 解释 → 工程质量 → 发布）。

## 复用声明

本仓库为独立编写，未复制课程标准仓库或网上项目的代码。方法（分组切分、质量门、模型包核对、
可加性解释、规格卡驱动的开发顺序）参考课程讲义与任务书；实现、契约、门槛与领域代码均为本项目原创。