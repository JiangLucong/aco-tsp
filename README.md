# aco-tsp

用 **Python** 实现的蚁群算法（Ant Colony Optimization, ACO）求解旅行商问题（TSP）。
实现了**多种 ACO 变体**，并通过 **2-opt 局部搜索**混合增强，在 `berlin52` 标准实例上达到**已知最优解 7542**。

---

## 实现内容

**ACO 核心**：TSPLIB 读取、距离/可见度矩阵、信息素初始化、状态转移规则
`p ∝ τ^α · η^β`、逐只蚂蚁构造路径、信息素蒸发与释放。

**多种信息素更新变体**（`aco_variant` 参数）：
- `basic` —— 基础蚁群系统（所有蚂蚁释放信息素）
- `global` / `local` —— 仅全局最优 / 仅迭代最优释放
- `global elitist` / `local elitist` —— 精英策略（最优解额外加权）
- `global mmas` / `local mmas` —— MAX–MIN 蚁群系统（信息素上下界截断）
- `global max-min elitist` / `local max-min elitist` —— 精英 + MMAS 组合

**2-opt 局部搜索**（`use_two_opt=True`）：对每只蚂蚁的路径做 2-opt 优化，是 ACO 的标准混合增强；它把解推到 `berlin52` 的已知最优。

---

## 结果（berlin52，seed=8）

| 变体 | 最优长度 | 与最优解差距 |
|---|---|---|
| basic | 7658 | +1.54% |
| global elitist | 7907 | +4.84% |
| local mmas | 7817 | +3.65% |
| **global elitist + 2-opt** | **7542** | **0.00%（最优）** |

> 纯 ACO 变体可稳定收敛到最优解附近（几个百分点以内）；加入 2-opt 后达到已知最优 **7542**。
> 距离按 TSPLIB EUC_2D 约定取整（`rounded=True`），与公布的最优值口径一致。

**收敛对比**（纯变体 vs 2-opt 混合）：

![convergence](docs/convergence.png)

**找到的最优路径**（长度 7542）：

![best tour](docs/best_tour.png)

---

## 仓库结构

```
aco-tsp/
├── aco_tsp.py        # ACO 核心 + 多种变体 + 2-opt + run_aco
├── compare.py        # 变体对比 + 2-opt 混合，生成 docs/ 图
├── berlin52.tsp      # TSPLIB 标准实例
├── requirements.txt
└── docs/             # 收敛对比图、最优路径图
```

## 运行

```bash
pip install -r requirements.txt

python compare.py    # 运行多种变体对比 + 2-opt 混合，生成 docs/ 下的图
python aco_tsp.py    # 单次运行（默认 global elitist + 2-opt，达到 7542）
```

---

## 说明

- 2-opt（`two_opt` / `use_two_opt`）为在原 ACO 基础上的**混合增强**。
- 距离默认使用实数欧氏距离；`rounded=True` 时采用 TSPLIB EUC_2D 整数距离，`berlin52` 的已知最优解为 **7542**。

以 [MIT 许可证](LICENSE) 发布。
