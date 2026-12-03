# statbudget

## 题面（可直接粘贴）

属性预算（费用曲线 + 边际递减 + 整数分配）。约束：必须按费用曲线分配属性点并在预算内做最优分配，属性数 ≤6 时与背包 DP 最优差 ≤0；费用曲线必须单调递增且一阶差分非减（可测）；整数分配合计必须恰好等于预算（≤1e-12）；同价值必须按属性名稳定排序；1 万次求解不超过 700 ms；非法预算与非法曲线可区分报错。 工作目录为仓库内的 statbudget/。 验收：cd statbudget && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd statbudget && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
