# talentspec

## 题面（可直接粘贴）

天赋专精（树形依赖 + 点数预算 + 重置）。约束：必须用树形依赖维护前置并在点数预算内做贪心+交换优化，在点数 ≤12 时与背包 DP 最优价值差 ≤0；重置必须回滚全部已花点数与前置状态（可测）；同一节点不可重复点亮（可测）；专精切换必须保留通用节点（可测）；1 万次求解不超过 700 ms；非法点数与非法前置可区分报错。 工作目录为仓库内的 talentspec/。 验收：cd talentspec && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd talentspec && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
