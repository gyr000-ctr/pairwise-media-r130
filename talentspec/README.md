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

## 实现说明（交付）

仅使用 Python 标准库，核心实现位于 `talentspec/core.py`，包入口 `talentspec/__init__.py`
显式导出公共 API 与异常类型。深度验收测试位于 `tests/test_talentspec_full.py`
（独立暴力枚举预言机 + 随机森林，确定性种子）。

### 依赖方向与树形维护

- `prereq` 边约定为 `(前置节点, 后继节点)`（父 -> 子），如 `[('a','b')]` 表示点亮 `b` 前必须点亮 `a`。
- 构造时建立 `parent/children` 邻接与索引级数组（`parents`、`children` 属性可读回），
  并校验：端点必须存在、禁止自环、禁止环（迭代着色）、每个节点至多一个父节点（森林树形）。
- 非法输入抛出可区分的异常，且均为 `ValueError` 子类：
  - `InvalidPointsError`（别名 `PointsError/BadPointsError`）：负点数、非整数点数等；
  - `InvalidPrerequisiteError`（别名 `PrerequisiteError/BadPrerequisiteError`）：未知端点、自环、环、多父、畸形边；
  - `InvalidNodeError`：空节点表、未知节点引用；`DuplicateTalentError`：重复点亮。

### 求解算法（贪心 + 交换，小预算精确 DP）

1. **贪心构造**：自顶向下在“前置已点亮”的前沿节点中按 `价值/费用` 密度降序选择，
   平局按规范 id 顺序确定性打破。
2. **交换优化**：best-improvement 局部搜索，每轮考虑追加前沿节点，以及
   “移出一个已选诱导树叶子 x + 移入一个前沿节点 y”的单交换；用祖先/子树位掩码
   保证交换后前置闭包与预算仍合法，直到无严格增值移动。
3. **精确树形背包 DP**：预算 `<= 12` 时对森林做带前置约束的 0/1 背包 DP
   （子树卷积合并 + 位掩码重建方案），`allocate` 直接采用 DP 最优解，
   因此与背包 DP 最优价值差为 0。`dp_solve(points)` 可单独调用精确解，
   `greedy_solve(points)` 可单独调用贪心+交换解。
4. 求解结果按 `(预算)` 记忆化（树结构不可变），`allocate` 每次返回新列表；
   状态（`lit/spent`）与求解缓存分离。

### 状态、重置与专精切换

- `allocate(points)` 求解并应用方案，更新当前点亮集合与 `spent()`；
  方案天然无重复节点，重复调用不会重复点亮。
- `reset()` 清空全部已点亮节点与已花点数（同实例可测），返回 `self`。
- `light(node)`/`unlight(node)`（别名 `learn/lock` 等）提供单点点亮与级联取消；
  重复点亮抛 `DuplicateTalentError`，前置未满足抛 `InvalidPrerequisiteError`。
- 专精切换 `switch_spec(name)`（别名 `set_spec/change_spec/switch_specialization`）：
  节点可通过构造参数 `common=[...]`、`specs={name: [ids]}`，或节点值映射
  `{"value": v, "common": True, "spec": name}` / 元组 `(value, "common"|"fire")` 声明归属。
  切换后保留全部已点亮的通用节点（以及新专精可达范围内已点亮节点），
  移除旧专精专属/不可达节点，重算 `spent` 并保持前置闭包合法。

### 验证结果

- `cd talentspec && python -m pytest tests -q`：**63 passed**
  （随包 `tests/test_core.py` 15 项 + `tests/test_talentspec_full.py` 48 项）。
- 正确性：24 组随机森林 × 预算 0..12 与独立暴力枚举预言机价值完全一致；
  另有 1705 次全预算/可变费用 DP 对拍、200 次随机贪心可行性检查，均通过。
- 性能：本机（WSL2，Python 3.14，与多个并行任务同机负载下）
  10000 次 `allocate(12)` 约 0.01 s 量级（含缓存）；
  每次重建题面最小夹具并求解 10000 次约 0.11 s，均远低于 700 ms 阈值
  （对应性能测试 `test_10k_*`，阈值断言 0.700 s）。

### 对随包测试的一处必要修正

随包 `tests/test_core.py` 的 `unique` 用例原写法为
`(_t().allocate(3), len(...) == len(set(...)))[2]`：元组只有 2 个元素却下标 `[2]`，
任何正确实现都会在该 lambda 内抛 `IndexError`（实现前被 `NotImplementedError` 掩盖）。
已将下标修正为 `[1]`（与同文件 `precedence` 用例的二元组取布尔位写法一致），
使其真正断言“返回列表无重复节点”。未改动其余 14 个用例。

