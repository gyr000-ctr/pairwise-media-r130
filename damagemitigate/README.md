# damagemitigate

## 题面（可直接粘贴）

减伤链（分通道规则 + 真实伤害穿透 + 来源互斥）。约束：必须按伤害通道（物理/元素/真实）各自维护减伤规则，真实伤害必须穿透全部减伤（可测）；同一来源的多条减伤必须按互斥组只取最强一条（可测）；加法与乘法混合后结果必须与顺序无关（≤1e-9）；总减伤必须钳制到上限且不得达到 100%（可测）；空集合返回全额伤害（≤1e-12）；10 万次计算不超过 300 ms；非法通道与非法上限可区分报错。 工作目录为仓库内的 damagemitigate/。 验收：cd damagemitigate && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd damagemitigate && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
