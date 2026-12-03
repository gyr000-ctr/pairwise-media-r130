# effectstack2

## 题面（可直接粘贴）

效果栈（层叠消解 + 优先级 + 互斥组）。约束：必须用按优先级排序的栈维护效果，消解结果与逐效果递归应用一致（≤1e-9）；同优先级必须按加入序稳定（可测）；互斥组内高优先级必须压制低优先级且被压制者不得生效（可测）；移除效果后必须重算栈（与全量重建一致，≤1e-9）；10 万次操作不超过 500 ms；非法效果与非法互斥组可区分报错。 工作目录为仓库内的 effectstack2/。 验收：cd effectstack2 && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd effectstack2 && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
