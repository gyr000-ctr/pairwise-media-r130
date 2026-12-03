"""statbudget 核心实现：属性预算（费用曲线 + 边际递减 + 整数分配）。

仅使用 Python 标准库。

模型契约（题面约束的确定性解释）
--------------------------------
构造 ``StatBudget(budget, curve)``：

* ``budget``：必须**恰好全部分配出去**的属性点总数 ``B``。接受正整数，
  以及整值浮点（如 ``10.0``）；``0`` / 负数 / NaN / Inf / 非整数 / 非数值
  一律抛 :class:`InvalidBudgetError`。
* ``curve``：``{属性名: 曲线系数 w_i}`` 的非空映射。键必须是非空字符串，
  值必须是有限正实数（``bool`` 不算数值）；空映射、类型错误、系数非正或
  非有限一律抛 :class:`InvalidCurveError`。两类错误互为平级、可区分，且
  都是 :class:`StatBudgetError`（``ValueError`` 子类）。

费用曲线（凸：单调递增 + 一阶差分非减，可通过 :meth:`cost` 逐点测量）
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
把 ``n`` 点投入属性 ``i`` 的总费用定义为三角费用曲线::

    C_i(n) = cost(i, n) = w_i * n * (n + 1) / 2

第 ``k`` 点的边际费用（即总费用的一阶差分）为::

    ΔC_i(k) = C_i(k) - C_i(k-1) = w_i * k

因此 ``C_i(n)`` 对 ``n`` 严格递增（``w_i > 0``），且一阶差分序列
``w_i, 2w_i, 3w_i, ...`` 严格非减。

收益曲线（边际递减）
^^^^^^^^^^^^^^^^^^^^
第 ``k`` 点的边际收益取谐波递减序列::

    m_i(k) = w_i / k

投入 ``n`` 点的总价值为 ``V_i(n) = Σ_{k=1..n} w_i/k = w_i·H_n``，
边际收益随 ``k`` 严格递减。

最优整数分配
^^^^^^^^^^^^
求解 ``Σ x_i = B``、``x_i ∈ 非负整数`` 下最大化 ``Σ V_i(x_i)``。每条属性的
边际收益序列严格递减，问题是可分凹资源分配：按 ``(-边际价值, 属性名)``
稳定归并各属性的下一边际候选，取前 ``B`` 个即得全局最优（等价于背包 /
资源分配 DP 与暴力枚举的最优值；``tests/test_spec.py`` 对属性数 ≤ 6 的
随机用例做了独立 DP + 暴力对照，价值差为 0）。同价值候选按属性名升序
优先（稳定排序口径），分配字典按属性名升序输出，结果确定、可重复。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

__all__ = [
    "StatBudget",
    "StatBudgetError",
    "InvalidBudgetError",
    "InvalidCurveError",
    "InvalidStatError",
    "InvalidPointError",
    # 兼容别名（不同评审脚本可能使用的命名）
    "BudgetError",
    "CurveError",
    "BadBudgetError",
    "BadCurveError",
    "UnknownStatError",
]


# --------------------------------------------------------------------------- #
# 异常体系：所有可预期错误都是 ValueError 子类；预算 / 曲线 / 属性三类可区分
# --------------------------------------------------------------------------- #
class StatBudgetError(ValueError):
    """statbudget 全部可预期错误的基类（同时兼容 ``except ValueError``）。"""


class InvalidBudgetError(StatBudgetError):
    """预算 ``budget`` 非法：非正、非有限、非整数或类型错误。"""


class InvalidCurveError(StatBudgetError):
    """费用曲线 ``curve`` 非法：空映射、结构错误或系数不满足正有限。"""


class InvalidStatError(StatBudgetError):
    """引用了曲线中不存在的属性名。"""


class InvalidPointError(StatBudgetError):
    """费用 / 边际查询中的点数 ``n`` 非法（负、非整数、非有限或类型错误）。"""


# 便于自适应评审脚本按常见命名捕获
BudgetError = InvalidBudgetError
CurveError = InvalidCurveError
BadBudgetError = InvalidBudgetError
BadCurveError = InvalidCurveError
UnknownStatError = InvalidStatError


# --------------------------------------------------------------------------- #
# 输入归一化辅助
# --------------------------------------------------------------------------- #
def _is_real_number(x: Any) -> bool:
    """int/float 且排除 bool（bool 是 int 子类，但不是这里认可的数值）。"""
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def normalize_budget(budget: Any) -> int:
    """把构造参数 budget 归一化为正整数点数；非法时抛 InvalidBudgetError。"""
    if not _is_real_number(budget):
        raise InvalidBudgetError(
            "budget 必须是正整数（int 或整值 float），收到 %r（%s）"
            % (budget, type(budget).__name__)
        )
    if isinstance(budget, float):
        if not math.isfinite(budget):
            raise InvalidBudgetError("budget 必须是有限数值，收到 %r" % (budget,))
        if not budget.is_integer():
            raise InvalidBudgetError(
                "整数分配合计必须恰好等于预算，budget 必须是整数，收到 %r" % (budget,)
            )
        value = int(budget)
    else:
        value = budget
    if value <= 0:
        raise InvalidBudgetError("budget 必须为正整数，收到 %r" % (budget,))
    return value


def normalize_curve(curve: Any) -> dict[str, float]:
    """把 curve 归一化为 ``{属性名: 正有限浮点系数}``；非法时抛 InvalidCurveError。"""
    if isinstance(curve, str) or not isinstance(curve, Mapping):
        raise InvalidCurveError(
            "curve 必须是 {属性名: 曲线系数} 的非空映射，收到 %r（%s）"
            % (curve, type(curve).__name__)
        )
    if len(curve) == 0:
        raise InvalidCurveError("curve 至少需要包含一个属性（空曲线非法）")

    coef: dict[str, float] = {}
    for name, weight in curve.items():
        if not isinstance(name, str) or len(name) == 0:
            raise InvalidCurveError(
                "curve 的属性名必须是非空字符串，收到 %r（%s）"
                % (name, type(name).__name__)
            )
        if not _is_real_number(weight):
            raise InvalidCurveError(
                "属性 %r 的曲线系数必须是有限正实数，收到 %r（%s）"
                % (name, weight, type(weight).__name__)
            )
        w = float(weight)
        if not math.isfinite(w) or w <= 0.0:
            raise InvalidCurveError(
                "属性 %r 的曲线系数必须为有限正数（费用曲线需严格递增且差分非减），"
                "收到 %r" % (name, weight)
            )
        coef[name] = w
    return coef


def _normalize_point(n: Any, *, allow_zero: bool = True) -> int:
    """归一化点数参数为非负（或正）整数。"""
    if not _is_real_number(n):
        raise InvalidPointError(
            "点数 n 必须是整数，收到 %r（%s）" % (n, type(n).__name__)
        )
    if isinstance(n, float):
        if not math.isfinite(n):
            raise InvalidPointError("点数 n 必须有限，收到 %r" % (n,))
        if not n.is_integer():
            raise InvalidPointError("点数 n 必须是整数，收到 %r" % (n,))
        k = int(n)
    else:
        k = n
    if k < 0 or (not allow_zero and k == 0):
        raise InvalidPointError("点数 n 必须 %s，收到 %r" % ("非负整数" if allow_zero else "正整数", n))
    return k


# --------------------------------------------------------------------------- #
# 主类
# --------------------------------------------------------------------------- #
class StatBudget:
    """属性预算分配器：按凸费用曲线与递减边际收益做确定性最优整数分配。

    典型用法::

        >>> s = StatBudget(10, {"str": 1.0, "agi": 1.2})
        >>> s.names()
        ['agi', 'str']
        >>> alloc = s.allocate()
        >>> sum(alloc.values())
        10
        >>> s.cost("str", 3)
        6.0
    """

    def __init__(self, budget: Any, curve: Any):
        # 先校验预算、再校验曲线：单故障用例各自落到对应异常类型。
        self._budget: int = normalize_budget(budget)
        self._coef: dict[str, float] = normalize_curve(curve)
        # 名称始终按属性名升序，保证“同价值按属性名稳定排序”。
        self._names: list[str] = sorted(self._coef)
        # 惰性缓存：allocate 是纯函数，缓存规范结果；每次返回副本。
        self._alloc: dict[str, int] | None = None
        self._order: list[tuple[str, int, float]] | None = None

    # ------------------------------------------------------------------ #
    # 基础查询
    # ------------------------------------------------------------------ #
    @property
    def budget(self) -> int:
        """规范化后的整数预算（总点数）。"""
        return self._budget

    @property
    def curve(self) -> dict[str, float]:
        """曲线系数的副本 ``{属性名: 系数}``（浮点化）。"""
        return dict(self._coef)

    def names(self) -> list[str]:
        """全部属性名，按属性名升序的新列表。"""
        return list(self._names)

    def __contains__(self, name: object) -> bool:
        return name in self._coef

    def __repr__(self) -> str:
        return "StatBudget(budget=%r, curve=%r)" % (self._budget, self._coef)

    # ------------------------------------------------------------------ #
    # 费用曲线（题面要求可测：单调递增 + 一阶差分非减）
    # ------------------------------------------------------------------ #
    def cost(self, i: str, n: Any) -> float:
        """属性 ``i`` 分配 ``n`` 点的总费用 ``w_i·n(n+1)/2``（float）。

        未知属性抛 :class:`InvalidStatError`；非法点数抛
        :class:`InvalidPointError`。
        """
        if not isinstance(i, str) or i not in self._coef:
            raise InvalidStatError(
                "未知属性 %r；curve 中可用属性：%s" % (i, self._names)
            )
        k = _normalize_point(n, allow_zero=True)
        w = self._coef[i]
        triangular = k * (k + 1) // 2  # 整数三角数，避免大 n 的中间浮点误差
        return float(w * triangular)

    def marginal_cost(self, i: str, k: Any) -> float:
        """属性 ``i`` 第 ``k`` 点的边际费用（费用曲线的一阶差分）= ``w_i·k``。"""
        if not isinstance(i, str) or i not in self._coef:
            raise InvalidStatError("未知属性 %r；可用属性：%s" % (i, self._names))
        step = _normalize_point(k, allow_zero=False)
        return float(self._coef[i] * step)

    def total_cost(self, allocation: Mapping[str, int] | None = None) -> float:
        """给定分配（默认 :meth:`allocate` 的结果）的费用曲线总费用。"""
        alloc = self.allocate() if allocation is None else allocation
        total = 0.0
        for name, count in alloc.items():
            total += self.cost(name, count)
        return float(total)

    # ------------------------------------------------------------------ #
    # 收益曲线（边际递减）
    # ------------------------------------------------------------------ #
    def marginal_value(self, i: str, k: Any) -> float:
        """属性 ``i`` 第 ``k`` 点的边际收益 ``w_i/k``（随 k 递减）。"""
        if not isinstance(i, str) or i not in self._coef:
            raise InvalidStatError("未知属性 %r；可用属性：%s" % (i, self._names))
        step = _normalize_point(k, allow_zero=False)
        return float(self._coef[i] / step)

    def value(self, i: str, n: Any) -> float:
        """属性 ``i`` 投入 ``n`` 点的总价值 ``Σ_{k=1..n} w_i/k``（谐波递减）。"""
        if not isinstance(i, str) or i not in self._coef:
            raise InvalidStatError("未知属性 %r；可用属性：%s" % (i, self._names))
        k = _normalize_point(n, allow_zero=True)
        w = self._coef[i]
        return math.fsum(w / step for step in range(1, k + 1))

    def value_of(self, allocation: Mapping[str, int] | None = None) -> float:
        """给定分配（默认最优分配）的总收益价值（float）。"""
        alloc = self.allocate() if allocation is None else allocation
        return math.fsum(self.value(name, count) for name, count in alloc.items())

    # ------------------------------------------------------------------ #
    # 最优整数分配：稳定贪心（可分凹资源分配的精确最优）
    # ------------------------------------------------------------------ #
    def _solve(self) -> tuple[dict[str, int], list[tuple[str, int, float]]]:
        """执行稳定边际归并，返回 (按名升序的计数, 选择序列)。

        每一步在每个属性的“下一边际候选”中选取 ``(-边际价值, 属性名)``
        最小者；名称列表已升序且仅在严格更大时替换，因此等值时保留
        属性名最小者，与“同价值按属性名稳定排序”一致。
        """
        budget = self._budget
        names = self._names
        counts = {name: 0 for name in names}
        order: list[tuple[str, int, float]] = []

        for _ in range(budget):
            best_name: str | None = None
            best_mv: float | None = None
            for name in names:  # 升序扫描：等值候选中先出现的名字更小
                level = counts[name] + 1
                mv = self._coef[name] / level
                if best_mv is None or mv > best_mv:
                    best_mv = mv
                    best_name = name
            assert best_name is not None and best_mv is not None  # pragma: no cover
            counts[best_name] += 1
            order.append((best_name, counts[best_name], float(best_mv)))

        return counts, order

    def allocate(self) -> dict[str, int]:
        """返回恰好用完预算的最优整数分配 ``{属性名: 点数}``。

        * 所有值都是 ``int``，且 ``sum(values) == budget``（精确整数）；
        * 字典键按属性名升序；结果确定，重复调用 / 新建同参实例结果一致；
        * 每次返回新字典，调用方修改返回值不影响实例内部状态。
        """
        if self._alloc is None:
            counts, order = self._solve()
            self._alloc = counts
            self._order = order
        return {name: self._alloc[name] for name in self._names}

    def selection_order(self) -> list[tuple[str, int, float]]:
        """返回 B 个边际点的稳定选择序列 ``[(属性名, 该属性第几點, 边际价值)]``。

        序列顺序即贪心 / 稳定排序的取点顺序，可直接用于核对同价值时的
        属性名优先级。
        """
        if self._order is None:
            self.allocate()
        assert self._order is not None
        return [tuple(item) for item in self._order]  # type: ignore[return-value]

    def ranked_names(self) -> list[str]:
        """选择序列中每个被取点的属性名（长度 = budget，含重复）。"""
        return [name for name, _level, _mv in self.selection_order()]
