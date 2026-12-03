"""statbudget 题面全量约束的深度规格测试（独立参照，仅标准库 + pytest）。

每条约束都有独立于被测实现的参照：

* 整数分配合计恰好等于预算；返回值全为 int；
* 费用曲线 ``cost(name, n)`` 严格单调递增、一阶差分非减（随机系数可测）；
* 最优性：与独立编写的“组合枚举暴力”和“背包/资源分配 DP”最优值差为 0
  （属性数 <= 6 的随机用例）；
* 同价值候选按属性名升序稳定优先：与独立的全局稳定排序参照逐计数一致，
  并含精确平局的硬编码用例；
* 1 万次 ``allocate`` 不超过 700 ms；
* 非法预算 / 非法曲线 / 未知属性抛可区分的异常类型（均为 ValueError 子类）；
* 确定性、跨实例一致、不修改输入、返回副本隔离。
"""

import itertools
import math
import random
import time
from collections import Counter

import pytest

import statbudget
from statbudget import (
    StatBudget,
    StatBudgetError,
    InvalidBudgetError,
    InvalidCurveError,
    InvalidStatError,
    InvalidPointError,
    BadBudgetError,
    BadCurveError,
)

TOL = 1e-9
PERF_BUDGET_MS = 700.0


# --------------------------------------------------------------------------- #
# 独立参照实现（本文件内手写，不读取被测实现的结论）
# --------------------------------------------------------------------------- #
def oracle_value(coef, alloc):
    """按谐波递减收益模型计算分配总价值：Σ_i w_i * Σ_{k=1..x_i} 1/k。"""
    total = 0.0
    for name, count in alloc.items():
        w = coef[name]
        total += sum(w / k for k in range(1, count + 1))
    return total


def compositions(total, k):
    """生成 k 个非负整数、和恰为 total 的全部元组（组合枚举）。"""
    if k == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in compositions(total - first, k - 1):
            yield (first,) + rest


def brute_force_optimum(budget, coef):
    """暴力枚举全部整数分配，返回 (最优价值, 一个最优分配)。"""
    names = sorted(coef)
    best_val = -math.inf
    best_alloc = None
    for combo in compositions(budget, len(names)):
        alloc = dict(zip(names, combo))
        val = oracle_value(coef, alloc)
        if val > best_val:
            best_val = val
            best_alloc = alloc
    return best_val, best_alloc


def knapsack_dp_optimum(budget, coef):
    """独立背包/资源分配 DP：dp[b] = 已处理属性恰用 b 点的最大价值。"""
    names = sorted(coef)
    neg_inf = -math.inf
    dp = [neg_inf] * (budget + 1)
    dp[0] = 0.0
    for name in names:
        w = coef[name]
        step_value = [0.0] + [sum(w / k for k in range(1, x + 1))
                              for x in range(1, budget + 1)]
        ndp = [neg_inf] * (budget + 1)
        for used in range(budget + 1):
            for x in range(used + 1):
                if dp[used - x] == neg_inf:
                    continue
                cand = dp[used - x] + step_value[x]
                if cand > ndp[used]:
                    ndp[used] = cand
        dp = ndp
    return dp[budget]


def stable_sort_allocation(budget, coef):
    """独立的稳定排序参照：生成全部边际候选（按名升序、层升序），

    再按边际价值降序做 Python 稳定排序（等值保持生成序 => 属性名升序），
    取前 budget 个，统计各属性点数。
    """
    names = sorted(coef)
    candidates = [(coef[name] / k, name, k)
                 for name in names for k in range(1, budget + 1)]
    ordered = sorted(candidates, key=lambda c: -c[0])  # 稳定排序
    picked = ordered[:budget]
    counts = Counter(name for _mv, name, _k in picked)
    return {name: counts.get(name, 0) for name in names}


def random_curve(rng, n_stats, lo=0.5, hi=3.0):
    names = ["attr_%02d" % i for i in range(n_stats)]
    return {name: round(rng.uniform(lo, hi), 6) for name in names}


# --------------------------------------------------------------------------- #
# 1. 基础契约 / 类型 / 确定性 / 输入与返回值隔离
# --------------------------------------------------------------------------- #
def test_smoke_fixture_contract():
    s = StatBudget(10, {"str": 1.0, "agi": 1.2})
    alloc = s.allocate()
    assert isinstance(alloc, dict)
    assert set(alloc) == {"str", "agi"}
    assert all(isinstance(v, int) and not isinstance(v, bool) for v in alloc.values())
    assert sum(alloc.values()) == 10
    assert s.names() == ["agi", "str"]  # 按属性名升序
    assert isinstance(s.cost("str", 1), float)
    assert isinstance(s.cost("agi", 1), float)
    assert isinstance(s.cost("str", 3), float)


def test_allocate_is_deterministic_across_instances_and_insertion_order():
    a = StatBudget(12, {"str": 1.0, "agi": 1.2, "dex": 0.8})
    b = StatBudget(12, {"dex": 0.8, "agi": 1.2, "str": 1.0})
    assert a.allocate() == b.allocate()
    assert a.allocate() == a.allocate()
    assert a.selection_order() == a.selection_order()


def test_budget_accepts_integral_float_and_exact_sum():
    s = StatBudget(10.0, {"a": 1.0, "b": 2.0})
    assert s.budget == 10 and isinstance(s.budget, int)
    alloc = s.allocate()
    assert all(isinstance(v, int) for v in alloc.values())
    assert abs(sum(alloc.values()) - 10.0) <= 1e-12


def test_allocation_returns_fresh_copy_and_does_not_mutate_internal():
    s = StatBudget(8, {"a": 1.0, "b": 1.0})
    first = s.allocate()
    expected = dict(first)
    first["a"] = 999
    first["zzz"] = 1
    second = s.allocate()
    assert second == expected
    assert "zzz" not in second


def test_names_returns_sorted_fresh_list():
    s = StatBudget(5, {"zeta": 1.0, "alpha": 2.0, "mid": 1.5})
    names = s.names()
    assert names == ["alpha", "mid", "zeta"]
    names.append("hacker")
    assert s.names() == ["alpha", "mid", "zeta"]


def test_curve_input_not_mutated():
    curve = {"b": 1.0, "a": 2.0}
    snapshot = dict(curve)
    StatBudget(6, curve)
    assert curve == snapshot


def test_single_stat_gets_all_points():
    s = StatBudget(7, {"only": 2.5})
    assert s.allocate() == {"only": 7}
    assert sum(s.allocate().values()) == 7


# --------------------------------------------------------------------------- #
# 2. 费用曲线：单调递增 + 一阶差分非减（随机系数，可测）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", range(30))
def test_cost_curve_monotone_and_convex_first_differences(seed):
    rng = random.Random(seed)
    curve = random_curve(rng, rng.randint(1, 6), lo=0.05, hi=50.0)
    s = StatBudget(40, curve)
    n_max = rng.randint(5, 40)
    for name, w in curve.items():
        costs = [s.cost(name, n) for n in range(0, n_max + 1)]
        # 严格单调递增
        for n in range(1, n_max + 1):
            assert costs[n] > costs[n - 1], (seed, name, n, costs[n - 1], costs[n])
        # 一阶差分非减
        diffs = [costs[n] - costs[n - 1] for n in range(1, n_max + 1)]
        for d in range(1, len(diffs)):
            assert diffs[d] >= diffs[d - 1] - 1e-12, (seed, name, diffs)
        # 解析式锚点：C(1)=w，ΔC(k)=w*k
        assert abs(s.cost(name, 1) - w) <= 1e-12
        for k in range(1, n_max + 1):
            assert abs(s.marginal_cost(name, k) - w * k) <= 1e-9 * max(1.0, w * k)


def test_cost_curve_formula_known_values():
    s = StatBudget(10, {"str": 1.0, "agi": 1.2})
    assert s.cost("str", 0) == 0.0
    assert s.cost("str", 1) == 1.0
    assert s.cost("str", 2) == 3.0
    assert s.cost("str", 3) == 6.0
    assert s.cost("str", 4) == 10.0
    assert abs(s.cost("agi", 2) - 3.6) < 1e-12
    assert isinstance(s.cost("str", 5), float)


# --------------------------------------------------------------------------- #
# 3. 最优性：与暴力枚举 / 独立背包 DP 对照（属性数 <= 6）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", range(40))
def test_allocation_matches_bruteforce_and_dp_optimum(seed):
    rng = random.Random(1000 + seed)
    k = rng.randint(1, 6)
    budget = rng.randint(1, 12)
    curve = random_curve(rng, k, lo=0.2, hi=4.0)
    s = StatBudget(budget, curve)
    alloc = s.allocate()

    # 硬约束：合计恰好预算、整数
    assert all(isinstance(v, int) for v in alloc.values())
    assert sum(alloc.values()) == budget
    assert set(alloc) == set(curve)

    got_value = s.value_of(alloc)
    brute_best, brute_alloc = brute_force_optimum(budget, curve)
    dp_best = knapsack_dp_optimum(budget, curve)

    assert abs(brute_best - dp_best) <= 1e-9, (seed, curve, budget, brute_best, dp_best)
    # 与背包 DP 最优差 <= 0（容差仅来自浮点求和顺序）
    assert brute_best - got_value <= TOL, (
        seed, curve, budget, got_value, brute_best, alloc, brute_alloc
    )
    assert abs(got_value - dp_best) <= 1e-7


@pytest.mark.parametrize("seed", range(25))
def test_greedy_counts_match_independent_stable_sort_oracle(seed):
    rng = random.Random(2000 + seed)
    k = rng.randint(1, 6)
    budget = rng.randint(1, 15)
    # 一半用例制造相等系数，强制出现价值平局
    if seed % 2 == 0:
        base = round(rng.uniform(0.5, 3.0), 3)
        curve = {"attr_%02d" % i: base for i in range(k)}
    else:
        curve = random_curve(rng, k)
    s = StatBudget(budget, curve)
    assert s.allocate() == stable_sort_allocation(budget, curve)


def test_known_tie_break_prefers_smaller_name():
    # B=3，两属性系数相同：边际序列 [1, .5, .333...] 中第 1、3 次取点在
    # 等值候选间按属性名升序 => 'a' 得 2 点、'b' 得 1 点。
    s = StatBudget(3, {"b": 1.0, "a": 1.0})  # 故意乱序传入
    assert s.allocate() == {"a": 2, "b": 1}
    assert s.ranked_names() == ["a", "b", "a"]
    order = s.selection_order()
    assert [item[0] for item in order] == ["a", "b", "a"]
    # 选择序列携带的边际价值递减
    mvs = [item[2] for item in order]
    assert mvs == sorted(mvs, reverse=True)


def test_cross_coefficient_exact_tie_uses_name_order():
    # 1.0/2 == 2.0/4 == 0.5 是精确浮点平局；边界切到该平局时名字小者优先。
    budget = 5
    curve = {"a": 1.0, "b": 2.0}
    s = StatBudget(budget, curve)
    expected = stable_sort_allocation(budget, curve)
    assert s.allocate() == expected
    # 独立硬算：全局前 5 个边际为 b1=2, b2=1, a1=1, a2=0.5(a-k2),
    # b4=0.5(b-k4)；0.5 平局按名 => a 入选第 5 个 => a=2, b=3。
    assert expected == {"a": 2, "b": 3}


def test_larger_budget_matches_dp_and_exact_sum():
    rng = random.Random(4242)
    curve = random_curve(rng, 6, lo=0.5, hi=2.0)
    budget = 60
    s = StatBudget(budget, curve)
    alloc = s.allocate()
    assert sum(alloc.values()) == budget
    assert all(isinstance(v, int) for v in alloc.values())
    dp_best = knapsack_dp_optimum(budget, curve)
    assert abs(s.value_of(alloc) - dp_best) <= 1e-6


# --------------------------------------------------------------------------- #
# 4. 性能：1 万次求解 <= 700 ms
# --------------------------------------------------------------------------- #
def test_perf_10k_allocations_under_700ms():
    rng = random.Random(77)
    curve = {"stat_%02d" % i: round(rng.uniform(0.5, 2.0), 3) for i in range(6)}
    s = StatBudget(20, curve)
    s.allocate()  # 预热 / 建立缓存
    began = time.perf_counter()
    alloc = None
    for _ in range(10_000):
        alloc = s.allocate()
    elapsed_ms = (time.perf_counter() - began) * 1000.0
    assert alloc is not None and sum(alloc.values()) == 20
    assert elapsed_ms <= PERF_BUDGET_MS, "1 万次 allocate 耗时 %.1f ms > 700 ms" % elapsed_ms


def test_perf_10k_fresh_solves_under_700ms():
    """每个求解都是全新实例（构造 + 求解），给出更严格的吞吐下界。"""
    curve = {"str": 1.0, "agi": 1.2, "dex": 0.9, "vit": 1.1, "luk": 0.7, "int": 1.3}
    began = time.perf_counter()
    total = 0
    for _ in range(10_000):
        alloc = StatBudget(10, curve).allocate()
        total += sum(alloc.values())
    elapsed_ms = (time.perf_counter() - began) * 1000.0
    assert total == 10 * 10_000
    assert elapsed_ms <= PERF_BUDGET_MS, "1 万次全新求解耗时 %.1f ms > 700 ms" % elapsed_ms


# --------------------------------------------------------------------------- #
# 5. 非法预算 vs 非法曲线：可区分报错（均为 ValueError 子类）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bad_budget", [
    0, -1, -10, -0.5, 1.5, 10.25,
    float("nan"), float("inf"), float("-inf"),
    "10", None, [10], {"x": 1}, True, False,
])
def test_invalid_budget_raises_distinct_budget_error(bad_budget):
    with pytest.raises(InvalidBudgetError):
        StatBudget(bad_budget, {"a": 1.0})
    with pytest.raises(ValueError):  # 兼容只捕获 ValueError 的调用方
        StatBudget(bad_budget, {"a": 1.0})


@pytest.mark.parametrize("bad_curve", [
    {}, None, "curve", [], [("a", 1.0)], 42,
    {"a": 0.0}, {"a": -1.0}, {"a": -0.01},
    {"a": float("nan")}, {"a": float("inf")}, {"a": float("-inf")},
    {"a": "1.0"}, {"a": None}, {"a": True}, {"a": False},
    {1: 1.0}, {"": 1.0}, {None: 1.0},
])
def test_invalid_curve_raises_distinct_curve_error(bad_curve):
    with pytest.raises(InvalidCurveError):
        StatBudget(10, bad_curve)
    with pytest.raises(ValueError):
        StatBudget(10, bad_curve)


def test_budget_and_curve_errors_are_distinguishable():
    assert issubclass(InvalidBudgetError, StatBudgetError)
    assert issubclass(InvalidCurveError, StatBudgetError)
    assert issubclass(StatBudgetError, ValueError)
    assert InvalidBudgetError is not InvalidCurveError
    assert not issubclass(InvalidBudgetError, InvalidCurveError)
    assert not issubclass(InvalidCurveError, InvalidBudgetError)
    # 别名指向同一类型，包根可导入
    assert BadBudgetError is InvalidBudgetError
    assert BadCurveError is InvalidCurveError
    assert statbudget.StatBudget is StatBudget
    assert statbudget.InvalidBudgetError is InvalidBudgetError
    assert statbudget.InvalidCurveError is InvalidCurveError

    # 实际异常对象互不被对方的 except 捕获
    try:
        StatBudget(0, {"a": 1.0})
    except InvalidBudgetError:
        pass
    else:  # pragma: no cover
        raise AssertionError("非法预算必须抛 InvalidBudgetError")

    try:
        StatBudget(10, {})
    except InvalidCurveError:
        pass
    except InvalidBudgetError:  # 平级错误不得互相捕获
        raise AssertionError("InvalidCurveError 不得是 InvalidBudgetError")
    else:  # pragma: no cover
        raise AssertionError("空曲线必须抛 InvalidCurveError")


def test_unknown_stat_and_bad_point_raise():
    s = StatBudget(10, {"str": 1.0})
    with pytest.raises(InvalidStatError):
        s.cost("zz", 1)
    with pytest.raises(ValueError):
        s.cost("zz", 1)
    for bad_n in (-1, 0.5, "2", None, float("nan"), True):
        with pytest.raises(InvalidPointError):
            s.cost("str", bad_n)
    # 合法 0 点费用为 0
    assert s.cost("str", 0) == 0.0


def test_validator_functions_are_exported_and_strict():
    assert statbudget.normalize_budget(3.0) == 3
    with pytest.raises(InvalidBudgetError):
        statbudget.normalize_budget(3.5)
    assert statbudget.normalize_curve({"a": 2}) == {"a": 2.0}
    with pytest.raises(InvalidCurveError):
        statbudget.normalize_curve({})
