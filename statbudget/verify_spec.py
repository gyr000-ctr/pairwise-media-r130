#!/usr/bin/env python3
"""statbudget 题面约束的独立自检脚本（仅 Python 标准库）。

用法：``cd statbudget && python3 verify_spec.py``

本脚本不依赖 pytest，也不读取被测实现的内部结论；所有期望值都在本文件内
独立手写（组合枚举暴力 + 背包/资源分配 DP + 全局稳定排序参照），逐项核对
题面的可测约束：

  1. 整数分配合计恰好等于预算（<=1e-12），返回值均为 int；
  2. 费用曲线单调递增、一阶差分非减（随机系数逐点测量）；
  3. 属性数 <= 6 时分配价值与背包 DP / 暴力最优差为 0；
  4. 同价值按属性名稳定排序（含精确平局用例与独立稳定排序参照）；
  5. 1 万次求解 <= 700 ms；
  6. 非法预算与非法曲线抛出可区分的异常类型（均为 ValueError 子类）。

打印全部 [PASS]/[FAIL] 指标；任一硬约束失败则以非零退出码结束。
"""

import itertools
import math
import os
import random
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import statbudget  # noqa: E402
from statbudget import (  # noqa: E402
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
FAILURES = []


def log(msg=""):
    print(msg)


def check(name, ok, detail=""):
    tag = "PASS" if ok else "FAIL"
    log("[%s] %s%s" % (tag, name, ("  -- " + detail) if detail else ""))
    if not ok:
        FAILURES.append(name)


# --------------------------------------------------------------------------- #
# 独立参照
# --------------------------------------------------------------------------- #
def oracle_value(coef, alloc):
    return sum(coef[n] * sum(1.0 / k for k in range(1, x + 1))
               for n, x in alloc.items())


def compositions(total, k):
    if k == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in compositions(total - first, k - 1):
            yield (first,) + rest


def brute_optimum(budget, coef):
    names = sorted(coef)
    best = -math.inf
    for combo in compositions(budget, len(names)):
        val = oracle_value(coef, dict(zip(names, combo)))
        best = max(best, val)
    return best


def dp_optimum(budget, coef):
    names = sorted(coef)
    neg = -math.inf
    dp = [neg] * (budget + 1)
    dp[0] = 0.0
    for n in names:
        w = coef[n]
        sv = [0.0] + [sum(w / k for k in range(1, x + 1))
                      for x in range(1, budget + 1)]
        ndp = [neg] * (budget + 1)
        for used in range(budget + 1):
            for x in range(used + 1):
                if dp[used - x] != neg:
                    ndp[used] = max(ndp[used], dp[used - x] + sv[x])
        dp = ndp
    return dp[budget]


def stable_oracle(budget, coef):
    names = sorted(coef)
    cands = [(coef[n] / k, n, k) for n in names for k in range(1, budget + 1)]
    cands.sort(key=lambda c: -c[0])  # 稳定排序：等值保持 (名升序, 层升序) 生成序
    cnt = Counter(n for _mv, n, _k in cands[:budget])
    return {n: cnt.get(n, 0) for n in names}


def expect_raise(label, fn, *types):
    try:
        fn()
    except types as e:
        log("[PASS] %s -> %s: %s" % (label, type(e).__name__, e))
        return True
    except Exception as e:  # noqa: BLE001
        check(label, False, "raised %s: %s" % (type(e).__name__, e))
        return False
    check(label, False, "no exception raised")
    return False


# --------------------------------------------------------------------------- #
# 0. 冒烟夹具与基本契约
# --------------------------------------------------------------------------- #
log("== 基本契约 / 类型 / 确定性 ==")
s0 = StatBudget(10, {"str": 1.0, "agi": 1.2})
a0 = s0.allocate()
log("冒烟分配 StatBudget(10, {str:1.0, agi:1.2}) -> %r" % a0)
check("allocate 返回 dict 且值全为 int",
      isinstance(a0, dict) and all(type(v) is int for v in a0.values()))
check("整数分配合计恰好等于预算 10（<=1e-12）",
      abs(sum(a0.values()) - 10) <= 1e-12, "sum=%r" % sum(a0.values()))
check("names() 返回按名升序的 list", s0.names() == ["agi", "str"], "names=%r" % s0.names())
check("cost 返回 float",
      isinstance(s0.cost("str", 1), float) and isinstance(s0.cost("agi", 1), float)
      and isinstance(s0.cost("str", 3), float))
check("结果确定（同参跨实例 / 重复调用）",
      StatBudget(10, {"agi": 1.2, "str": 1.0}).allocate() == a0
      and s0.allocate() == a0)
_copy_check = s0.allocate()
_copy_check["str"] = 999
_copy_check["x"] = 1
_fresh = s0.allocate()
check("allocate 返回副本（修改返回值不影响实例）",
      _fresh.get("x") is None and _fresh["str"] == a0["str"] and _fresh == a0,
      "fresh=%r" % _fresh)
s0b = StatBudget(10.0, {"a": 1.0, "b": 2.0})
check("整值 float 预算可接受且合计精确",
      s0b.budget == 10 and sum(s0b.allocate().values()) == 10)

# --------------------------------------------------------------------------- #
# 1. 费用曲线形状
# --------------------------------------------------------------------------- #
log("")
log("== 费用曲线：单调递增 + 一阶差分非减 ==")
shape_ok = True
shape_detail = []
rng = random.Random(20261204)
for trial in range(60):
    k = rng.randint(1, 6)
    curve = {"c%d" % i: round(rng.uniform(0.05, 50.0), 6) for i in range(k)}
    sb = StatBudget(40, curve)
    nmax = rng.randint(5, 40)
    for name, w in curve.items():
        costs = [sb.cost(name, n) for n in range(nmax + 1)]
        if any(costs[n] <= costs[n - 1] for n in range(1, nmax + 1)):
            shape_ok = False
            shape_detail.append("monotone fail %s" % name)
        diffs = [costs[n] - costs[n - 1] for n in range(1, nmax + 1)]
        if any(diffs[d] < diffs[d - 1] - 1e-12 for d in range(1, len(diffs))):
            shape_ok = False
            shape_detail.append("diff fail %s" % name)
        if abs(sb.cost(name, 1) - w) > 1e-12:
            shape_ok = False
            shape_detail.append("anchor fail %s" % name)
check("60 组随机曲线全部严格递增且一阶差分非减", shape_ok, "; ".join(shape_detail[:3]))
check("公式锚点 cost(str,n)=1.0*n(n+1)/2",
      [s0.cost("str", n) for n in range(0, 5)] == [0.0, 1.0, 3.0, 6.0, 10.0])
check("冒烟曲线 monotone: cost(str,2) >= cost(str,1)",
      s0.cost("str", 2) >= s0.cost("str", 1))

# --------------------------------------------------------------------------- #
# 2. 最优性对照（暴力 + DP，属性数 <= 6）
# --------------------------------------------------------------------------- #
log("")
log("== 最优分配 vs 暴力枚举 / 背包 DP（属性数 <= 6） ==")
opt_ok = True
opt_detail = []
for trial in range(60):
    r = random.Random(5000 + trial)
    k = r.randint(1, 6)
    B = r.randint(1, 11)
    curve = {"a%d" % i: round(r.uniform(0.2, 4.0), 6) for i in range(k)}
    sb = StatBudget(B, curve)
    alloc = sb.allocate()
    got = sb.value_of(alloc)
    brute = brute_optimum(B, curve)
    dp = dp_optimum(B, curve)
    if abs(brute - dp) > 1e-9 or brute - got > TOL or abs(got - dp) > 1e-7:
        opt_ok = False
        opt_detail.append("trial %d B=%d curve=%s got=%.12f brute=%.12f dp=%.12f"
                          % (trial, B, curve, got, brute, dp))
        break
    if alloc != stable_oracle(B, curve):
        opt_ok = False
        opt_detail.append("stable-oracle count mismatch trial %d" % trial)
        break
check("60 组随机 <=6 属性用例：价值差 0 且计数与稳定参照一致",
      opt_ok, "; ".join(opt_detail))

# 硬编码已知最优 / 平局用例
tie = StatBudget(3, {"b": 1.0, "a": 1.0})
check("精确平局按属性名优先：B=3 {a,b} w=1 -> {a:2,b:1}",
      tie.allocate() == {"a": 2, "b": 1}, "got=%r" % tie.allocate())
cross = StatBudget(5, {"a": 1.0, "b": 2.0})
check("跨系数精确平局 (1/2 == 2/4) 按名优先 -> {a:2,b:3}",
      cross.allocate() == {"a": 2, "b": 3}, "got=%r" % cross.allocate())
check("选择序列携带递减边际价值且名字顺序可核对",
      [m for _n, _l, m in tie.selection_order()] == sorted(
          [m for _n, _l, m in tie.selection_order()], reverse=True))

# --------------------------------------------------------------------------- #
# 3. 性能：1 万次求解 <= 700 ms（best of 3，复用实例）
# --------------------------------------------------------------------------- #
log("")
log("== 性能（10,000 次 allocate，best of 3） ==")
perf_curve = {"stat_%02d" % i: round(0.5 + 0.13 * i, 3) for i in range(6)}
ps = StatBudget(20, perf_curve)
ps.allocate()
best_ms = float("inf")
for _ in range(3):
    t0 = time.perf_counter()
    last = None
    for _i in range(10_000):
        last = ps.allocate()
    best_ms = min(best_ms, (time.perf_counter() - t0) * 1000.0)
check("1 万次 allocate <= 700 ms", best_ms <= PERF_BUDGET_MS,
      "best=%.1f ms (sum=%d)" % (best_ms, sum(last.values())))

# 全新实例吞吐（更严格，仅信息性 + 宽松上界，避免共享负载下误报）
t0 = time.perf_counter()
total = 0
for _ in range(10_000):
    total += sum(StatBudget(10, {"str": 1.0, "agi": 1.2, "dex": 0.9,
                                 "vit": 1.1, "luk": 0.7, "int": 1.3}).allocate().values())
fresh_ms = (time.perf_counter() - t0) * 1000.0
log("[INFO] 1 万次全新构造+求解 = %.1f ms (total=%d)" % (fresh_ms, total))
check("1 万次全新求解 <= 700 ms（严格吞吐）", fresh_ms <= PERF_BUDGET_MS,
      "%.1f ms" % fresh_ms)

# --------------------------------------------------------------------------- #
# 4. 错误分类：非法预算 vs 非法曲线可区分，且都是 ValueError
# --------------------------------------------------------------------------- #
log("")
log("== 错误分类 ==")
for bad in (0, -1, -0.5, 1.5, float("nan"), float("inf"), "10", None, True):
    expect_raise("非法预算 %r" % (bad,), lambda b=bad: StatBudget(b, {"a": 1.0}),
                 InvalidBudgetError)
for bad in ({}, None, "x", [], {"a": 0.0}, {"a": -1.0}, {"a": float("nan")},
            {"a": float("inf")}, {"a": "x"}, {1: 1.0}, {"": 1.0}):
    expect_raise("非法曲线 %r" % (bad,), lambda c=bad: StatBudget(10, c),
                 InvalidCurveError)
expect_raise("未知属性 cost('zz',1)", lambda: s0.cost("zz", 1), InvalidStatError)
expect_raise("非法点数 cost('str',-1)", lambda: s0.cost("str", -1), InvalidPointError)

distinct = (
    issubclass(InvalidBudgetError, StatBudgetError)
    and issubclass(InvalidCurveError, StatBudgetError)
    and issubclass(StatBudgetError, ValueError)
    and InvalidBudgetError is not InvalidCurveError
    and not issubclass(InvalidBudgetError, InvalidCurveError)
    and not issubclass(InvalidCurveError, InvalidBudgetError)
    and BadBudgetError is InvalidBudgetError
    and BadCurveError is InvalidCurveError
    and statbudget.StatBudget is StatBudget
)
check("预算/曲线错误类型可区分、均为 ValueError、别名与包导出正确", distinct)

# 实际异常对象互不被平级 except 捕获
cross_caught = False
try:
    StatBudget(10, {})
except InvalidBudgetError:
    cross_caught = True
except InvalidCurveError:
    pass
check("InvalidCurveError 不被 InvalidBudgetError 捕获", not cross_caught)

# --------------------------------------------------------------------------- #
log("")
if FAILURES:
    log("SELF-CHECK FAILED: %d item(s): %s" % (len(FAILURES), FAILURES))
    sys.exit(1)
log("ALL SPEC CHECKS PASSED")
sys.exit(0)
