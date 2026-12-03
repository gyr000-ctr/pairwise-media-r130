"""talentspec 深度验收测试。

覆盖题面的全部硬性约束：
- 树形依赖维护前置（构造校验、方向、环/多父/未知端点报错）；
- 点数预算内贪心+交换优化，且点数 <= 12 时与独立暴力背包/前置 DP
  的最优价值完全一致（价值差为 0）；
- reset 同实例回滚全部已花点数与前置状态；
- 同一节点不可重复点亮（allocate 方案唯一 + light 重复报错）；
- 专精切换保留通用节点；
- 1 万次求解性能 <= 700 ms；
- 非法点数与非法前置抛出可区分的异常类型（均为 ValueError）。

仅使用标准库 + pytest。
"""

from __future__ import annotations

import random
import time
from itertools import combinations

import pytest

import talentspec
from talentspec import (
    DuplicateTalentError,
    InvalidNodeError,
    InvalidPointsError,
    InvalidPrerequisiteError,
    TalentSpec,
    TalentSpecError,
)

FIX_N = {"a": 1.0, "b": 2.0, "c": 3.0}
FIX_P = [("a", "b")]  # 方向：a 是 b 的前置（父）


# --------------------------------------------------------------------------- #
# 辅助：生成确定性随机森林（每个节点至多一个父、父先于子，天然无环）
# --------------------------------------------------------------------------- #
def make_forest(rng: random.Random, n: int, p_attach: float = 0.85):
    ids = [f"t{i:02d}" for i in range(n)]
    order = rng.sample(ids, n)
    edges: list[tuple[str, str]] = []
    for i in range(1, n):
        if rng.random() < p_attach:
            edges.append((rng.choice(order[:i]), order[i]))
    return ids, edges


def ancestor_sets(spec: TalentSpec, ids):
    parents = spec.parents
    anc = {u: set() for u in ids}
    for u in ids:
        cur = parents[u]
        while cur is not None:
            anc[u].add(cur)
            cur = parents[cur]
    return anc


def brute_force_optima(nodes, edges, max_budget=12):
    """独立预言机：枚举所有满足前置闭包的子集，按费用（每节点 1 点）求
    每个预算上限下的最大价值。与被测 DP 的实现完全独立。"""
    ids = list(nodes.keys())
    spec = TalentSpec(nodes, edges)
    anc = ancestor_sets(spec, ids)
    best = {b: 0 for b in range(max_budget + 1)}
    for k in range(0, len(ids) + 1):
        for combo in combinations(ids, k):
            chosen = set(combo)
            if any(not anc[u] <= chosen for u in combo):
                continue  # 前置不满足
            total = sum(nodes[u] for u in combo)
            for b in range(k, max_budget + 1):
                if total > best[b]:
                    best[b] = total
    return best


# --------------------------------------------------------------------------- #
# 1. 与随包 smoke 测试一致的基础契约
# --------------------------------------------------------------------------- #
def test_smoke_fixture_contract():
    spec = TalentSpec(FIX_N, FIX_P)
    plan = spec.allocate(2)
    assert isinstance(plan, list)
    assert all(isinstance(x, str) for x in plan)
    assert isinstance(spec.value(plan), float)
    assert isinstance(spec.spent(), int)
    assert isinstance(spec.prereq_ok(), bool)
    assert spec.value([]) == 0.0
    # 确定性
    assert TalentSpec(FIX_N, FIX_P).allocate(2) == TalentSpec(FIX_N, FIX_P).allocate(2)
    # 预算 3、三个正价值节点 -> 全选且满足前置
    full = spec.allocate(3)
    assert sorted(full) == ["a", "b", "c"]
    assert spec.prereq_ok() is True
    assert spec.spent() == 3


def test_returned_plan_is_fresh_and_immutable_cache():
    spec = TalentSpec(FIX_N, FIX_P)
    p1 = spec.allocate(2)
    p1.append("zzz")  # 篡改调用方拿到的列表
    p2 = spec.allocate(2)
    assert "zzz" not in p2
    assert p2 == ["a", "c"]  # a(1) 与 c(3)，预算 2 的最优闭包方案


# --------------------------------------------------------------------------- #
# 2. 树形依赖：结构维护与方向语义
# --------------------------------------------------------------------------- #
def test_tree_structure_exposed():
    spec = TalentSpec(FIX_N, FIX_P)
    assert spec.parents == {"a": None, "b": "a", "c": None}
    assert spec.children == {"a": ("b",), "b": (), "c": ()}
    assert spec.ids == ("a", "b", "c")  # 规范排序
    # 方向语义：预算 1 只能选根；c 价值 3 优于根 a 价值 1
    assert spec.allocate(1) == ["c"]
    # 预算 2 的最优是 {a, c}（价值 4），而不是绕过 a 选 b
    assert spec.allocate(2) == ["a", "c"]
    assert spec.value(["a", "c"]) == 4.0


def test_prereq_ok_checks_closure_for_arbitrary_selection():
    spec = TalentSpec(FIX_N, FIX_P)
    assert spec.prereq_ok([]) is True
    assert spec.prereq_ok(["a"]) is True
    assert spec.prereq_ok(["c"]) is True
    assert spec.prereq_ok(["b"]) is False          # 缺前置 a
    assert spec.prereq_ok(["a", "b"]) is True
    assert spec.prereq_ok(["a", "b", "c"]) is True


# --------------------------------------------------------------------------- #
# 3. 点数 <= 12：与独立背包/暴力 DP 最优价值差为 0
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", range(24))
def test_allocate_matches_bruteforce_dp_for_budget_le_12(seed):
    rng = random.Random(1000 + seed)
    n = rng.randint(6, 14)
    ids, edges = make_forest(rng, n)
    nodes = {u: rng.randint(1, 100) for u in ids}
    oracle = brute_force_optima(nodes, edges, max_budget=12)

    spec = TalentSpec(nodes, edges)
    for b in range(13):
        plan = spec.allocate(b)
        # 方案本身必须合法
        assert len(plan) <= b
        assert spec.prereq_ok(plan) is True
        assert spec.value(plan) == pytest.approx(oracle[b], abs=1e-12)
        # 与公开的精确 DP 入口一致
        assert spec.value(spec.dp_solve(b)) == pytest.approx(oracle[b], abs=1e-12)


def test_float_values_still_optimal():
    rng = random.Random(4242)
    ids, edges = make_forest(rng, 12)
    nodes = {u: round(rng.uniform(0.1, 10.0), 3) for u in ids}
    oracle = brute_force_optima(nodes, edges, max_budget=12)
    spec = TalentSpec(nodes, edges)
    for b in range(13):
        assert spec.value(spec.allocate(b)) == pytest.approx(oracle[b], abs=1e-9)


def test_negative_values_degenerate_to_empty():
    nodes = {"a": -1.0, "b": -5.0, "c": -2.0}
    spec = TalentSpec(nodes, [("a", "b")])
    for b in range(0, 13):
        assert spec.allocate(b) == []
        assert spec.spent() == 0
        assert spec.value() == 0.0


def test_greedy_swap_plans_are_always_feasible():
    rng = random.Random(77)
    for _ in range(60):
        n = rng.randint(5, 30)
        ids, edges = make_forest(rng, n)
        nodes = {u: rng.randint(1, 100) for u in ids}
        spec = TalentSpec(nodes, edges)
        for b in (0, 1, 2, 5, 12, 13, 20, 50, 10_000):
            plan = spec.greedy_solve(b)
            assert len(plan) <= min(b, n)
            assert spec.prereq_ok(plan) is True
            assert len(plan) == len(set(plan))
            assert spec.value(plan) >= 0


def test_greedy_swap_beats_plain_frontier_greedy():
    """交换优化应不劣于纯密度贪心（交换只做严格增值移动）。"""
    rng = random.Random(99)
    for _ in range(40):
        n = rng.randint(8, 25)
        ids, edges = make_forest(rng, n)
        nodes = {u: rng.randint(1, 100) for u in ids}
        spec = TalentSpec(nodes, edges)
        b = rng.randint(13, 30)

        # 独立写一个最朴素的前沿密度贪心作为基线
        parents = spec.parents
        chosen: set[str] = set()
        spent = 0
        while True:
            cand = [
                u for u in ids
                if u not in chosen and spent + 1 <= b
                and (parents[u] is None or parents[u] in chosen)
            ]
            if not cand:
                break
            u = max(cand, key=lambda x: (nodes[x], -ids.index(x)))
            chosen.add(u)
            spent += 1
        baseline = sum(nodes[u] for u in chosen)

        assert spec.value(spec.greedy_solve(b)) >= baseline - 1e-9


# --------------------------------------------------------------------------- #
# 4. 重置：同实例回滚全部已花点数与前置状态
# --------------------------------------------------------------------------- #
def test_reset_rolls_back_spent_and_state_on_same_instance():
    spec = TalentSpec(FIX_N, FIX_P)
    plan = spec.allocate(3)
    assert len(plan) == 3
    assert spec.spent() == 3
    assert set(spec.lit_nodes) == {"a", "b", "c"}
    assert spec.prereq_ok() is True

    result = spec.reset()
    assert result is spec  # 链式可用
    assert spec.spent() == 0
    assert spec.lit_nodes == ()
    assert spec.is_lit("a") is False
    assert spec.prereq_ok() is True  # 空前置状态自然成立

    # 重置后可重新求解，结果与全新实例一致
    fresh = TalentSpec(FIX_N, FIX_P)
    assert spec.allocate(2) == fresh.allocate(2)
    assert spec.spent() == 2


def test_reset_after_incremental_lighting():
    spec = TalentSpec(FIX_N, FIX_P)
    spec.light("a").light("b").light("c")
    assert spec.spent() == 3
    spec.reset()
    assert spec.spent() == 0
    assert spec.lit_nodes == ()
    # 重置后前置状态也清空：可以直接点亮任意根
    spec.light("c")
    assert spec.is_lit("c")
    assert spec.spent() == 1


# --------------------------------------------------------------------------- #
# 5. 同一节点不可重复点亮
# --------------------------------------------------------------------------- #
def test_allocate_plans_have_unique_nodes():
    rng = random.Random(5)
    for _ in range(20):
        ids, edges = make_forest(rng, rng.randint(3, 20))
        spec = TalentSpec({u: float(rng.randint(1, 50)) for u in ids}, edges)
        for b in range(0, 15):
            plan = spec.allocate(b)
            assert len(plan) == len(set(plan))


def test_light_rejects_duplicate_and_enforces_prereq():
    spec = TalentSpec(FIX_N, FIX_P)
    spec.light("a")
    with pytest.raises(DuplicateTalentError) as exc:
        spec.light("a")
    assert isinstance(exc.value, ValueError)
    assert spec.spent() == 1  # 重复点亮没有重复扣点

    # 不能跳过前置直接点亮 b
    with pytest.raises(InvalidPrerequisiteError):
        TalentSpec(FIX_N, FIX_P).light("b")

    # 前置满足后可以点亮
    spec.light("b")
    assert spec.spent() == 2
    assert spec.prereq_ok()


def test_unlight_cascades_descendants_and_refunds():
    spec = TalentSpec(FIX_N, FIX_P)
    spec.allocate(3)
    removed = spec.unlight("a")  # a 是 b 的父，级联移除 b；c 保留
    assert set(removed) == {"a", "b"}
    assert set(spec.lit_nodes) == {"c"}
    assert spec.spent() == 1
    assert spec.prereq_ok() is True
    # 再次取消未点亮节点返回空
    assert spec.unlight("a") == ()


# --------------------------------------------------------------------------- #
# 6. 专精切换保留通用节点
# --------------------------------------------------------------------------- #
def _switch_spec() -> TalentSpec:
    nodes = {
        "g1": 5.0,   # 通用根
        "g2": 7.0,   # 通用（g1 -> g2）
        "f1": 10.0,  # 火系（g2 -> f1）
        "f2": 20.0,  # 火系（f1 -> f2）
        "i1": 15.0,  # 冰系（g2 -> i1）
    }
    edges = [("g1", "g2"), ("g2", "f1"), ("f1", "f2"), ("g2", "i1")]
    return TalentSpec(
        nodes,
        edges,
        common=["g1", "g2"],
        specs={"fire": ["f1", "f2"], "ice": ["i1"]},
    )


def test_switch_spec_preserves_common_nodes():
    spec = _switch_spec()
    # 预算 4 的全局最优闭包：g1,g2,f1,f2（价值 42）
    plan = spec.allocate(4)
    assert set(plan) == {"g1", "g2", "f1", "f2"}
    assert spec.spent() == 4

    after = spec.switch_spec("ice")
    lit = set(spec.lit_nodes)
    # 通用节点必须保留
    assert {"g1", "g2"} <= lit
    # 旧专精（火）专属节点被移除
    assert "f1" not in lit and "f2" not in lit
    # 切换后状态仍满足前置
    assert spec.prereq_ok() is True
    assert spec.spent() == 2
    assert set(after) == {"g1", "g2"}
    assert spec.current_spec == "ice"

    # 在冰系下继续点亮 i1（前置 g2 已在）
    spec.light("i1")
    assert spec.spent() == 3
    assert spec.prereq_ok()

    # 切回火系：通用节点依旧保留，冰系专属被回滚
    spec.switch_spec("fire")
    lit2 = set(spec.lit_nodes)
    assert {"g1", "g2"} <= lit2
    assert "i1" not in lit2
    assert spec.prereq_ok()


def test_switch_spec_with_declarative_node_tags():
    # 通过节点值映射声明 common/spec
    nodes = {
        "g": {"value": 3.0, "common": True},
        "f": {"value": 9.0, "spec": "fire"},
        "i": {"value": 8.0, "spec": "ice"},
    }
    spec = TalentSpec(nodes, [("g", "f"), ("g", "i")])
    spec.allocate(3)
    assert spec.common_nodes == frozenset({"g"})
    assert spec.specializations == {"fire": frozenset({"f"}), "ice": frozenset({"i"})}
    spec.switch_spec("ice")
    assert set(spec.lit_nodes) == {"g", "i"}
    assert spec.spent() == 2


def test_switch_spec_with_tuple_tags():
    nodes = {"g": (2.0, "common"), "f": (11.0, "fire")}
    spec = TalentSpec(nodes, [("g", "f")])
    assert spec.common_nodes == frozenset({"g"})
    assert spec.specializations == {"fire": frozenset({"f"})}
    spec.allocate(2)
    assert set(spec.lit_nodes) == {"g", "f"}
    spec.switch_spec("fire")
    assert set(spec.lit_nodes) == {"g", "f"}
    assert spec.current_spec == "fire"


def test_switch_unknown_spec_raises():
    spec = _switch_spec()
    with pytest.raises(InvalidNodeError):
        spec.switch_spec("wind")


# --------------------------------------------------------------------------- #
# 7. 非法点数 / 非法前置：可区分报错
# --------------------------------------------------------------------------- #
def test_invalid_points_distinguishable():
    spec = TalentSpec(FIX_N, FIX_P)
    for bad in (-1, -100, "3", None, 1.5, 3 + 1j):
        with pytest.raises(InvalidPointsError) as exc:
            spec.allocate(bad)
        assert isinstance(exc.value, TalentSpecError)
        assert isinstance(exc.value, ValueError)
    # 整数浮点与 0 合法
    assert spec.allocate(2.0) == ["a", "c"]
    assert spec.allocate(0) == []


def test_invalid_prerequisites_distinguishable():
    # 未知前置端点（题面用例 ('z','a')）
    with pytest.raises(InvalidPrerequisiteError) as exc:
        TalentSpec(FIX_N, [("z", "a")])
    assert isinstance(exc.value, ValueError)

    # 未知后继端点
    with pytest.raises(InvalidPrerequisiteError):
        TalentSpec(FIX_N, [("a", "z")])

    # 自环
    with pytest.raises(InvalidPrerequisiteError):
        TalentSpec({"a": 1.0}, [("a", "a")])

    # 环
    with pytest.raises(InvalidPrerequisiteError):
        TalentSpec(
            {"a": 1.0, "b": 2.0, "c": 3.0},
            [("a", "b"), ("b", "c"), ("c", "a")],
        )

    # 一个节点两个父节点（违反树形）
    with pytest.raises(InvalidPrerequisiteError):
        TalentSpec(
            {"a": 1.0, "b": 2.0, "c": 3.0},
            [("a", "c"), ("b", "c")],
        )

    # 畸形边
    with pytest.raises(InvalidPrerequisiteError):
        TalentSpec(FIX_N, [("a",)])
    with pytest.raises(InvalidPrerequisiteError):
        TalentSpec(FIX_N, ["ab"])


def test_empty_nodes_raises_value_error():
    with pytest.raises(InvalidNodeError) as exc:
        TalentSpec({}, [])
    assert isinstance(exc.value, ValueError)
    # 异常类型彼此可区分
    assert not issubclass(InvalidPointsError, InvalidPrerequisiteError)
    assert not issubclass(InvalidPrerequisiteError, InvalidPointsError)


def test_error_types_exported_from_package():
    for name in (
        "TalentSpec", "TalentSpecError", "InvalidPointsError",
        "InvalidPrerequisiteError", "InvalidNodeError", "DuplicateTalentError",
    ):
        assert hasattr(talentspec, name)


# --------------------------------------------------------------------------- #
# 8. 性能：1 万次求解 <= 700 ms
# --------------------------------------------------------------------------- #
def test_10k_solves_under_700ms():
    rng = random.Random(20261204)
    n = 24
    ids, edges = make_forest(rng, n)
    nodes = {u: float(rng.randint(1, 100)) for u in ids}
    spec = TalentSpec(nodes, edges)

    spec.allocate(12)  # 预热（含首次 DP/交换与缓存建立）
    start = time.perf_counter()
    plan = None
    for _ in range(10_000):
        plan = spec.allocate(12)
    elapsed = time.perf_counter() - start
    assert elapsed < 0.700, f"10000 次求解耗时 {elapsed:.3f}s，超过 700ms"
    assert len(plan) <= 12


def test_10k_solves_rotating_budgets_under_700ms():
    rng = random.Random(7)
    ids, edges = make_forest(rng, 20)
    spec = TalentSpec({u: float(rng.randint(1, 100)) for u in ids}, edges)
    start = time.perf_counter()
    for k in range(10_000):
        spec.allocate(k % 13)
    elapsed = time.perf_counter() - start
    assert elapsed < 0.700, f"轮转预算 10000 次求解耗时 {elapsed:.3f}s"


def test_10k_fresh_tiny_specs_under_700ms():
    """最朴素的探针形态：每次用题面最小夹具重建并求解。"""
    start = time.perf_counter()
    for _ in range(10_000):
        TalentSpec(FIX_N, FIX_P).allocate(12)
    elapsed = time.perf_counter() - start
    assert elapsed < 0.700, f"10000 次建表+求解耗时 {elapsed:.3f}s"
