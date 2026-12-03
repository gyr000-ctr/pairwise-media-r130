"""性能：10 万次结算不超过 300 ms。"""

import time

from damagemitigate import DamageMitigate


def _build_populated():
    dm = DamageMitigate(0.9)
    # 混合加法 / 乘法、多来源多互斥组
    for i in range(16):
        dm.add(
            0.01 + (i % 5) * 0.02,
            "add" if i % 2 == 0 else "mul",
            source=f"src{i}",
            group=f"grp{i}",
        )
    return dm


def test_100k_apply_under_300ms():
    dm = _build_populated()
    n = 100_000

    start = time.perf_counter()
    total = 0.0
    for i in range(n):
        total += dm.apply(100.0, "physical")
    elapsed = time.perf_counter() - start

    assert total > 0.0  # 防止被优化掉
    assert elapsed < 0.3, f"10 万次结算耗时 {elapsed * 1000:.1f} ms，超过 300 ms"


def test_100k_true_damage_under_300ms():
    dm = _build_populated()
    n = 100_000

    start = time.perf_counter()
    total = 0.0
    for i in range(n):
        total += dm.apply(100.0, "true")
    elapsed = time.perf_counter() - start

    assert total == n * 100.0
    assert elapsed < 0.3, f"10 万次真实伤害结算耗时 {elapsed * 1000:.1f} ms"


def test_mixed_workload_100k_under_300ms():
    # 含部分规则变更（触发缓存重建）的混合负载
    dm = DamageMitigate(0.9)
    for i in range(8):
        dm.add(0.05, "add", source=f"s{i}", group=f"g{i}")

    n = 100_000
    start = time.perf_counter()
    acc = 0.0
    for i in range(n):
        if i % 1000 == 0:
            dm.add(0.03, "mul", source="rot", group="rot")
        acc += dm.apply(10.0, "physical")
    elapsed = time.perf_counter() - start

    assert acc > 0.0
    assert elapsed < 0.3, f"混合负载 10 万次耗时 {elapsed * 1000:.1f} ms"
