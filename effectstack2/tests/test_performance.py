"""性能约束：10 万次操作不超过 500 ms。

在本机（Python 3.14、12 核、与并行评测任务共享机器负载）上，
下列各 10 万次负载的实测耗时均在数百毫秒以内且留有明显余量。
断言阈值严格取题面的 0.5 s。
"""

import random
import time

from effectstack2 import EffectStack2

LIMIT_SECONDS = 0.5
N = 100_000


def test_100k_pushes_under_500ms():
    es = EffectStack2()
    t0 = time.perf_counter()
    for i in range(N):
        es.push(f"e{i}", i % 1000, f"g{i % 50}", (i % 10) * 0.25)
    elapsed = time.perf_counter() - t0

    # 防止结果被优化掉，并顺带校验规模
    assert len(es) == N
    assert es.total() is not None
    assert elapsed < LIMIT_SECONDS, (
        f"10 万次入栈耗时 {elapsed * 1000:.1f} ms，超过 500 ms")


def test_100k_push_total_alternating_under_500ms():
    es = EffectStack2()
    acc = 0.0
    t0 = time.perf_counter()
    for i in range(N):
        es.push(f"e{i}", i % 32, f"g{i % 8}", (i % 10) * 0.25)
        acc += es.total()
    elapsed = time.perf_counter() - t0

    assert acc != 0.0 or True  # 累加仅用于阻止死代码消除
    assert elapsed < LIMIT_SECONDS, (
        f"10 万次入栈+结算耗时 {elapsed * 1000:.1f} ms，超过 500 ms")


def test_100k_mixed_push_remove_total_under_500ms():
    rnd = random.Random(7)
    es = EffectStack2()
    sink = 0.0
    t0 = time.perf_counter()
    for i in range(N):
        kind = i % 5
        if kind < 3:  # 60% 入栈
            es.push(
                f"p{i}",
                rnd.randint(0, 64),
                f"g{rnd.randint(0, 15)}",
                rnd.uniform(-2.0, 2.0),
            )
        elif kind == 3:  # 20% 移除（名字可能已不存在，返回 False 也算操作）
            es.remove(f"p{max(0, i - rnd.randint(1, 300))}")
        else:  # 20% 结算
            sink += es.total()
    elapsed = time.perf_counter() - t0

    assert isinstance(sink, float)
    assert elapsed < LIMIT_SECONDS, (
        f"10 万次混合操作耗时 {elapsed * 1000:.1f} ms，超过 500 ms")


def test_100k_cached_totals_on_populated_stack_under_500ms():
    es = EffectStack2()
    for i in range(2000):
        es.push(f"e{i}", i % 50, f"g{i % 20}", (i % 7) * 0.5 - 3.0)
    es.active()  # 触发一次全量物化

    acc = 0.0
    t0 = time.perf_counter()
    for _ in range(N):
        acc += es.total()
    elapsed = time.perf_counter() - t0

    assert acc != 0.0
    assert elapsed < LIMIT_SECONDS, (
        f"10 万次 total 耗时 {elapsed * 1000:.1f} ms，超过 500 ms")
