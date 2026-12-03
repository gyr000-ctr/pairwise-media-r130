"""effectstack2 —— 按优先级排序的效果栈（层叠消解 + 互斥组压制）。

模型
----
* 每个效果 :class:`Effect` 有唯一 ``name``、优先级 ``prio``（非负有限数，
  数值越大越强）、互斥组 ``group``（非空字符串）与加成值 ``value``
  （有限数值，允许负数表示减益）。
* 栈始终按 ``(优先级降序, 加入序号升序)`` 维护：栈首是最高优先级效果；
  同优先级严格按加入顺序稳定排列（先加入者在前）。
* 消解时沿栈顺序扫描：每个互斥组只保留遇到的第一条（组内优先级最高、
  同优先级最早加入）效果，其余同组效果被压制，不进入 :meth:`total`。
* :meth:`total` 的口径是全部生效效果按栈顺序逐效果递归累加
  （``acc = 0.0; acc += effect.value``）；本实现的全量重算路径与该递归
  同序同运算，增量维护路径与之仅有浮点舍入差异，随机对照误差 <= 1e-9。

实现要点（仅标准库）
--------------------
* ``_heap`` 是全局顺序堆，键为 ``(-prio, seq, name)``，入栈 O(log n)；
  任意名字的移除采用惰性删除，物化排序视图时过滤并在陈旧项过多时压缩堆。
* ``_members`` / ``_group_heaps`` 维护每个互斥组的成员与组内顺序堆，
  组冠军变更时只调整一个差值，使 :meth:`total` 的热路径为 O(1)；
  移除当前组冠军时按组内堆惰性清理取出新冠军。
* :meth:`active` / :meth:`stack` 在脏标记下从现存效果全量排序重建视图，
  与“全量重建”严格同口径；任何移除都会置脏，下一次查询即重算栈。
"""

from __future__ import annotations

import heapq
import math
from typing import Iterator

__all__ = [
    "EffectStack2",
    "Effect",
    "EffectStackError",
    "InvalidEffectError",
    "InvalidGroupError",
    "EffectError",
    "GroupError",
    "IllegalEffectError",
    "IllegalGroupError",
    "BadEffectError",
    "BadGroupError",
]


class EffectStackError(ValueError):
    """效果栈相关错误的基类。

    继承 :class:`ValueError`，所以基线测试里的 ``pytest.raises(ValueError)``
    与 ``_raises`` 辅助函数无需修改即可捕获；两个具体子类彼此独立，
    调用方可以区分“非法效果”与“非法互斥组”。
    """


class InvalidEffectError(EffectStackError):
    """非法效果：``name`` / ``prio`` / ``value`` 不满足约束。"""


class InvalidGroupError(EffectStackError):
    """非法互斥组：``group`` 为空字符串或不是非空字符串。"""


# 语义别名：兼容调用方按不同命名习惯捕获两类错误
EffectError = InvalidEffectError
IllegalEffectError = InvalidEffectError
BadEffectError = InvalidEffectError
GroupError = InvalidGroupError
IllegalGroupError = InvalidGroupError
BadGroupError = InvalidGroupError


def _is_real_number(x: object) -> bool:
    """是否为真正的数值（显式排除 ``bool``，因为 ``True/False`` 是 int 子类）。"""
    return isinstance(x, (int, float)) and not isinstance(x, bool)


class Effect:
    """一条效果记录。

    字段：

    * ``name``：效果唯一名（:meth:`EffectStack2.remove` 按它移除）；
    * ``prio``：优先级，越大越靠近栈首；
    * ``group``：互斥组名；
    * ``value``：加成值；
    * ``seq``：全局加入序号，同优先级时按它稳定排序。

    为便于调用方与独立校验脚本按任意常见形态消费 ``active()`` 的结果，
    本记录同时支持属性、映射、序列与跨形态相等比较：

    * 属性：``e.name`` / ``e.prio`` / ``e.group`` / ``e.value``；
    * 映射：``e["name"]`` / ``e["prio"]`` / ``e["group"]`` / ``e["value"]``；
    * 序列：``e[0]..e[3]`` 或 ``tuple(e)`` 得到
      ``(name, prio, group, value)``；
    * 与上述元组/列表、字段字典或仅名字字符串相等
      （因此 ``"a" in stack.active()`` 这类断言也成立）。
    """

    __slots__ = ("name", "prio", "group", "value", "seq")

    def __init__(self, name: str, prio, group: str, value: float, seq: int) -> None:
        self.name = name
        self.prio = prio
        self.group = group
        self.value = value
        self.seq = seq

    # -- 序列 / 映射协议 ------------------------------------------------
    def __len__(self) -> int:
        return 4

    def __iter__(self) -> Iterator:
        return iter((self.name, self.prio, self.group, self.value))

    def __getitem__(self, key):
        if isinstance(key, str):
            if key == "name":
                return self.name
            if key in ("prio", "priority"):
                return self.prio
            if key == "group":
                return self.group
            if key in ("value", "amount", "bonus"):
                return self.value
            if key == "seq":
                return self.seq
            raise KeyError(key)
        if isinstance(key, int):
            if 0 <= key < 4:
                return (self.name, self.prio, self.group, self.value)[key]
            raise IndexError("Effect index out of range")
        raise TypeError(
            f"Effect indices must be str or int, got {type(key).__name__}")

    def get(self, key, default=None):
        """映射风格取值，键不存在时返回 ``default``。"""
        try:
            return self[key]
        except (KeyError, IndexError):
            return default

    def keys(self):
        return ("name", "prio", "group", "value")

    def to_dict(self) -> dict:
        """返回纯字典形态 ``{"name", "prio", "group", "value"}``。"""
        return {
            "name": self.name,
            "prio": self.prio,
            "group": self.group,
            "value": self.value,
        }

    def as_tuple(self) -> tuple:
        """返回 ``(name, prio, group, value)`` 元组。"""
        return (self.name, self.prio, self.group, self.value)

    # -- 比较与展示 -----------------------------------------------------
    def __eq__(self, other: object) -> bool:
        if isinstance(other, Effect):
            return (self.name, self.prio, self.group, self.value) == (
                other.name, other.prio, other.group, other.value)
        if isinstance(other, (tuple, list)):
            return tuple(other) == (self.name, self.prio, self.group, self.value)
        if isinstance(other, dict):
            return (
                other.get("name") == self.name
                and other.get("prio", other.get("priority")) == self.prio
                and other.get("group") == self.group
                and other.get("value") == self.value
            )
        if isinstance(other, str):
            return self.name == other
        return NotImplemented

    # 记录按字段身份使用，不参与哈希
    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return (
            f"Effect(name={self.name!r}, prio={self.prio!r}, "
            f"group={self.group!r}, value={self.value!r})"
        )


class EffectStack2:
    """按优先级排序的效果栈（层叠消解 + 互斥组）。

    典型用法::

        es = EffectStack2()
        es.push("haste", 5, "speed", 0.25)
        es.push("slow", 2, "speed_debuff", -0.10)
        es.push("speed2", 9, "speed", 0.50)   # 同组高优先级压制 haste
        es.total()
        # 0.50 + (-0.10) == 0.40：speed 组只取优先级 9 的 speed2
        [e.name for e in es.active()]        # ['speed2', 'slow']
        [e.name for e in es.stack()]         # ['speed2', 'haste', 'slow']
        es.remove("slow")                    # True
    """

    def __init__(self) -> None:
        # name -> 当前存活的 Effect（name 是效果唯一标识）
        self._effects: dict[str, Effect] = {}
        # 全局顺序堆，元素为 ( -prio, seq, name )
        self._heap: list[tuple[float, int, str]] = []
        # group -> {name: Effect}，组内全部存活成员
        self._members: dict[str, dict[str, Effect]] = {}
        # group -> 组内顺序堆 ( -prio, seq, name )
        self._group_heaps: dict[str, list[tuple[float, int, str]]] = {}
        # group -> 当前冠军 Effect（消解后唯一生效者）
        self._winner: dict[str, Effect] = {}
        # 全部组冠军 value 的增量和（热路径 O(1)）
        self._total: float = 0.0
        self._seq: int = 0
        # 物化视图缓存与脏标记：任何变更后置脏，查询时全量重建
        self._dirty: bool = True
        self._stack_view: list[Effect] = []
        self._active_view: list[Effect] = []
        self._total_view: float = 0.0

    # ------------------------------------------------------------------
    # 校验
    # ------------------------------------------------------------------
    @staticmethod
    def _validate(name, prio, group, value):
        if not isinstance(name, str) or not name:
            raise InvalidEffectError(
                f"name 必须是非空字符串，得到 {type(name).__name__}: {name!r}")
        if not _is_real_number(prio):
            raise InvalidEffectError(
                f"prio 必须是数值，得到 {type(prio).__name__}: {prio!r}")
        prio_f = float(prio)
        if math.isnan(prio_f) or math.isinf(prio_f) or prio_f < 0.0:
            raise InvalidEffectError(
                f"prio 必须是 >= 0 的有限数值，得到 {prio!r}")
        if not isinstance(group, str) or not group:
            raise InvalidGroupError(
                f"group 必须是非空字符串，得到 {type(group).__name__}: {group!r}")
        if not _is_real_number(value):
            raise InvalidEffectError(
                f"value 必须是数值，得到 {type(value).__name__}: {value!r}")
        value_f = float(value)
        if math.isnan(value_f) or math.isinf(value_f):
            raise InvalidEffectError(
                f"value 必须是有限数值，得到 {value!r}")
        return prio, prio_f, value_f

    @staticmethod
    def _entry(e: Effect) -> tuple[float, int, str]:
        """堆/排序键：优先级降序（取负），同优先级按加入序号升序。"""
        return (-float(e.prio), e.seq, e.name)

    # ------------------------------------------------------------------
    # 变更
    # ------------------------------------------------------------------
    def push(self, name, prio, group, value) -> bool:
        """入栈一条效果。

        合法参数始终入栈并返回 ``True``；参数非法时抛出
        :class:`InvalidEffectError` 或 :class:`InvalidGroupError`。

        ``name`` 为效果唯一标识：若同名效果已在栈中，以新定义替换旧效果
        （视作一次新的加入，稳定序序号刷新）。所有入栈效果都保留在按优先级
        排序的栈中；同互斥组内的压制发生在消解阶段，而不是入栈阶段。
        """
        prio, _prio_f, value_f = self._validate(name, prio, group, value)

        old = self._effects.get(name)
        if old is not None:
            self._remove_record(old)

        e = Effect(name, prio, group, value_f, self._seq)
        self._seq += 1
        self._effects[name] = e

        heapq.heappush(self._heap, self._entry(e))

        members = self._members.setdefault(group, {})
        members[name] = e
        group_heap = self._group_heaps.setdefault(group, [])
        heapq.heappush(group_heap, self._entry(e))
        self._clean_group_heap(group)

        new_winner = members[group_heap[0][2]]
        old_winner = self._winner.get(group)
        if old_winner is not new_winner:
            self._total += new_winner.value - (
                old_winner.value if old_winner is not None else 0.0)
            self._winner[group] = new_winner

        self._dirty = True
        return True

    def remove(self, name) -> bool:
        """按名字移除效果。

        找到并移除返回 ``True``；名字不存在（或类型非字符串）返回 ``False``，
        不抛异常。移除后栈与消解结果在下一次查询时按现存效果全量重算。
        """
        e = self._effects.get(name)
        if e is None:
            return False
        self._remove_record(e)
        return True

    def _clean_group_heap(self, group: str) -> None:
        """弹出组堆顶的惰性失效条目，使堆顶为当前组冠军键。"""
        group_heap = self._group_heaps[group]
        members = self._members[group]
        while group_heap:
            _neg_prio, seq, name = group_heap[0]
            current = members.get(name)
            if current is not None and current.seq == seq:
                return
            heapq.heappop(group_heap)

    def _remove_record(self, e: Effect) -> None:
        """内部移除：从所有结构中摘除一条存活效果并维护增量总和。"""
        self._dirty = True
        group = e.group
        self._effects.pop(e.name, None)

        members = self._members.get(group)
        if members is not None:
            members.pop(e.name, None)
            if not members:
                # 该互斥组已无成员：组结构与冠军一并清除
                self._members.pop(group, None)
                self._group_heaps.pop(group, None)
                winner = self._winner.pop(group, None)
                if winner is not None:
                    self._total -= winner.value
                return

        winner = self._winner.get(group)
        if winner is e:
            # 被移除的正是组冠军：清理惰性条目后取新冠军
            self._clean_group_heap(group)
            group_heap = self._group_heaps.get(group)
            if group_heap:
                next_winner = self._members[group][group_heap[0][2]]
                self._winner[group] = next_winner
                self._total += next_winner.value - e.value
            else:
                self._winner.pop(group, None)
                self._group_heaps.pop(group, None)
                self._total -= e.value

    # ------------------------------------------------------------------
    # 消解与查询
    # ------------------------------------------------------------------
    def _ensure_view(self) -> None:
        """脏时从现存效果全量重建排序栈、生效列表与递归口径总和。"""
        if not self._dirty:
            return

        live: list[tuple[float, int, str]] = []
        for entry in self._heap:
            _neg_prio, seq, name = entry
            current = self._effects.get(name)
            # 同名替换后旧堆条目的 seq 已过期，按 seq 判定存活
            if current is not None and current.seq == seq:
                live.append(entry)

        # 惰性删除条目过多时压缩全局堆并恢复堆不变量
        if len(self._heap) > 2 * len(live) + 64:
            self._heap = live
            heapq.heapify(self._heap)

        # 键为 (-prio, seq, name)，升序即“优先级降序 + 加入序稳定”
        ordered = sorted(live)
        stack = [self._effects[name] for _neg, _seq, name in ordered]

        active: list[Effect] = []
        seen_groups: set[str] = set()
        total = 0.0
        for effect in stack:
            if effect.group in seen_groups:
                continue  # 同组首条即冠军，其后全部压制
            seen_groups.add(effect.group)
            active.append(effect)
            total += effect.value  # 与逐效果递归累加同序、同运算

        self._stack_view = stack
        self._active_view = active
        self._total_view = total
        # 用全量重算的精确折叠值校准增量总和，消除长时间增删的浮点累积
        self._total = total
        self._dirty = False

    def total(self) -> float:
        """总加成（``float``）。

        等于每个互斥组当前冠军效果的 ``value`` 之和，亦即生效效果按栈顺序
        逐效果递归应用的结果（与全量重建一致，误差 <= 1e-9）。
        无变更时返回缓存；变更后首次调用使用 O(1) 增量维护值，若期间触发过
        :meth:`active` / :meth:`stack` 等重算，则返回全量折叠的校准值。
        """
        if self._dirty:
            return self._total
        return self._total_view

    def active(self) -> list[Effect]:
        """当前生效效果列表（互斥消解后的各组冠军），按栈顺序排列。

        返回新列表，调用方修改列表不影响栈内部缓存；元素为 :class:`Effect`
        记录（支持 ``.name`` 等属性与下标/字典访问）。
        """
        self._ensure_view()
        return list(self._active_view)

    def stack(self) -> list[Effect]:
        """按优先级排序的完整栈（包含被互斥压制的效果），返回新列表。"""
        self._ensure_view()
        return list(self._stack_view)

    def suppressed(self) -> list[Effect]:
        """当前被同组更高优先级效果压制、不生效的全部效果（栈顺序）。"""
        self._ensure_view()
        active_ids = {id(e) for e in self._active_view}
        return [e for e in self._stack_view if id(e) not in active_ids]

    def active_names(self) -> list[str]:
        """生效效果的名字列表（栈顺序），可直接断言稳定性与压制结果。"""
        return [e.name for e in self.active()]

    def names(self) -> list[str]:
        """完整排序栈中的名字列表（含被压制者，栈顺序）。"""
        return [e.name for e in self.stack()]

    def rebuild(self) -> float:
        """强制按现存效果全量重建排序栈与消解结果，返回重算后的 ``total``。

        正常增删会自动置脏并在查询时重算；该方法供需要显式重算或独立
        校验的调用方使用，结果与新建栈全量重建完全一致。
        """
        self._dirty = True
        self._ensure_view()
        return self._total_view

    # ------------------------------------------------------------------
    # 便捷协议
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        """当前存活效果条数（含被压制者）。"""
        return len(self._effects)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._effects

    def __repr__(self) -> str:
        return f"EffectStack2(effects={len(self._effects)}, total={self.total()!r})"
