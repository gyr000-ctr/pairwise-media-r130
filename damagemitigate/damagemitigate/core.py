"""damagemitigate 核心实现（仅使用 Python 标准库）。

减伤链模型
----------
按伤害通道（物理 / 元素 / 真实）各自维护减伤规则：

* 真实伤害穿透全部减伤，且不允许向真实通道注册任何减伤规则；
* 同一来源（source）同一互斥组（group）的多条规则只保留最强一条，
  强度统一按减伤比例 value 比较（add 与 mul 的 value 语义一致，均为减伤比例）；
* 不同互斥组之间：加法规则先求和，乘法规则按 (1-value) 连乘，
  总减伤 = 加法和 + (1 - 加法和) * (1 - 乘法积)；
* 总减伤钳制到 cap，且 0 < cap < 1，因此最终伤害严格大于 0（不会达到 100% 减伤）。

顺序无关性
----------
* 加法求和使用 ``math.fsum``（与加数顺序无关）；
* 乘法因子在相乘前排序，连乘结果与插入顺序无关；
* 互斥组用 dict 按键归并，与插入顺序无关。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "Channel",
    "Rule",
    "DamageMitigate",
    "MitigationError",
    "InvalidChannelError",
    "InvalidCapError",
    "InvalidRuleError",
]

_KIND_ADD = "add"
_KIND_MUL = "mul"
_VALID_KINDS = (_KIND_ADD, _KIND_MUL)


class MitigationError(ValueError):
    """减伤链相关错误的基类（同时是 ValueError，便于统一捕获）。"""


class InvalidChannelError(MitigationError):
    """非法伤害通道（含向真实通道注册减伤规则）。"""


class InvalidCapError(MitigationError):
    """非法减伤上限。"""


class InvalidRuleError(MitigationError):
    """非法减伤规则（类型 / kind / 数值 / 来源 / 互斥组）。"""


class Channel(Enum):
    """伤害通道。"""

    PHYSICAL = "physical"
    ELEMENTAL = "elemental"
    TRUE = "true"


def _is_real_number(x) -> bool:
    # bool 是 int 的子类，显式排除
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _validate_cap(cap) -> float:
    if not _is_real_number(cap):
        raise InvalidCapError(f"cap 必须是数值，得到 {type(cap).__name__}")
    cap = float(cap)
    if math.isnan(cap) or math.isinf(cap):
        raise InvalidCapError("cap 必须是有限数值")
    # 必须严格介于 0 与 1 之间：0 无意义，1 允许达到 100% 减伤
    if not (0.0 < cap < 1.0):
        raise InvalidCapError(f"cap 必须满足 0 < cap < 1，得到 {cap}")
    return cap


def _coerce_channel(channel) -> Channel:
    if isinstance(channel, Channel):
        return channel
    if isinstance(channel, str):
        try:
            return Channel(channel)
        except ValueError:
            raise InvalidChannelError(f"非法伤害通道: {channel!r}") from None
    raise InvalidChannelError(
        f"通道必须是 Channel 或 str，得到 {type(channel).__name__}"
    )


def _validate_text(value, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise InvalidRuleError(f"{field} 必须是非空字符串，得到 {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class Rule:
    """一条减伤规则。

    kind:
        * ``"add"``：加法减伤，value 直接是减伤比例（0~1）；
        * ``"mul"``：乘法减伤，生效因子为 (1 - value)。
    同一 (source, group) 互斥组内按 value（减伤比例）取最强。
    """

    channel: Channel
    source: str
    group: str
    kind: str
    value: float

    @property
    def strength(self) -> float:
        """互斥组内比较强度：减伤比例越大越强。"""
        return self.value


class _Chain:
    """单个通道的减伤规则集合与惰性缓存。"""

    __slots__ = ("cap", "_rules", "_dirty", "_add_sum", "_mul_prod")

    def __init__(self, cap: float) -> None:
        self.cap = cap
        # key: (source, group) -> 当前最强 Rule
        self._rules: dict[tuple[str, str], Rule] = {}
        self._dirty = True
        self._add_sum = 0.0
        self._mul_prod = 1.0

    def add(self, rule: Rule) -> bool:
        key = (rule.source, rule.group)
        incumbent = self._rules.get(key)
        if incumbent is not None and rule.strength <= incumbent.strength:
            # 互斥组只取最强一条：新规则不更强则拒绝
            return False
        self._rules[key] = rule
        self._dirty = True
        return True

    def remove(self, source: str, group: str) -> bool:
        if self._rules.pop((source, group), None) is None:
            return False
        self._dirty = True
        return True

    def reset(self) -> None:
        self._rules.clear()
        self._dirty = True

    def active(self) -> list[Rule]:
        return list(self._rules.values())

    def _ensure_cache(self) -> None:
        if not self._dirty:
            return
        adds = [r.value for r in self._rules.values() if r.kind == _KIND_ADD]
        muls = [1.0 - r.value for r in self._rules.values() if r.kind == _KIND_MUL]
        # fsum 与加数顺序无关；乘法因子排序后连乘，与插入顺序无关
        self._add_sum = math.fsum(adds)
        prod = 1.0
        for factor in sorted(muls):
            prod *= factor
        self._mul_prod = prod
        self._dirty = False

    def mitigation(self) -> float:
        """钳制后的总减伤比例，始终 < cap < 1。"""
        self._ensure_cache()
        raw = self._add_sum + (1.0 - self._add_sum) * (1.0 - self._mul_prod)
        if raw < 0.0:
            raw = 0.0
        return min(raw, self.cap)

    def multiplier(self) -> float:
        """伤害保留比例，严格为正（不可能为 0）。"""
        return 1.0 - self.mitigation()


class DamageMitigate:
    """分通道减伤链。

    用法::

        dm = DamageMitigate(0.9)
        dm.add(0.2, "add", channel="physical", source="armor", group="g1")
        dm.add(0.5, "mul", channel="physical", source="buff", group="g2")
        dm.apply(100.0, channel="physical")
        dm.apply(100.0, channel="true")  # 真实伤害穿透，原样返回
    """

    def __init__(self, cap: float) -> None:
        cap = _validate_cap(cap)
        self._cap = cap
        self._chains: dict[Channel, _Chain] = {
            Channel.PHYSICAL: _Chain(cap),
            Channel.ELEMENTAL: _Chain(cap),
        }

    @property
    def cap(self) -> float:
        return self._cap

    def add(
        self,
        value,
        kind,
        channel=Channel.PHYSICAL,
        source: str = "default",
        group: str = "default",
    ) -> bool:
        """注册一条减伤规则。

        返回 True 表示该规则成为其互斥组中的最强规则；False 表示被同组更强的
        既有规则拒绝。真实通道不可注册，抛出 InvalidChannelError。
        """
        ch = _coerce_channel(channel)
        if ch is Channel.TRUE:
            raise InvalidChannelError("真实伤害穿透全部减伤，不可注册减伤规则")
        if kind not in _VALID_KINDS:
            raise InvalidRuleError(
                f"kind 必须是 {_VALID_KINDS!r}，得到 {kind!r}"
            )
        if not _is_real_number(value):
            raise InvalidRuleError(
                f"value 必须是数值，得到 {type(value).__name__}"
            )
        value = float(value)
        if math.isnan(value) or math.isinf(value):
            raise InvalidRuleError("value 必须是有限数值")
        if not (0.0 <= value <= 1.0):
            raise InvalidRuleError(f"value 必须满足 0 <= value <= 1，得到 {value}")
        source = _validate_text(source, "source")
        group = _validate_text(group, "group")
        return self._chains[ch].add(Rule(ch, source, group, kind, value))

    def apply(self, dmg, channel=Channel.PHYSICAL) -> float:
        """结算伤害。真实通道（或非法通道以外的任何规则）均不影响真实伤害。"""
        ch = _coerce_channel(channel)
        if not _is_real_number(dmg):
            raise InvalidRuleError(
                f"dmg 必须是数值，得到 {type(dmg).__name__}"
            )
        dmg = float(dmg)
        if math.isnan(dmg) or math.isinf(dmg):
            raise InvalidRuleError("dmg 必须是有限数值")
        if ch is Channel.TRUE:
            return dmg
        return dmg * self._chains[ch].multiplier()

    def total(self, channel=Channel.PHYSICAL) -> float:
        """指定通道钳制后的总减伤比例。真实通道恒为 0.0。"""
        ch = _coerce_channel(channel)
        if ch is Channel.TRUE:
            return 0.0
        return self._chains[ch].mitigation()

    def multiplier(self, channel=Channel.PHYSICAL) -> float:
        """指定通道的伤害保留比例。真实通道恒为 1.0。"""
        ch = _coerce_channel(channel)
        if ch is Channel.TRUE:
            return 1.0
        return self._chains[ch].multiplier()

    def rules(self, channel=Channel.PHYSICAL) -> list[Rule]:
        """指定通道当前生效（互斥后）的规则列表。"""
        ch = _coerce_channel(channel)
        if ch is Channel.TRUE:
            return []
        return self._chains[ch].active()

    def remove(
        self, source: str, group: str = "default", channel=Channel.PHYSICAL
    ) -> bool:
        """移除指定互斥组的规则；不存在返回 False。"""
        ch = _coerce_channel(channel)
        if ch is Channel.TRUE:
            return False
        source = _validate_text(source, "source")
        group = _validate_text(group, "group")
        return self._chains[ch].remove(source, group)

    def reset(self) -> None:
        """清空全部通道的规则。"""
        for chain in self._chains.values():
            chain.reset()
