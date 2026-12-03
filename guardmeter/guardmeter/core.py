"""guardmeter 核心 API（仅使用 Python 标准库）。

方向格挡 + 耐力消耗 + 破防累积的格挡计量模型。

语义总览
--------
- 格挡朝向 ``facing`` 与攻击方向 ``dirn`` 均为弧度角（同一坐标系）。
  有效格挡角是两者的最短圆周角距离 ``angle ∈ [0, π]``，当且仅当
  ``angle <= arc``（``arc`` 为格挡锥的半角阈值，弧度）时方向合格。
- 一次 :meth:`GuardMeter.block` 的结算顺序：

  1. 校验朝向与伤害（非法输入抛 :class:`GuardMeterError` 子类）；
  2. 方向不合格 -> 格挡失败（``reason="out_of_arc"``）：不消耗耐力、
     不累积削韧，承受**全额伤害**；
  3. 处于破防僵直 -> 格挡失败（``reason="guard_broken"``），全额伤害；
  4. 当前耐力不足以支付本次耐力消耗 -> 格挡失败
     （``reason="insufficient_stamina"``）：不扣耐力、不累积削韧，
     转为**全额伤害**；
  5. 方向与耐力均合格 -> **有效格挡**：按伤害同时扣除耐力
     （``stamina_cost = dmg * stamina_cost_rate``）并累积削韧
     （``poise_gain = dmg * poise_gain_rate``），本次伤害被完全格挡
     （``damage_taken == 0``）；
  6. 削韧累积达到上限 ``poise`` -> 触发破防：记录 :class:`BreakEvent`、
     置 ``broken() is True``、**强制清空耐力为 0**、削韧累积放电清零。

- :meth:`GuardMeter.tick` 推进模拟时间：经过恢复延迟后按速率恢复耐力
  （上限钳制）；破防后耐力回满即解除破防态。削韧默认不随时间衰减，
  因此连续格挡（无 tick）时 ``poise()`` 单调不减；``poise_total()``
  记录终身削韧输入，任何情况下都单调不减。

所有数值查询返回 ``float``，``broken()`` 返回 ``bool``，``block`` 返回
可直接序列化/检查的 ``dict`` 结算报告。
"""

import math

__all__ = [
    "GuardMeter",
    "BreakEvent",
    "GuardMeterError",
    "InvalidDirectionError",
    "InvalidStaminaError",
    "InvalidArcError",
    "InvalidPoiseError",
    "InvalidDamageError",
]

PI = math.pi
TWO_PI = 2.0 * PI

#: 默认耐力消耗系数：每次有效格挡消耗 ``dmg * 0.1`` 耐力。
DEFAULT_STAMINA_COST_RATE = 0.1
#: 默认削韧累积系数：每次有效格挡累积 ``dmg * 0.1`` 削韧。
DEFAULT_POISE_GAIN_RATE = 0.1
#: 默认耐力恢复速率（耐力 / 秒）。
DEFAULT_STAMINA_REGEN_RATE = 20.0
#: 末次格挡行动后，耐力恢复开始前的延迟（秒）。
DEFAULT_REGEN_DELAY = 0.5
#: 默认削韧衰减速率（削韧 / 秒）；0 表示不衰减。
DEFAULT_POISE_RECOVER_RATE = 0.0
#: 末次有效格挡后，削韧衰减开始前的延迟（秒）。
DEFAULT_POISE_DELAY = 1.0


class GuardMeterError(ValueError):
    """guardmeter 所有非法参数错误的基类。

    本身继承 :class:`ValueError`，因此旧式 ``except ValueError`` 与
    pytest 的 ``pytest.raises(ValueError)`` 都能捕获。
    """


class InvalidDirectionError(GuardMeterError):
    """非法攻击朝向 / 格挡朝向：非数值或非有限弧度角。

    与 :class:`InvalidStaminaError` 互不隶属，调用方可分别捕获，
    满足“非法朝向与非法耐力上限可区分报错”。
    """


class InvalidStaminaError(GuardMeterError):
    """非法耐力上限：必须是有限正数。"""


class InvalidArcError(GuardMeterError):
    """非法格挡弧角 ``arc``：必须是有限正数（弧度）。"""


class InvalidPoiseError(GuardMeterError):
    """非法削韧上限 ``poise``：必须是有限正数。"""


class InvalidDamageError(GuardMeterError):
    """非法伤害值：必须是有限非负数。"""


def _finite_number(value, name, error_cls):
    """校验 ``value`` 为有限数值并归一为 ``float``，否则抛 ``error_cls``。"""
    if not isinstance(value, (int, float)):
        raise error_cls(
            f"{name} must be a finite number, got {value!r} "
            f"({type(value).__name__})"
        )
    result = float(value)
    if not math.isfinite(result):
        raise error_cls(f"{name} must be finite, got {value!r}")
    return result


def shortest_angle(a, b):
    """返回弧度角 ``a`` 与 ``b`` 的最短圆周角距离，结果恒在 ``[0, π]``。"""
    delta = (a - b + PI) % TWO_PI - PI
    return abs(delta)


class BreakEvent:
    """一次破防事件的不可变报告。

    属性
    ----
    seq: 破防序号（从 1 开始，全局递增）。
    time: 破防发生时的模拟时间（秒）。
    dirn / facing: 触发本次破防的攻击方向与当时格挡朝向。
    accumulated: 触发瞬间的削韧累积值（可能含溢出）。
    threshold: 削韧上限。
    overflow: 溢出量 = ``accumulated - threshold``（>= 0）。
    """

    __slots__ = ("seq", "time", "dirn", "facing", "accumulated",
                 "threshold", "overflow")

    def __init__(self, seq, time, dirn, facing, accumulated, threshold, overflow):
        self.seq = seq
        self.time = time
        self.dirn = dirn
        self.facing = facing
        self.accumulated = accumulated
        self.threshold = threshold
        self.overflow = overflow

    def __repr__(self):
        return (
            "BreakEvent("
            f"seq={self.seq!r}, time={self.time!r}, dirn={self.dirn!r}, "
            f"facing={self.facing!r}, accumulated={self.accumulated!r}, "
            f"threshold={self.threshold!r}, overflow={self.overflow!r})"
        )

    def __eq__(self, other):
        if not isinstance(other, BreakEvent):
            return NotImplemented
        return (
            self.seq == other.seq
            and self.time == other.time
            and self.dirn == other.dirn
            and self.facing == other.facing
            and self.accumulated == other.accumulated
            and self.threshold == other.threshold
            and self.overflow == other.overflow
        )

    def __hash__(self):
        return hash((self.seq, self.time))


class GuardMeter:
    """方向格挡计量器：方向判定 + 耐力消耗 + 削韧累积 / 破防。

    兼容历史三参构造 ``GuardMeter(stamina, arc, poise)``：

    - ``stamina``：耐力上限（初始耐力等于上限），必须为有限正数；
    - ``arc``：有效格挡半角（弧度），攻击方向与格挡朝向的最短角距离
      不超过它即方向合格，必须为有限正数；
    - ``poise``：削韧上限，累积达到它即破防，必须为有限正数。

    可选第四参 ``facing`` 为初始格挡朝向（弧度，默认 ``0.0``，即沿
    +x 方向）；其余关键字参数用于调整消耗 / 恢复系数。
    """

    __slots__ = (
        "_stamina_max", "_stamina", "_arc", "_poise_max", "_facing",
        "_cost_rate", "_gain_rate", "_regen_rate", "_regen_delay",
        "_poise_recover_rate", "_poise_delay",
        "_now", "_last_action", "_last_success",
        "_poise", "_poise_applied", "_broken", "_breaks",
        "_blocks", "_valid_blocks",
        "_fail_angle", "_fail_stamina", "_fail_broken",
        "_damage_in", "_damage_taken", "_damage_blocked",
        "_stamina_spent", "_stamina_regained",
        "_events", "_last_event",
    )

    def __init__(
        self,
        stamina,
        arc,
        poise,
        facing=0.0,
        *,
        stamina_cost_rate=DEFAULT_STAMINA_COST_RATE,
        poise_gain_rate=DEFAULT_POISE_GAIN_RATE,
        stamina_regen=DEFAULT_STAMINA_REGEN_RATE,
        regen_delay=DEFAULT_REGEN_DELAY,
        poise_recover=DEFAULT_POISE_RECOVER_RATE,
        poise_delay=DEFAULT_POISE_DELAY,
    ):
        # ---- 构造参数校验：非法耐力上限与非法朝向走不同异常类型 ----
        stamina_max = _finite_number(stamina, "stamina", InvalidStaminaError)
        if stamina_max <= 0.0:
            raise InvalidStaminaError(
                f"stamina cap must be > 0, got {stamina!r}"
            )

        arc_value = _finite_number(arc, "arc", InvalidArcError)
        if arc_value <= 0.0:
            raise InvalidArcError(f"arc must be > 0 (radians), got {arc!r}")

        poise_max = _finite_number(poise, "poise", InvalidPoiseError)
        if poise_max <= 0.0:
            raise InvalidPoiseError(f"poise cap must be > 0, got {poise!r}")

        facing_value = _finite_number(facing, "facing", InvalidDirectionError)

        cost_rate = _finite_number(
            stamina_cost_rate, "stamina_cost_rate", GuardMeterError
        )
        gain_rate = _finite_number(
            poise_gain_rate, "poise_gain_rate", GuardMeterError
        )
        regen_rate = _finite_number(
            stamina_regen, "stamina_regen", GuardMeterError
        )
        regen_delay_value = _finite_number(
            regen_delay, "regen_delay", GuardMeterError
        )
        poise_recover_rate = _finite_number(
            poise_recover, "poise_recover", GuardMeterError
        )
        poise_delay_value = _finite_number(
            poise_delay, "poise_delay", GuardMeterError
        )
        for name, value in (
            ("stamina_cost_rate", cost_rate),
            ("poise_gain_rate", gain_rate),
            ("stamina_regen", regen_rate),
            ("regen_delay", regen_delay_value),
            ("poise_recover", poise_recover_rate),
            ("poise_delay", poise_delay_value),
        ):
            if value < 0.0:
                raise GuardMeterError(f"{name} must be >= 0, got {value!r}")

        # ---- 静态配置 ----
        self._stamina_max = stamina_max
        self._arc = arc_value
        self._poise_max = poise_max
        self._facing = facing_value
        self._cost_rate = cost_rate
        self._gain_rate = gain_rate
        self._regen_rate = regen_rate
        self._regen_delay = regen_delay_value
        self._poise_recover_rate = poise_recover_rate
        self._poise_delay = poise_delay_value

        # ---- 运行时状态 ----
        self._stamina = stamina_max
        self._poise = 0.0          # 当前削韧累积（破防时放电清零）
        self._poise_applied = 0.0  # 终身削韧输入合计（单调不减）
        self._broken = False
        self._breaks = 0
        self._now = 0.0
        self._last_action = -math.inf
        self._last_success = -math.inf

        # ---- 计数 / 计量 ----
        self._blocks = 0
        self._valid_blocks = 0
        self._fail_angle = 0
        self._fail_stamina = 0
        self._fail_broken = 0
        self._damage_in = 0.0
        self._damage_taken = 0.0
        self._damage_blocked = 0.0
        self._stamina_spent = 0.0
        self._stamina_regained = 0.0

        self._events = []
        self._last_event = None

    # ------------------------------------------------------------------ #
    # 核心动作
    # ------------------------------------------------------------------ #

    def block(self, dirn, dmg, facing=None):
        """对一次攻击执行格挡结算，返回结算报告 dict。

        参数
        ----
        dirn: 攻击方向角（弧度，任意有限实数；内部按圆周归一化）。
        dmg: 攻击伤害（有限非负数）。
        facing: 可选的本次格挡朝向覆盖（弧度）；不给定则用构造时 /
            :meth:`set_facing` 设置的当前朝向，且不修改持久朝向。

        返回 dict 的关键键：

        - ``blocked`` / ``success``：是否为**有效格挡**；
        - ``reason``：``"blocked"`` / ``"guard_break"`` /
          ``"out_of_arc"`` / ``"insufficient_stamina"`` /
          ``"guard_broken"``；
        - ``angle``：按攻击方向与格挡朝向算出的有效格挡角（最短角距离）；
        - ``stamina_cost`` / ``stamina_before`` / ``stamina_after``；
        - ``poise_gain`` / ``poise_before`` / ``poise_after``；
        - ``damage`` / ``damage_taken`` / ``damage_blocked``；
        - ``broken``：结算后是否处于破防态；``break_triggered``：本次是否
          恰好触发破防；``overflow``：破防溢出量；``event``：
          :class:`BreakEvent` 或 ``None``。
        """
        direction = _finite_number(dirn, "dirn", InvalidDirectionError)
        damage = _finite_number(dmg, "dmg", InvalidDamageError)
        if damage < 0.0:
            raise InvalidDamageError(f"dmg must be >= 0, got {dmg!r}")

        if facing is None:
            guard_facing = self._facing
        else:
            guard_facing = _finite_number(
                facing, "facing", InvalidDirectionError
            )

        angle = shortest_angle(direction, guard_facing)
        direction_norm = direction % TWO_PI
        now = self._now

        self._blocks += 1
        self._last_action = now
        self._damage_in += damage

        report = {
            "blocked": False,
            "success": False,
            "reason": None,
            "angle": angle,
            "effective_angle": angle,
            "arc": self._arc,
            "facing": guard_facing,
            "direction": direction_norm,
            "damage": damage,
            "stamina_cost": 0.0,
            "stamina_before": float(self._stamina),
            "stamina_after": float(self._stamina),
            "poise_gain": 0.0,
            "poise_before": float(self._poise),
            "poise_after": float(self._poise),
            "damage_taken": damage,
            "damage_blocked": 0.0,
            "broken": bool(self._broken),
            "break_triggered": False,
            "overflow": 0.0,
            "event": None,
        }

        # 1) 方向判定：有效格挡角超出格挡锥 -> 格挡失败，全额伤害，
        #    且不产生任何耐力 / 削韧变化。
        if angle > self._arc:
            self._fail_angle += 1
            self._damage_taken += damage
            report["reason"] = "out_of_arc"
            return report

        # 2) 破防僵直中无法组织格挡 -> 失败，全额伤害。
        if self._broken:
            self._fail_broken += 1
            self._damage_taken += damage
            report["reason"] = "guard_broken"
            return report

        cost = damage * self._cost_rate
        gain = damage * self._gain_rate
        stamina_before = self._stamina
        poise_before = self._poise

        # 3) 耐力不足：格挡必须失败并转为全额伤害；
        #    不扣耐力、不累积削韧（失败格挡不是有效格挡）。
        if self._stamina < cost:
            self._fail_stamina += 1
            self._damage_taken += damage
            report["reason"] = "insufficient_stamina"
            report["stamina_cost"] = cost
            report["stamina_before"] = float(stamina_before)
            report["stamina_after"] = float(stamina_before)
            report["poise_before"] = float(poise_before)
            report["poise_after"] = float(poise_before)
            return report

        # 4) 有效格挡：同时消耗耐力、累积削韧；伤害被完全格挡。
        self._valid_blocks += 1
        self._stamina = stamina_before - cost
        if self._stamina < 0.0:  # 浮点兜底（上面已保证 stamina >= cost）
            self._stamina = 0.0
        self._stamina_spent += cost

        self._poise = poise_before + gain
        self._poise_applied += gain
        self._last_success = now
        self._damage_blocked += damage

        report["blocked"] = True
        report["success"] = True
        report["reason"] = "blocked"
        report["stamina_cost"] = cost
        report["stamina_before"] = float(stamina_before)
        report["stamina_after"] = float(self._stamina)
        report["poise_gain"] = gain
        report["poise_before"] = float(poise_before)
        report["poise_after"] = float(self._poise)
        report["damage_taken"] = 0.0
        report["damage_blocked"] = damage

        # 5) 削韧达到上限 -> 破防：报告事件、清空耐力、放电削韧。
        if self._poise >= self._poise_max:
            overflow = self._poise - self._poise_max
            self._breaks += 1
            self._broken = True
            event = BreakEvent(
                seq=self._breaks,
                time=now,
                dirn=direction,
                facing=guard_facing,
                accumulated=self._poise,
                threshold=self._poise_max,
                overflow=overflow,
            )
            self._events.append(event)
            self._last_event = event

            self._poise = 0.0
            self._stamina = 0.0  # 题面硬性要求：破防必须清空耐力

            report["reason"] = "guard_break"
            report["broken"] = True
            report["break_triggered"] = True
            report["overflow"] = float(overflow)
            report["event"] = event
            report["poise_after"] = 0.0
            report["stamina_after"] = 0.0

        return report

    def tick(self, dt):
        """推进模拟时间 ``dt`` 秒并结算耐力恢复 / 削韧衰减。

        ``dt`` 必须是有限非负数。恢复 / 衰减均遵守各自的延迟窗口，
        且恢复量钳制在上限内。破防态在耐力回满时自动解除。
        """
        delta = _finite_number(dt, "dt", GuardMeterError)
        if delta < 0.0:
            raise GuardMeterError(f"dt must be >= 0, got {dt!r}")

        t0 = self._now
        t1 = t0 + delta
        self._now = t1

        # ---- 耐力恢复（末次行动 + delay 之后按速率恢复，钳制上限）----
        stamina = self._stamina
        if stamina < self._stamina_max and self._regen_rate > 0.0:
            start = self._last_action + self._regen_delay
            window_start = t0 if t0 > start else start
            if window_start < t1:
                amount = (t1 - window_start) * self._regen_rate
                needed = self._stamina_max - stamina
                if amount >= needed:
                    amount = needed
                    self._stamina = self._stamina_max
                else:
                    self._stamina = stamina + amount
                self._stamina_regained += amount

        # 破防后耐力回满 -> 恢复格挡姿态（解除破防态）。
        if self._broken and self._stamina >= self._stamina_max:
            self._broken = False

        # ---- 削韧衰减（默认速率 0，即不衰减）----
        poise = self._poise
        if poise > 0.0 and self._poise_recover_rate > 0.0:
            start = self._last_success + self._poise_delay
            window_start = t0 if t0 > start else start
            if window_start < t1:
                amount = (t1 - window_start) * self._poise_recover_rate
                if amount >= poise:
                    self._poise = 0.0
                    amount = poise
                else:
                    self._poise = poise - amount
                # 衰减不影响 _poise_applied（它是终身输入合计）。

        return None

    # ------------------------------------------------------------------ #
    # 查询 API（历史测试约定的三个无参方法必须保持）
    # ------------------------------------------------------------------ #

    def stamina(self):
        """当前耐力值，``float``（破防时为 ``0.0``）。"""
        return float(self._stamina)

    def poise(self):
        """当前削韧累积值，``float``。

        连续有效格挡且未破防时逐次单调不减；破防瞬间放电清零。
        """
        return float(self._poise)

    def broken(self):
        """是否处于破防态，``bool``。

        某次格挡使削韧达到上限后为 ``True``，直到 :meth:`tick` 把耐力
        恢复至上限后解除。
        """
        return bool(self._broken)

    def stamina_max(self):
        """耐力上限。"""
        return float(self._stamina_max)

    def poise_max(self):
        """削韧上限。"""
        return float(self._poise_max)

    def poise_total(self):
        """终身累积削韧输入合计（不因破防清零、不因衰减减少，单调不减）。"""
        return float(self._poise_applied)

    def facing(self):
        """当前格挡朝向（弧度）。"""
        return float(self._facing)

    def arc(self):
        """当前有效格挡半角（弧度）。"""
        return float(self._arc)

    def breaks(self):
        """累计破防次数，``int``。"""
        return int(self._breaks)

    def blocks(self):
        """累计格挡尝试次数（含失败），``int``。"""
        return int(self._blocks)

    def effective_angle(self, dirn, facing=None):
        """计算 ``dirn`` 与（给定或当前）格挡朝向的有效格挡角。"""
        direction = _finite_number(dirn, "dirn", InvalidDirectionError)
        guard_facing = (
            self._facing
            if facing is None
            else _finite_number(facing, "facing", InvalidDirectionError)
        )
        return shortest_angle(direction, guard_facing)

    def set_facing(self, angle):
        """设置持久格挡朝向（弧度），返回新朝向。"""
        self._facing = _finite_number(angle, "facing", InvalidDirectionError)
        return float(self._facing)

    def events(self):
        """破防事件列表的副本（按触发顺序）。"""
        return list(self._events)

    def last_break(self):
        """最近一次 :class:`BreakEvent`，从未破防时为 ``None``。"""
        return self._last_event

    def stats(self):
        """计量快照（状态 + 计数 + 守恒相关累加器）。"""
        return {
            "now": float(self._now),
            "facing": float(self._facing),
            "arc": float(self._arc),
            "stamina": float(self._stamina),
            "stamina_max": float(self._stamina_max),
            "stamina_ratio": (
                self._stamina / self._stamina_max
                if self._stamina_max > 0.0
                else 0.0
            ),
            "poise": float(self._poise),
            "poise_max": float(self._poise_max),
            "poise_total": float(self._poise_applied),
            "broken": bool(self._broken),
            "breaks": int(self._breaks),
            "blocks": int(self._blocks),
            "valid_blocks": int(self._valid_blocks),
            "fail_out_of_arc": int(self._fail_angle),
            "fail_insufficient_stamina": int(self._fail_stamina),
            "fail_guard_broken": int(self._fail_broken),
            "damage_in": float(self._damage_in),
            "damage_taken": float(self._damage_taken),
            "damage_blocked": float(self._damage_blocked),
            "stamina_spent": float(self._stamina_spent),
            "stamina_regained": float(self._stamina_regained),
        }
