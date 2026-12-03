"""guardmeter 核心 API（初始未实现，仅标准库）。"""


class GuardMeter:
    def __init__(self, stamina, arc, poise):
        """构造"""
        raise NotImplementedError

    def block(self, dirn, dmg):
        """格挡"""
        raise NotImplementedError

    def tick(self, dt):
        """推进"""
        raise NotImplementedError
