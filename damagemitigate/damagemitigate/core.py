"""damagemitigate 核心 API（初始未实现，仅标准库）。"""


class DamageMitigate:
    def __init__(self, cap):
        """构造"""
        raise NotImplementedError

    def add(self, value, kind):
        """加减伤"""
        raise NotImplementedError

    def apply(self, dmg):
        """结算"""
        raise NotImplementedError
