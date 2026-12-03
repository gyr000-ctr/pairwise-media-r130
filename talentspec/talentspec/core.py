"""talentspec 核心 API（初始未实现，仅标准库）。"""


class TalentSpec:
    def __init__(self, nodes, prereq):
        """构造"""
        raise NotImplementedError

    def allocate(self, points):
        """分配"""
        raise NotImplementedError

    def reset(self):
        """重置"""
        raise NotImplementedError
