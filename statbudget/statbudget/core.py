"""statbudget 核心 API（初始未实现，仅标准库）。"""


class StatBudget:
    def __init__(self, budget, curve):
        """构造"""
        raise NotImplementedError

    def allocate(self):
        """分配"""
        raise NotImplementedError

    def cost(self, i, n):
        """费用"""
        raise NotImplementedError
