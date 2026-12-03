"""statbudget 包：属性预算（费用曲线 + 边际递减 + 整数分配）。"""

from .core import (  # noqa: F401
    StatBudget,
    StatBudgetError,
    InvalidBudgetError,
    InvalidCurveError,
    InvalidStatError,
    InvalidPointError,
    BudgetError,
    CurveError,
    BadBudgetError,
    BadCurveError,
    UnknownStatError,
    normalize_budget,
    normalize_curve,
)

__all__ = [
    "StatBudget",
    "StatBudgetError",
    "InvalidBudgetError",
    "InvalidCurveError",
    "InvalidStatError",
    "InvalidPointError",
    "BudgetError",
    "CurveError",
    "BadBudgetError",
    "BadCurveError",
    "UnknownStatError",
    "normalize_budget",
    "normalize_curve",
]
