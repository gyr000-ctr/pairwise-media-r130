"""talentspec 包：树形天赋依赖、点数预算优化、重置与专精切换。

实现仅使用 Python 标准库，核心见 :mod:`talentspec.core`。
"""

from .core import (
    BadPointsError,
    BadPrerequisiteError,
    DuplicateError,
    DuplicateTalentError,
    InvalidNodeError,
    InvalidPointsError,
    InvalidPrerequisiteError,
    NodeError,
    PointsError,
    PrerequisiteError,
    TalentSpec,
    TalentSpecError,
)

__all__ = [
    "TalentSpec",
    "TalentSpecError",
    "InvalidPointsError",
    "InvalidPrerequisiteError",
    "InvalidNodeError",
    "DuplicateTalentError",
    "PointsError",
    "BadPointsError",
    "PrerequisiteError",
    "BadPrerequisiteError",
    "NodeError",
    "DuplicateError",
]

__version__ = "1.0.0"
