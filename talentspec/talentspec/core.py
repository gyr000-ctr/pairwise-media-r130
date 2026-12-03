"""talentspec —— 天赋专精：树形依赖 + 点数预算 + 重置/专精切换。

仅依赖 Python 标准库。

依赖方向约定
------------
``prereq`` 中的每条边是 ``(prerequisite, node)``，即第一个元素是第二个元素
的前置（父节点）。例如 ``[('a', 'b')]`` 表示点亮 ``b`` 之前必须先点亮 ``a``。
整组边必须构成一片森林（每个节点至多一个父节点、无环、端点均存在），
孤立节点就是根节点。

节点表 ``nodes``
----------------
最常见的形式是 ``{node_id: value}``，每个节点默认消耗 1 点、价值为 ``value``。
也可以把值写成映射以声明费用与专精归属::

    {
        "g1": {"value": 5.0, "common": True},          # 通用节点
        "f1": {"value": 10, "cost": 1, "spec": "fire"},
    }

或者写成 ``(value, tag)`` / ``(value, cost, tag)``，其中 ``tag`` 为
``"common"``（通用节点）或专精名。也可以通过构造参数 ``common=[...]`` 与
``specs={"fire": [...], "ice": [...]}`` 显式声明。

主要 API
--------
``TalentSpec(nodes, prereq, common=(), specs=None)``
    构造并校验树形依赖，非法输入抛出可区分的异常。
``allocate(points) -> list``
    在 ``points`` 点数预算内求解最优/近优方案，应用为当前点亮状态，
    并返回按规范顺序排列的节点 id 列表（每次返回新列表）。
    预算 ``<= 12`` 时使用树形背包 DP 求精确最优（与背包 DP 最优价值差为 0）；
    更大预算使用“贪心 + 交换”局部优化。
``value(selection=None) -> float``
    计算一组节点的总价值；不传参时计算当前已点亮节点。
``spent() -> int``
    当前已花费点数。
``prereq_ok(selection=None) -> bool``
    当前状态（或给定集合）是否满足全部树形前置。
``reset() -> TalentSpec``
    回滚全部已花点数与点亮/前置状态（清空）。
``light(node)`` / ``unlight(node)``
    单节点点亮（重复点亮/前置未满足分别报错）与级联取消。
``switch_spec(name) -> list``
    切换专精：保留通用节点（以及新专精内已点亮的节点），
    移除不属于新专精可达范围的节点及其后继。
``greedy_solve(points)`` / ``dp_solve(points)``
    分别返回贪心+交换方案与精确树形 DP 方案（纯求解，不改状态）。

异常（均为 ``ValueError`` 子类，可分别捕获）
-------------------------------------------
``InvalidPointsError``       非法点数（负数、非整数等）
``InvalidPrerequisiteError`` 非法前置（未知端点、自环、环、多父节点）
``InvalidNodeError``         节点表为空/畸形、引用未知节点
``DuplicateTalentError``     同一节点重复点亮
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Iterable

__all__ = [
    "TalentSpec",
    "TalentSpecError",
    "InvalidPointsError",
    "InvalidPrerequisiteError",
    "InvalidNodeError",
    "DuplicateTalentError",
    # 常见别名，便于按不同命名习惯捕获
    "PointsError",
    "BadPointsError",
    "PrerequisiteError",
    "BadPrerequisiteError",
    "NodeError",
    "DuplicateError",
]

#: 点数不超过该阈值时走精确树形背包 DP，保证与 DP 最优完全一致。
DP_BUDGET_LIMIT = 12

#: 交换优化的最大轮数（每轮至少有一次严格增值的移动）。
_MAX_SWAP_ROUNDS = 256

_NEG_INF = float("-inf")

_COMMON_TAGS = frozenset({"common", "common_node", "general", "universal", "通用", "通用节点"})


class TalentSpecError(ValueError):
    """TalentSpec 所有可预期错误的基类（同时是 ``ValueError``）。"""


class InvalidPointsError(TalentSpecError):
    """点数预算非法：负数、非数值或无法解释为整数点数。"""


class InvalidPrerequisiteError(TalentSpecError):
    """前置关系非法：端点未知、自环、依赖成环或节点存在多个前置父节点。"""


class InvalidNodeError(TalentSpecError):
    """节点表为空/结构非法，或引用了不存在的节点。"""


class DuplicateTalentError(TalentSpecError):
    """同一节点被重复点亮。"""


# 异常别名（与主类是同一个类型，``except PointsError`` 等价于捕获
# ``InvalidPointsError``，且二者都仍是 ``ValueError``）。
PointsError = InvalidPointsError
BadPointsError = InvalidPointsError
PrerequisiteError = InvalidPrerequisiteError
BadPrerequisiteError = InvalidPrerequisiteError
NodeError = InvalidNodeError
DuplicateError = DuplicateTalentError


def _canonical_sort_keys(keys: Iterable[Any]) -> list[Any]:
    """对节点 id 做确定性排序；混合类型时按类型名再按字符串值排序。"""
    return sorted(keys, key=lambda k: (type(k).__name__, str(k)))


def _coerce_point_budget(points: Any) -> int:
    """把入参规整为非负整数点数，否则抛 :class:`InvalidPointsError`。"""
    if isinstance(points, bool):
        value = int(points)
    elif isinstance(points, int):
        value = points
    elif isinstance(points, float) and points.is_integer():
        value = int(points)
    else:
        raise InvalidPointsError(f"点数必须是非负整数，收到: {points!r}")
    if value < 0:
        raise InvalidPointsError(f"点数不能为负数，收到: {points!r}")
    return value


def _parse_node_spec(raw: Any, node_id: Any) -> tuple[float, int, bool, str | None]:
    """把节点值描述解析为 ``(value, cost, is_common, spec_name)``。"""
    common = False
    spec: str | None = None

    if isinstance(raw, Mapping):
        if "value" not in raw:
            raise InvalidNodeError(f"节点 {node_id!r} 的映射缺少 'value' 字段: {raw!r}")
        value = raw["value"]
        cost = raw.get("cost", 1)
        common = bool(raw.get("common", False))
        tag = raw.get("spec", raw.get("specialization", raw.get("group", None)))
        if tag is not None:
            spec = str(tag)
    elif isinstance(raw, (tuple, list)):
        if not raw:
            raise InvalidNodeError(f"节点 {node_id!r} 的值描述为空")
        value = raw[0]
        if len(raw) >= 2 and isinstance(raw[1], str):
            tag = raw[1]
            if tag in _COMMON_TAGS:
                common = True
            else:
                spec = tag
            cost = raw[2] if len(raw) >= 3 else 1
        else:
            cost = raw[1] if len(raw) >= 2 else 1
    else:
        value = raw
        cost = 1

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidNodeError(f"节点 {node_id!r} 的价值必须是数值，收到: {value!r}")
    if isinstance(cost, bool):
        cost = int(cost)
    if not isinstance(cost, int) or cost < 1:
        raise InvalidNodeError(f"节点 {node_id!r} 的费用必须是 >=1 的整数，收到: {cost!r}")

    if spec is not None and spec in _COMMON_TAGS:
        common = True
        spec = None
    return float(value), int(cost), common, spec


class TalentSpec:
    """树形天赋专精求解器与状态容器。

    参数见模块文档。构造时立即完成树形依赖校验，非法输入抛
    :class:`TalentSpecError` 的具体子类。
    """

    def __init__(
        self,
        nodes: Any,
        prereq: Iterable[tuple[Any, Any]] | None = None,
        *,
        common: Iterable[Any] | None = None,
        specs: Mapping[str, Iterable[Any]] | None = None,
        specializations: Mapping[str, Iterable[Any]] | None = None,
    ) -> None:
        # ---- 1. 解析节点表 -------------------------------------------------
        node_items = self._normalise_nodes(nodes)
        if not node_items:
            raise InvalidNodeError("节点表不能为空（至少需要一个天赋节点）")

        self._ids: list[Any] = _canonical_sort_keys(node_items.keys())
        self._index: dict[Any, int] = {uid: i for i, uid in enumerate(self._ids)}
        n = len(self._ids)
        self._n = n

        self._value_of: dict[Any, float] = {}
        self._cost_of: dict[Any, int] = {}
        self._common: set[Any] = set()
        self._spec_of_node: dict[Any, str] = {}
        self._spec_members: dict[str, set[Any]] = {}

        extra_common = set(common or ())
        spec_decl = dict(specs or {})
        if specializations:
            for name, members in specializations.items():
                spec_decl.setdefault(name, members)

        for uid in self._ids:
            value, cost, is_common, tag_spec = _parse_node_spec(node_items[uid], uid)
            self._value_of[uid] = value
            self._cost_of[uid] = cost
            if is_common or uid in extra_common:
                self._common.add(uid)
            if tag_spec is not None:
                self._spec_of_node[uid] = tag_spec
                self._spec_members.setdefault(tag_spec, set()).add(uid)

        for uid in extra_common:
            if uid not in self._index:
                raise InvalidNodeError(f"通用节点列表引用了未知节点: {uid!r}")
            self._common.add(uid)

        for name, members in spec_decl.items():
            name = str(name)
            bucket = self._spec_members.setdefault(name, set())
            for uid in members:
                if uid not in self._index:
                    raise InvalidNodeError(f"专精 {name!r} 引用了未知节点: {uid!r}")
                if uid in self._spec_of_node and self._spec_of_node[uid] != name:
                    raise InvalidNodeError(
                        f"节点 {uid!r} 同时归属多个专精: "
                        f"{self._spec_of_node[uid]!r} 与 {name!r}"
                    )
                self._spec_of_node[uid] = name
                bucket.add(uid)

        self._spec_names: tuple[str, ...] = tuple(sorted(self._spec_members))

        # ---- 2. 构建树形前置（parent / children） --------------------------
        self._parent_of: dict[Any, Any | None] = {uid: None for uid in self._ids}
        self._children_of: dict[Any, list[Any]] = {uid: [] for uid in self._ids}
        seen_edges: set[tuple[Any, Any]] = set()

        for edge in prereq or ():
            pre, post = self._unpack_edge(edge)
            if pre not in self._index or post not in self._index:
                raise InvalidPrerequisiteError(
                    f"前置关系 {edge!r} 引用了节点表中不存在的节点"
                    f"（边方向为 前置 -> 后继）"
                )
            if pre == post:
                raise InvalidPrerequisiteError(f"前置关系不能自环: {edge!r}")
            if (pre, post) in seen_edges:
                continue
            seen_edges.add((pre, post))

            existing = self._parent_of[post]
            if existing is not None and existing != pre:
                raise InvalidPrerequisiteError(
                    f"节点 {post!r} 有多个前置父节点（{existing!r} 与 {pre!r}），"
                    "树形依赖要求每个节点至多一个父节点"
                )
            self._parent_of[post] = pre
            self._children_of[pre].append(post)

        # 子节点列表按规范 id 顺序排列，保证遍历/平局判定确定性。
        for uid in self._ids:
            self._children_of[uid].sort(key=self._index.get)

        # 索引级数组（热路径使用）。
        self._val_arr: list[float] = [self._value_of[uid] for uid in self._ids]
        self._cost_arr: list[int] = [self._cost_of[uid] for uid in self._ids]
        self._par_arr: list[int] = [
            self._index[self._parent_of[uid]] if self._parent_of[uid] is not None else -1
            for uid in self._ids
        ]
        self._ch_arr: list[list[int]] = [[] for _ in range(n)]
        for u, p in enumerate(self._par_arr):
            if p >= 0:
                self._ch_arr[p].append(u)  # u 按索引递增扫描，子列表天然有序

        self._roots: list[int] = [u for u in range(n) if self._par_arr[u] < 0]

        # 环检测（迭代着色，避免深链递归）。
        self._detect_cycle()

        # 祖先位掩码与子树位掩码，供交换优化做 O(1) 可行性判断。
        self._anc_mask: list[int] = [0] * n
        traversal: list[int] = []
        stack = list(self._roots)
        for r in self._roots:
            self._anc_mask[r] = 1 << r
        while stack:
            u = stack.pop()
            traversal.append(u)
            for v in self._ch_arr[u]:
                self._anc_mask[v] = self._anc_mask[u] | (1 << v)
                stack.append(v)
        self._sub_mask: list[int] = [1 << u for u in range(n)]
        for u in reversed(traversal):
            for v in self._ch_arr[u]:
                self._sub_mask[u] |= self._sub_mask[v]

        # DP 后序顺序（子节点先于父节点）。
        self._postorder: list[int] = traversal[::-1]

        # ---- 3. 可变运行状态 ------------------------------------------------
        self._lit: set[Any] = set()
        self._spent: int = 0
        self._active_spec: str | None = None
        self._plan_cache: dict[int, tuple[Any, ...]] = {}

    # ------------------------------------------------------------------ 构造辅助
    @staticmethod
    def _normalise_nodes(nodes: Any) -> dict[Any, Any]:
        if isinstance(nodes, Mapping):
            return dict(nodes)
        if isinstance(nodes, (tuple, list)):
            result: dict[Any, Any] = {}
            for item in nodes:
                if isinstance(item, Mapping):
                    # 允许 [{id: ..., value: ...}, ...] 形式
                    if "id" not in item:
                        raise InvalidNodeError(f"节点序列中的映射缺少 'id': {item!r}")
                    result[item["id"]] = {k: v for k, v in item.items() if k != "id"}
                elif isinstance(item, (tuple, list)) and len(item) == 2:
                    result[item[0]] = item[1]
                else:
                    raise InvalidNodeError(
                        f"nodes 必须是 {{id: value}} 映射或 (id, value) 序列，收到: {nodes!r}"
                    )
            return result
        raise InvalidNodeError(f"nodes 必须是映射或 (id, value) 序列，收到: {type(nodes).__name__}")

    @staticmethod
    def _unpack_edge(edge: Any) -> tuple[Any, Any]:
        if isinstance(edge, str) or not isinstance(edge, (tuple, list)):
            raise InvalidPrerequisiteError(
                f"每条前置关系必须是 (前置节点, 后继节点) 二元组，收到: {edge!r}"
            )
        try:
            length = len(edge)
        except TypeError as exc:
            raise InvalidPrerequisiteError(
                f"前置关系必须是二元组，收到: {edge!r}"
            ) from exc
        if length != 2:
            raise InvalidPrerequisiteError(
                f"每条前置关系必须恰好包含两个节点 (前置, 后继)，收到: {edge!r}"
            )
        return edge[0], edge[1]

    def _detect_cycle(self) -> None:
        color = [0] * self._n  # 0=未访问 1=在栈中 2=完成
        for start in range(self._n):
            if color[start] != 0:
                continue
            color[start] = 1
            stack: list[tuple[int, int]] = [(start, 0)]
            while stack:
                u, next_child = stack[-1]
                children = self._ch_arr[u]
                if next_child < len(children):
                    v = children[next_child]
                    stack[-1] = (u, next_child + 1)
                    if color[v] == 1:
                        raise InvalidPrerequisiteError("前置依赖树中检测到环，无法满足前置")
                    if color[v] == 0:
                        color[v] = 1
                        stack.append((v, 0))
                else:
                    color[u] = 2
                    stack.pop()

    # ------------------------------------------------------------------ 只读视图
    @property
    def ids(self) -> tuple[Any, ...]:
        """全部节点 id，按规范顺序排列。"""
        return tuple(self._ids)

    @property
    def values(self) -> dict[Any, float]:
        """节点 id -> 价值的副本。"""
        return dict(self._value_of)

    @property
    def costs(self) -> dict[Any, int]:
        """节点 id -> 点数费用的副本。"""
        return dict(self._cost_of)

    @property
    def parents(self) -> dict[Any, Any | None]:
        """节点 id -> 直接前置（父节点）id；根节点为 ``None``。"""
        return dict(self._parent_of)

    @property
    def children(self) -> dict[Any, tuple[Any, ...]]:
        """节点 id -> 直接后继（子节点）id 元组。"""
        return {uid: tuple(kids) for uid, kids in self._children_of.items()}

    @property
    def common_nodes(self) -> frozenset[Any]:
        """声明为通用（跨专精保留）的节点集合。"""
        return frozenset(self._common)

    @property
    def specializations(self) -> dict[str, frozenset[Any]]:
        """专精名 -> 该专精专属节点集合。"""
        return {name: frozenset(members) for name, members in self._spec_members.items()}

    @property
    def current_spec(self) -> str | None:
        """当前选中的专精名；未切换过时为 ``None``（全树可用）。"""
        return self._active_spec

    @property
    def lit_nodes(self) -> tuple[Any, ...]:
        """当前已点亮节点，按规范顺序返回。"""
        lit = self._lit
        return tuple(uid for uid in self._ids if uid in lit)

    def is_lit(self, node: Any) -> bool:
        """节点是否已点亮。"""
        return node in self._lit

    def spent(self) -> int:
        """当前已花费的点数（各已点亮节点费用之和）。"""
        return self._spent

    def value(self, selection: Iterable[Any] | None = None) -> float:
        """计算节点集合的总价值，始终返回 ``float``。

        不传 ``selection`` 时计算当前已点亮节点。未知节点抛
        :class:`InvalidNodeError`。
        """
        if selection is None:
            selection = self._lit
        total = 0.0
        for node in selection:
            try:
                total += self._value_of[node]
            except KeyError as exc:
                raise InvalidNodeError(f"value() 收到未知节点: {node!r}") from exc
        return float(total)

    def prereq_ok(self, selection: Iterable[Any] | None = None) -> bool:
        """检查集合（默认当前点亮状态）是否满足全部树形前置。

        规则：集合中每个节点的所有祖先都必须在集合内。空集自然满足。
        """
        if selection is None:
            selected = self._lit
        else:
            selected = set(selection)
        for node in selected:
            if node not in self._parent_of:
                raise InvalidNodeError(f"prereq_ok() 收到未知节点: {node!r}")
            cur = self._parent_of[node]
            while cur is not None:
                if cur not in selected:
                    return False
                cur = self._parent_of[cur]
        return True

    # ------------------------------------------------------------------ 求解
    def allocate(self, points: Any) -> list[Any]:
        """在 ``points`` 点预算内求解并应用方案，返回新的节点 id 列表。

        该方法是纯求解的有状态入口：结果只取决于树结构与预算（确定性、
        可缓存），调用后当前点亮状态与 :meth:`spent` 被替换为该方案。
        重复调用不会重复点亮同一节点——每次给出的都是一个全新的合法方案。
        """
        budget = _coerce_point_budget(points)
        plan = self._solve_plan(budget)
        self._lit = set(plan)
        self._spent = sum(self._cost_of[uid] for uid in plan)
        return list(plan)

    def greedy_solve(self, points: Any) -> list[Any]:
        """贪心 + 交换优化求解（纯函数式，不修改当前状态）。"""
        budget = _coerce_point_budget(points)
        return list(self._greedy_swap(budget))

    def dp_solve(self, points: Any) -> list[Any]:
        """精确树形背包 DP 求解（纯函数式，不修改当前状态）。"""
        budget = _coerce_point_budget(points)
        return list(self._tree_dp_plan(budget))

    def _solve_plan(self, budget: int) -> tuple[Any, ...]:
        cached = self._plan_cache.get(budget)
        if cached is not None:
            return cached
        # 无论预算大小都先跑一遍“贪心 + 交换”，它是通用优化路径；
        # 预算 <= 12 时再用精确树形 DP 覆盖，保证与背包 DP 最优价值差为 0。
        greedy_plan = self._greedy_swap(budget)
        if budget <= DP_BUDGET_LIMIT:
            plan = tuple(self._tree_dp_plan(budget))
        else:
            plan = greedy_plan
        self._plan_cache[budget] = plan
        return plan

    # ---- 贪心 + 交换 -------------------------------------------------------
    def _greedy_swap(self, budget: int) -> tuple[Any, ...]:
        n = self._n
        cost = self._cost_arr
        value = self._val_arr
        parent = self._par_arr
        selected = bytearray(n)
        selected_mask = 0
        spent = 0

        # 阶段 1：自顶向下的密度贪心。只在前置已点亮的前沿节点中选择，
        # 按 价值/费用 降序（平局按价值降序、再按规范索引升序）。
        while True:
            best = -1
            best_key: tuple[float, float] | None = None
            for u in range(n):
                if selected[u]:
                    continue
                p = parent[u]
                if p >= 0 and not selected[p]:
                    continue
                c = cost[u]
                if spent + c > budget:
                    continue
                key = (value[u] / c, value[u])
                if best_key is None or key > best_key:
                    best_key = key
                    best = u
            if best < 0:
                break
            selected[best] = 1
            selected_mask |= 1 << best
            spent += cost[best]

        # 阶段 2： best-improvement 交换 / 追加，直到没有严格增值的移动。
        for _ in range(_MAX_SWAP_ROUNDS):
            best_delta = 0.0
            move_kind = 0  # 0=无, 1=追加, 2=单交换 (x 出, y 入)
            move_x = -1
            move_y = -1

            # 2a. 追加可行前沿节点（还有预算余量时）。
            for y in range(n):
                if selected[y]:
                    continue
                p = parent[y]
                if p >= 0 and not selected[p]:
                    continue
                if spent + cost[y] > budget:
                    continue
                delta = value[y]
                if delta > best_delta:
                    best_delta = delta
                    move_kind, move_y = 1, y

            # 2b. 单节点交换：把一个“已选诱导树的叶子” x 移出，
            #     把一个前沿节点 y 移入（x 不能在 y 的祖先链上，
            #     否则会破坏 y 的前置；x 不能有已选后继，否则会孤立项）。
            for x in range(n):
                if not selected[x]:
                    continue
                if self._sub_mask[x] & selected_mask & ~(1 << x):
                    # x 存在已点亮的后代，移出会破坏前置闭包。
                    continue
                cx = cost[x]
                for y in range(n):
                    if selected[y]:
                        continue
                    p = parent[y]
                    if p >= 0 and not selected[p]:
                        continue
                    if (self._anc_mask[y] >> x) & 1:
                        continue
                    new_spent = spent - cx + cost[y]
                    if new_spent > budget:
                        continue
                    delta = value[y] - value[x]
                    if delta > best_delta:
                        best_delta = delta
                        move_kind, move_x, move_y = 2, x, y

            if move_kind == 0:
                break
            if move_kind == 1:
                y = move_y
                selected[y] = 1
                selected_mask |= 1 << y
                spent += cost[y]
            else:
                x, y = move_x, move_y
                selected[x] = 0
                selected[y] = 1
                selected_mask ^= (1 << x) | (1 << y)
                spent += cost[y] - cost[x]

        return tuple(self._ids[i] for i in range(n) if selected[i])

    # ---- 精确树形背包 DP ----------------------------------------------------
    def _tree_dp_plan(self, budget: int) -> list[Any]:
        """带树形前置约束的 0/1 背包 DP，返回最优方案（规范顺序）。

        对每个节点 u 计算 ``dp[u][k]``：在 u 的子树内、且 u 必须被选时，
        恰好花费 k 点能得到的最大价值；掩码数组同步记录所选节点。
        子树之间通过背包卷积合并，最后在森林根之间合并并取预算内最优。
        """
        b = int(budget)
        n = self._n
        node_value: list[list[float]] = [None] * n  # type: ignore[list-item]
        node_mask: list[list[int]] = [None] * n  # type: ignore[list-item]

        for u in self._postorder:
            c = self._cost_arr[u]
            v = self._val_arr[u]
            dv = [_NEG_INF] * (b + 1)
            dm = [0] * (b + 1)
            if c <= b:
                dv[c] = v
                dm[c] = 1 << u

            for w in self._ch_arr[u]:
                wv = node_value[w]
                wm = node_mask[w]
                new_v = dv[:]  # 跳过 w 的整棵子树
                new_m = dm[:]
                for a in range(b + 1):
                    da = dv[a]
                    if da == _NEG_INF:
                        continue
                    limit = b - a
                    for k in range(limit + 1):
                        db = wv[k]
                        if db == _NEG_INF:
                            continue
                        total_cost = a + k
                        candidate = da + db
                        if candidate > new_v[total_cost]:
                            new_v[total_cost] = candidate
                            new_m[total_cost] = dm[a] | wm[k]
                dv, dm = new_v, new_m

            node_value[u] = dv
            node_mask[u] = dm

        # 合并森林的各个根（允许整棵跳过），累加器初始为空方案。
        acc_v = [0.0] + [_NEG_INF] * b
        acc_m = [0] * (b + 1)
        for r in self._roots:
            rv = node_value[r]
            rm = node_mask[r]
            new_v = acc_v[:]
            new_m = acc_m[:]
            for a in range(b + 1):
                da = acc_v[a]
                if da == _NEG_INF:
                    continue
                for k in range(b - a + 1):
                    db = rv[k]
                    if db == _NEG_INF:
                        continue
                    total_cost = a + k
                    candidate = da + db
                    if candidate > new_v[total_cost]:
                        new_v[total_cost] = candidate
                        new_m[total_cost] = acc_m[a] | rm[k]
            acc_v, acc_m = new_v, new_m

        best_cost = 0
        best_value = acc_v[0]
        for k in range(1, b + 1):
            if acc_v[k] > best_value:  # 严格大于：平局保留更小花费，确定性
                best_value = acc_v[k]
                best_cost = k
        mask = acc_m[best_cost]
        return [self._ids[i] for i in range(n) if (mask >> i) & 1]

    # ------------------------------------------------------------------ 状态变更
    def reset(self) -> "TalentSpec":
        """清空全部已点亮节点与已花点数，回到初始（无前置状态）。"""
        self._lit.clear()
        self._spent = 0
        return self

    def light(self, node: Any) -> "TalentSpec":
        """手动点亮单个节点。

        - 未知节点抛 :class:`InvalidNodeError`；
        - 已点亮抛 :class:`DuplicateTalentError`（同一节点不可重复点亮）；
        - 直接前置未点亮抛 :class:`InvalidPrerequisiteError`。
        """
        if node not in self._index:
            raise InvalidNodeError(f"未知节点: {node!r}")
        if node in self._lit:
            raise DuplicateTalentError(f"节点 {node!r} 已经点亮，不能重复点亮")
        prereq = self._parent_of[node]
        if prereq is not None and prereq not in self._lit:
            raise InvalidPrerequisiteError(
                f"点亮 {node!r} 前必须先点亮其前置 {prereq!r}"
            )
        self._lit.add(node)
        self._spent += self._cost_of[node]
        return self

    # 语义别名（“点亮”的不同叫法）。
    learn = light
    unlock = light
    add_talent = light

    def unlight(self, node: Any) -> tuple[Any, ...]:
        """取消点亮节点，并级联移除其所有已点亮后继（回退对应点数）。

        返回被移除的节点 id（规范顺序）。节点未点亮时返回空元组。
        """
        if node not in self._index:
            raise InvalidNodeError(f"未知节点: {node!r}")
        if node not in self._lit:
            return ()
        removed: list[Any] = []
        stack = [node]
        while stack:
            u = stack.pop()
            if u not in self._lit:
                continue
            self._lit.discard(u)
            self._spent -= self._cost_of[u]
            removed.append(u)
            stack.extend(self._children_of[u])
        removed.sort(key=self._index.get)
        return tuple(removed)

    def add_spec(self, name: str, members: Iterable[Any]) -> "TalentSpec":
        """构造后追加/登记一个专精及其专属节点（节点必须已存在）。"""
        name = str(name)
        bucket = self._spec_members.setdefault(name, set())
        for uid in members:
            if uid not in self._index:
                raise InvalidNodeError(f"专精 {name!r} 引用了未知节点: {uid!r}")
            if uid in self._spec_of_node and self._spec_of_node[uid] != name:
                raise InvalidNodeError(f"节点 {uid!r} 已归属专精 {self._spec_of_node[uid]!r}")
            self._spec_of_node[uid] = name
            bucket.add(uid)
        self._spec_names = tuple(sorted(self._spec_members))
        return self

    def switch_spec(self, name: str, *, preserve_common: bool = True) -> list[Any]:
        """切换到指定专精并保留通用节点。

        切换后：
        - 所有 ``common`` 通用节点（当前已点亮的）保留，花费与前置状态同步保留；
        - 属于新专精可达范围（通用节点 + 该专精节点及其祖先链）且当前已点亮的
          节点保留；
        - 其余已点亮节点（旧专精专属、或在新专精树中不可达）被移除，
          并自动满足前置闭包；
        - :attr:`spent` 按保留下来的节点重算。

        返回切换后当前点亮节点列表（规范顺序，新列表）。
        """
        name = str(name)
        if name not in self._spec_members:
            raise InvalidNodeError(
                f"未知专精 {name!r}；已声明的专精: {sorted(self._spec_members)}"
            )

        available = set(self._common) | set(self._spec_members[name])
        # 可达性：从可用根出发沿树向下；祖先不在可用集合中的节点不可达。
        accessible: set[Any] = set()
        stack: list[Any] = []
        for root in self._ids:
            if self._parent_of[root] is None and root in available:
                stack.append(root)
        while stack:
            u = stack.pop()
            accessible.add(u)
            for v in self._children_of[u]:
                if v in available:
                    stack.append(v)

        if preserve_common:
            kept = {u for u in self._lit if u in accessible}
        else:
            kept = {u for u in self._lit if u in accessible and u not in self._common}

        self._lit = kept
        self._spent = sum(self._cost_of[u] for u in kept)
        self._active_spec = name
        return self.lit_nodes

    # 专精切换的常见命名别名。
    set_spec = switch_spec
    change_spec = switch_spec
    switch_specialization = switch_spec
    choose_spec = switch_spec

    # ------------------------------------------------------------------ 魔法
    def __repr__(self) -> str:
        return (
            f"TalentSpec(nodes={self._n}, edges={sum(len(k) for k in self._children_of.values())}, "
            f"lit={len(self._lit)}, spent={self._spent}, spec={self._active_spec!r})"
        )
