"""imgtrimap 核心 API（仅标准库）。

三分图约定
==========

给定二值掩码 ``mask``（1 为前景候选，0 为背景候选）以及两个正整数半径
``r_erode`` / ``r_dilate``：

* 前景 ``FG``：对 mask 做 ``r_erode`` 级腐蚀后仍为真的像素；
* 背景 ``BG``：对 mask 的补集做 ``r_dilate`` 级腐蚀后仍为真的像素；
  等价于对 mask 做 ``r_dilate`` 级膨胀后仍为假的像素；
* 未知 ``UNK``：其余像素（mask 边界两侧、宽度 ``r_erode + r_dilate`` 的带）。

三个区域逐像素互斥且并集为整幅图。腐蚀/膨胀采用 4 邻域（曼哈顿）多级
形态学，图上等价于到补集（前景侧，含图外）或到前景（背景侧）的距离
阈值：

    FG = {p : p 属于 mask 且 d_in(p) > r_erode}
    BG = {p : p 不属于 mask 且 d_out(p) > r_dilate}

因此跨一条直边界的未知带宽度（像素数）恰为 ``r_erode + r_dilate``，与
:meth:`Trimap.band_width` 的解析式完全一致（误差 0 ≤ 1e-12）。

未知带的软标签
--------------

以到 mask 边界的有符号距离 ``s`` 定义（内侧为正、外侧为负）：

    soft(p) = 0.5 + 0.5 * s(p) / (r_erode + r_dilate)

内侧未知像素 ``s = d_in ∈ [1, r_erode]``，外侧未知像素
``s = -d_out ∈ [-r_dilate, -1]``，故未知带软标签落在 (0, 1)，并随有符号
距离严格单调；已知前景为 1.0，已知背景为 0.0。

非法输入
--------

半径非法抛出 :class:`InvalidRadiusError`，掩码非法抛出
:class:`InvalidMaskError`；二者均为 :class:`TrimapError`（同时是
``ValueError``）的子类，可区分。
"""

from collections import deque
import math
import numbers

__all__ = [
    "Trimap",
    "TrimapError",
    "InvalidRadiusError",
    "InvalidMaskError",
    "FG",
    "BG",
    "UNK",
]

# 三分图标签值（可按需从模块导入）。
BG = 0
FG = 1
UNK = 2

#: 三分图类别数（前景 / 背景 / 未知）。
N_LABELS = 3

_NEIGHBORS = ((-1, 0), (1, 0), (0, -1), (0, 1))


class TrimapError(ValueError):
    """imgtrimap 输入错误的基类。"""

    kind = "trimap-error"


class InvalidRadiusError(TrimapError):
    """腐蚀/膨胀半径非法（必须为正整数）。"""

    kind = "invalid-radius"


class InvalidMaskError(TrimapError):
    """掩码非法（形状、取值或数值问题）。"""

    kind = "invalid-mask"


def _check_radius(name, value):
    """校验单个半径并返回 int；0、负数、非整数、NaN/Inf 均非法。"""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise InvalidRadiusError(
            "%s must be a positive integer, got %r" % (name, value)
        )
    if isinstance(value, numbers.Integral):
        # 整数（含超出 float 表示范围的超大整数）直接判定，无需 float 往返。
        if int(value) < 1:
            raise InvalidRadiusError(
                "%s must be >= 1, got %r" % (name, value)
            )
        return int(value)
    try:
        as_float = float(value)
    except (OverflowError, ValueError):
        raise InvalidRadiusError("%s is not a finite number" % name) from None
    if not math.isfinite(as_float) or as_float != int(as_float):
        raise InvalidRadiusError(
            "%s must be a positive integer, got %r" % (name, value)
        )
    if as_float < 1:
        raise InvalidRadiusError(
            "%s must be >= 1, got %r" % (name, value)
        )
    return int(as_float)


def _validate_mask(mask):
    """校验掩码并返回 ``(h, w, grid)``，grid 为 0/1 int 的二维列表。

    合法掩码：非空、矩形、至少 2x2、每个元素为有限数值 0 或 1。
    输入不会被修改。
    """
    if isinstance(mask, (str, bytes)) or not isinstance(mask, (list, tuple)):
        raise InvalidMaskError("mask must be a 2-D sequence of rows")
    h = len(mask)
    if h < 2:
        raise InvalidMaskError("mask must be at least 2x2, got %d row(s)" % h)
    grid = []
    w = None
    for r, row in enumerate(mask):
        if isinstance(row, (str, bytes)) or not isinstance(row, (list, tuple)):
            raise InvalidMaskError("mask row %d is not a sequence" % r)
        if w is None:
            w = len(row)
            if w < 2:
                raise InvalidMaskError(
                    "mask must be at least 2x2, got %d column(s)" % w
                )
        elif len(row) != w:
            raise InvalidMaskError(
                "mask is not rectangular: row %d has %d column(s), expected %d"
                % (r, len(row), w)
            )
        out = []
        for c, value in enumerate(row):
            if isinstance(value, bool):
                out.append(1 if value else 0)
                continue
            if not isinstance(value, numbers.Real):
                raise InvalidMaskError(
                    "mask[%d][%d] is not a number: %r" % (r, c, value)
                )
            try:
                as_float = float(value)
            except (OverflowError, ValueError):
                raise InvalidMaskError(
                    "mask[%d][%d] is not finite: %r" % (r, c, value)
                ) from None
            if not math.isfinite(as_float):
                raise InvalidMaskError(
                    "mask[%d][%d] is not finite: %r" % (r, c, value)
                )
            if as_float != 0.0 and as_float != 1.0:
                raise InvalidMaskError(
                    "mask[%d][%d] must be 0 or 1, got %r" % (r, c, value)
                )
            out.append(int(as_float))
        grid.append(out)
    return h, w, grid


def _inner_distance(grid, h, w, cap):
    """4 邻域多级腐蚀的距离场：mask 像素到最近的非 mask 的步数。

    图外既不视为前景也不视为背景（与 OpenCV 腐蚀的边界约定一致），因此
    贴着图像边框的 mask 不会被“凭空”腐蚀掉，未知带只由真正的 mask 边界
    生成，带宽处处恰为 ``r_erode + r_dilate``。仅记录 ``0..cap``，更远或
    无边界可及者记 -1。
    """
    dist = [[-1] * w for _ in range(h)]
    dq = deque()
    for i in range(h):
        row = grid[i]
        dist_row = dist[i]
        for j in range(w):
            if row[j] == 0:
                dist_row[j] = 0
                dq.append((i, j))
    while dq:
        i, j = dq.popleft()
        d = dist[i][j]
        if d >= cap:
            continue
        nd = d + 1
        for di, dj in _NEIGHBORS:
            ni = i + di
            nj = j + dj
            if 0 <= ni < h and 0 <= nj < w and dist[ni][nj] < 0:
                dist[ni][nj] = nd
                dq.append((ni, nj))
    return dist


def _outer_distance(grid, h, w, cap):
    """4 邻域多级膨胀的距离场：非 mask 像素到最近 mask 的步数。

    图外不当作前景；若无 mask，则所有非 mask 像素保持 -1（视为无穷远）。
    仅记录 ``0..cap``，更远记 -1。
    """
    dist = [[-1] * w for _ in range(h)]
    dq = deque()
    for i in range(h):
        row = grid[i]
        dist_row = dist[i]
        for j in range(w):
            if row[j]:
                dist_row[j] = 0
                dq.append((i, j))
    while dq:
        i, j = dq.popleft()
        d = dist[i][j]
        if d >= cap:
            continue
        nd = d + 1
        for di, dj in _NEIGHBORS:
            ni = i + di
            nj = j + dj
            if 0 <= ni < h and 0 <= nj < w and dist[ni][nj] < 0:
                dist[ni][nj] = nd
                dq.append((ni, nj))
    return dist


def _label_components(unknown, h, w):
    """对未知带做 4 连通分量标注，返回 ``(ids, count)``。

    ids 中未知像素为 1..count，其余为 0；按行优先首次遇见顺序编号。
    """
    ids = [[0] * w for _ in range(h)]
    count = 0
    for i in range(h):
        for j in range(w):
            if unknown[i][j] and ids[i][j] == 0:
                count += 1
                ids[i][j] = count
                stack = [(i, j)]
                while stack:
                    ci, cj = stack.pop()
                    for di, dj in _NEIGHBORS:
                        ni = ci + di
                        nj = cj + dj
                        if (
                            0 <= ni < h
                            and 0 <= nj < w
                            and unknown[ni][nj]
                            and ids[ni][nj] == 0
                        ):
                            ids[ni][nj] = count
                            stack.append((ni, nj))
    return ids, count


class Trimap:
    """三分图生成器。"""

    def __init__(self, r_erode, r_dilate):
        """构造并校验两级形态学半径（均为 >= 1 的整数）。"""
        self.r_erode = _check_radius("r_erode", r_erode)
        self.r_dilate = _check_radius("r_dilate", r_dilate)

    # -- 内部：一次计算出标签、软标签与连通分量 ------------------------
    def _analyze(self, mask):
        h, w, grid = _validate_mask(mask)
        re = self.r_erode
        rd = self.r_dilate
        width = re + rd

        # 多级腐蚀的距离场（cap 取半径即可判定阈值）。
        d_in = _inner_distance(grid, h, w, re)
        # 多级膨胀的距离场。
        d_out = _outer_distance(grid, h, w, rd)

        labels = [[BG] * w for _ in range(h)]
        soft = [[0.0] * w for _ in range(h)]
        unknown = [[False] * w for _ in range(h)]
        for i in range(h):
            grow = grid[i]
            lab_row = labels[i]
            soft_row = soft[i]
            unk_row = unknown[i]
            din_row = d_in[i]
            dout_row = d_out[i]
            for j in range(w):
                if grow[j]:
                    d = din_row[j]
                    if d < 0 or d > re:
                        lab_row[j] = FG
                        soft_row[j] = 1.0
                    else:
                        lab_row[j] = UNK
                        unk_row[j] = True
                        # 内侧有符号距离 s = d >= 1。
                        soft_row[j] = 0.5 + 0.5 * float(d) / float(width)
                else:
                    d = dout_row[j]
                    if d < 0 or d > rd:
                        lab_row[j] = BG
                        soft_row[j] = 0.0
                    else:
                        lab_row[j] = UNK
                        unk_row[j] = True
                        # 外侧有符号距离 s = -d <= -1。
                        soft_row[j] = 0.5 - 0.5 * float(d) / float(width)

        ids, count = _label_components(unknown, h, w)
        return labels, soft, ids, count

    # -- 公共 API ------------------------------------------------------
    def build(self, mask):
        """生成三分图，返回 ``h x w`` 的整数标签二维列表：0 背景 / 1 前景 / 2 未知。"""
        labels, _soft, _ids, _count = self._analyze(mask)
        return labels

    def band(self, mask):
        """返回未知带软标签图（``h x w`` 浮点二维列表，均在 [0, 1]）。

        已知前景恰为 1.0、已知背景恰为 0.0；未知像素按到 mask 边界的有符号
        距离单调取值。
        """
        _labels, soft, _ids, _count = self._analyze(mask)
        return soft

    def band_width(self, mask):
        """未知带宽的解析式：``r_erode + r_dilate``（像素，精确 float）。"""
        _validate_mask(mask)
        return float(self.r_erode + self.r_dilate)

    def labels(self):
        """三分图的类别数，恒为 3（背景 / 前景 / 未知）。"""
        return int(N_LABELS)

    def components(self, mask):
        """未知带按 4 连通分量标注后的分量数（整数）。"""
        _labels, _soft, _ids, count = self._analyze(mask)
        return int(count)

    def band_labels(self, mask):
        """未知带的连通分量标注图：未知像素 1..k，其余为 0。"""
        _labels, _soft, ids, _count = self._analyze(mask)
        return ids

    # 语义别名，便于调用方以不同名称访问同一约束。
    component_count = components
    soft_labels = band
