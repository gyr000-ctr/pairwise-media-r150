"""imgmaskfeather：掩码羽化（距离变换 + 坡度曲线 + 能量归一）。

管线（四个阶段，全部只用 Python 标准库）：

1. 距离变换 ``distance(mask)``：把掩码中任意 4 邻域发生 0/1 跳变的像素
   作为轮廓源点集合，用 Felzenszwalb–Huttenlocher 一维抛物包络两遍法
   求每个像素到最近轮廓源点的**精确欧氏距离**（像素单位）。轮廓源点
   自身距离为 0。
2. 尺度归一：把有符号距离（前景取正、背景取负）除以羽化半径
   ``radius`` 并钳到 ``[-1, 1]``，得到过渡坐标 ``u``。半径是过渡带的
   单侧宽度；``u=0`` 正好落在轮廓像素上。
3. 坡度曲线 ``slope_curve(u)``：以 ``curve`` 参数在“线性斜坡”与
   “smoothstep S 形曲线”之间做凸混合，曲线关于 ``(0, 0.5)`` 奇对称，
   因此任何合法曲线参数下轮廓像素的权重都精确为 ``0.5``，两端分别为
   ``0`` 与 ``1``，且严格单调。
4. 能量归一 ``energy_weights(mask)``：把坡度曲线给出的覆盖权重场除以
   其 L1 能量（权重和），得到总和恰为 1（浮点舍入内）的归一化权重场；
   ``weight_sum(mask)`` 返回该归一化能量。

``weights(mask)`` 返回的是第 3 步的羽化覆盖场（alpha/混合权重）：
轮廓处逐像素精确为 0.5，内部平台为 1、外部平台为 0，过渡带宽随半径
单调增大；``radius == 0`` 时整条管线退化为硬边，输出与二值掩码逐像素
相等（0.0/1.0），不做曲线与归一化。

错误分类：非法半径抛 ``InvalidRadiusError``，非法曲线参数抛
``InvalidCurveError``，非法掩码抛 ``InvalidMaskError``；三者都继承
``MaskFeatherError`` 与 ``ValueError``，既能被 ``except ValueError``
捕获，也能按异常类型与消息前缀区分。
"""

import math

__all__ = [
    "MaskFeather",
    "MaskFeatherError",
    "InvalidRadiusError",
    "InvalidCurveError",
    "InvalidMaskError",
    "slope_curve_value",
]


class MaskFeatherError(ValueError):
    """imgmaskfeather 全部错误的基类（本身即 ValueError）。"""


class InvalidRadiusError(MaskFeatherError):
    """非法羽化半径：必须是有限实数且不小于 0。"""


class InvalidCurveError(MaskFeatherError):
    """非法坡度曲线参数：必须是落在 [0, 1] 内的有限实数。"""


class InvalidMaskError(MaskFeatherError):
    """非法掩码：必须是非空矩形二维结构，单元格为有限实数。"""


# 距离变换内部使用的“无穷大”：10 万像素量级网格的最大平方距离远小于它。
_INF = 1.0e18


def _is_real_number(value):
    """是否为有限实数（int/float，含 bool；拒绝 complex/字符串/None/NaN/Inf）。

    超出浮点范围的超大整数在 ``math.isfinite`` 里会抛 OverflowError，
    这类值同样按非有限实数处理。
    """
    if not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _validate_radius(radius):
    if not isinstance(radius, (int, float)):
        raise InvalidRadiusError(
            "invalid radius: expected a finite real number >= 0, "
            "got %r (%s)" % (radius, type(radius).__name__))
    try:
        r = float(radius)
    except OverflowError:
        raise InvalidRadiusError(
            "invalid radius: expected a finite real number >= 0, "
            "got %r (not representable as a finite float)" % (radius,)) from None
    if not math.isfinite(r) or r < 0.0:
        raise InvalidRadiusError(
            "invalid radius: expected a finite real number >= 0, "
            "got %r" % (radius,))
    return r


def _validate_curve(curve):
    if not isinstance(curve, (int, float)):
        raise InvalidCurveError(
            "invalid curve parameter: expected a finite real number in "
            "[0, 1], got %r (%s)" % (curve, type(curve).__name__))
    try:
        c = float(curve)
    except OverflowError:
        raise InvalidCurveError(
            "invalid curve parameter: expected a finite real number in "
            "[0, 1], got %r (not representable as a finite float)"
            % (curve,)) from None
    if not math.isfinite(c) or c < 0.0 or c > 1.0:
        raise InvalidCurveError(
            "invalid curve parameter: expected a finite real number in "
            "[0, 1], got %r" % (curve,))
    return c


def _validate_mask(mask):
    """校验掩码结构，返回 (二值前景 flat bytearray, 高, 宽)。

    非零单元格视为前景。NaN/Inf、非数值、空结构、参差行均抛
    ``InvalidMaskError``。
    """
    if not isinstance(mask, (list, tuple)) or len(mask) == 0:
        raise InvalidMaskError(
            "invalid mask: expected a non-empty 2D sequence of rows")
    height = len(mask)
    width = None
    foreground = bytearray()
    append_fg = foreground.append
    for row in mask:
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            raise InvalidMaskError(
                "invalid mask: every row must be a non-empty sequence")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise InvalidMaskError(
                "invalid mask: all rows must have the same width "
                "(expected %d, got %d)" % (width, len(row)))
        for value in row:
            if not _is_real_number(value):
                raise InvalidMaskError(
                    "invalid mask: every cell must be a finite real number, "
                    "got %r" % (value,))
            append_fg(1 if value != 0 else 0)
    return foreground, height, width


def _boundary_sources(foreground, height, width):
    """轮廓源点集合：与 4 邻域中异类像素相邻的像素（两侧边缘环都计入）。"""
    sources = bytearray(height * width)
    for y in range(height):
        base = y * width
        for x in range(width):
            i = base + x
            f = foreground[i]
            if (x > 0 and foreground[i - 1] != f) or \
               (x + 1 < width and foreground[i + 1] != f) or \
               (y > 0 and foreground[i - width] != f) or \
               (y + 1 < height and foreground[i + width] != f):
                sources[i] = 1
    return sources


def _dt1d(values):
    """一维平方距离变换（Felzenszwalb 抛物包络）。

    输入 ``values[q]`` 为源代价（源点处为 0，其余为大值），返回
    ``out[q] = min_k(values[k] + (q-k)^2)``。复杂度 O(m)。
    """
    m = len(values)
    envelope_v = [0] * m
    envelope_z = [0.0] * (m + 1)
    k = 0
    envelope_v[0] = 0
    envelope_z[0] = -_INF
    envelope_z[1] = _INF
    for q in range(1, m):
        fq = values[q] + q * q
        vk = envelope_v[k]
        s = (fq - (values[vk] + vk * vk)) / (2.0 * q - 2.0 * vk)
        while s <= envelope_z[k]:
            k -= 1
            vk = envelope_v[k]
            s = (fq - (values[vk] + vk * vk)) / (2.0 * q - 2.0 * vk)
        k += 1
        envelope_v[k] = q
        envelope_z[k] = s
        envelope_z[k + 1] = _INF
    out = [0.0] * m
    k = 0
    for q in range(m):
        while envelope_z[k + 1] < q:
            k += 1
        vk = envelope_v[k]
        delta = q - vk
        out[q] = delta * delta + values[vk]
    return out


def _edt_squared(sources, height, width):
    """到最近轮廓源点的精确欧氏平方距离（flat list[float]，长度 H*W）。"""
    n = height * width
    initial = [0.0 if sources[i] else _INF for i in range(n)]
    # 第一遍：沿行（x 方向）。
    row_dt = [0.0] * n
    row_line = [0.0] * width
    for y in range(height):
        base = y * width
        for x in range(width):
            row_line[x] = initial[base + x]
        transformed = _dt1d(row_line)
        for x in range(width):
            row_dt[base + x] = transformed[x]
    # 第二遍：沿列（y 方向）。
    result = [0.0] * n
    col_line = [0.0] * height
    for x in range(width):
        for y in range(height):
            col_line[y] = row_dt[y * width + x]
        transformed = _dt1d(col_line)
        for y in range(height):
            result[y * width + x] = transformed[y]
    return result


def slope_curve_value(u, curve):
    """坡度曲线：把过渡坐标 ``u ∈ [-1, 1]`` 映到权重 ``w ∈ [0, 1]``。

    ``curve ∈ [0, 1]`` 是坡度形状参数：``0`` 为线性斜坡
    ``w = (u+1)/2``；``1`` 为 smoothstep S 形；中间值为两者的凸混合
    （默认 0.5 即各占一半）。曲线奇对称且严格单调，故
    ``slope_curve_value(0, c) == 0.5`` 对所有合法 ``c`` 成立，
    且 ``slope_curve_value(-1, c) == 0``、``slope_curve_value(1, c) == 1``。
    """
    if u <= -1.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    if u == 0.0:
        return 0.5
    q = u if u >= 0.0 else -u
    linear = q
    smooth = 3.0 * q * q - 2.0 * q * q * q
    shape = (1.0 - curve) * linear + curve * smooth
    half = 0.5 * shape
    return 0.5 + half if u > 0.0 else 0.5 - half


class MaskFeather:
    """掩码羽化器。

    参数
    ----
    radius: float
        羽化半径（像素，非负有限实数）。过渡带在轮廓两侧各延伸
        ``radius`` 像素，标称总带宽 ``band() == 2*radius``。
        ``radius == 0`` 时退化为硬边。
    curve: float
        坡度曲线参数，``[0, 1]`` 内的有限实数；``0`` 线性、``1``
        smoothstep，默认规格常用 ``0.5``。
    """

    def __init__(self, radius, curve):
        self._radius = _validate_radius(radius)
        self._curve = _validate_curve(curve)

    # ------------------------------------------------------------------
    # 基本属性
    # ------------------------------------------------------------------
    @property
    def radius(self):
        """羽化半径（float，像素）。"""
        return self._radius

    @property
    def curve(self):
        """坡度曲线参数（float，[0, 1]）。"""
        return self._curve

    def band(self):
        """标称过渡带宽（float，像素）：轮廓两侧各 ``radius``，故为 2r。"""
        return 2.0 * self._radius

    def slope_curve(self, u):
        """实例绑定的坡度曲线求值（输入坐标 u ∈ [-1, 1]）。"""
        return slope_curve_value(float(u), self._curve)

    # ------------------------------------------------------------------
    # 阶段一：距离变换
    # ------------------------------------------------------------------
    def distance_transform(self, mask):
        """返回与掩码同形的**无符号**欧氏距离场（嵌套 float 列表）。

        每个像素的值是到最近轮廓源点（4 邻域 0/1 跳变像素）的精确
        欧氏距离；轮廓像素为 0。掩码全同值（没有轮廓）时全部为 0.0。
        """
        foreground, height, width = _validate_mask(mask)
        sources = _boundary_sources(foreground, height, width)
        if not any(sources):
            return [[0.0 for _ in range(width)] for _ in range(height)]
        squared = _edt_squared(sources, height, width)
        return [
            [math.sqrt(squared[y * width + x]) for x in range(width)]
            for y in range(height)
        ]

    def distance(self, mask):
        """距离场（嵌套 float 列表）。

        与 :meth:`distance_transform` 相同的欧氏距离变换结果（无符号，
        轮廓处为 0）；权重管线内部按掩码类别补正负号。
        """
        return self.distance_transform(mask)

    # ------------------------------------------------------------------
    # 阶段二、三：尺度归一 + 坡度曲线 → 羽化覆盖场
    # ------------------------------------------------------------------
    def _coverage_flat(self, foreground, height, width):
        """计算扁平羽化覆盖权重（阶段 2+3），返回 list[float]。"""
        radius = self._radius
        curve = self._curve
        n = height * width

        # radius == 0：硬边退化，输出就是二值掩码本身（0.0/1.0）。
        if radius == 0.0:
            return [float(foreground[i]) for i in range(n)]

        sources = _boundary_sources(foreground, height, width)
        if not any(sources):
            # 没有轮廓：整幅同为前景则权重全 1，否则全 0。
            constant = 1.0 if foreground[0] else 0.0
            return [constant] * n

        squared = _edt_squared(sources, height, width)
        inv_r = 1.0 / radius
        weights = [0.0] * n
        for i in range(n):
            dist = math.sqrt(squared[i])
            # 有符号距离：前景为正、背景为负；轮廓源点 dist==0 → u==0。
            signed = dist if foreground[i] else -dist
            u = signed * inv_r
            if u > 1.0:
                u = 1.0
            elif u < -1.0:
                u = -1.0
            weights[i] = slope_curve_value(u, curve)
        return weights

    def weights(self, mask):
        """返回羽化覆盖权重场（与掩码同形的嵌套 float 列表）。

        这是距离变换 + 尺度归一 + 坡度曲线的直接产物：取值在 [0, 1]，
        轮廓像素逐像素精确为 0.5，远离轮廓的前景/背景分别平台为 1/0；
        半径越大过渡带越宽；半径为 0 时与二值硬边逐像素相等。
        不修改输入，重复调用结果逐位一致。
        """
        foreground, height, width = _validate_mask(mask)
        flat = self._coverage_flat(foreground, height, width)
        return [flat[y * width:(y + 1) * width] for y in range(height)]

    # ------------------------------------------------------------------
    # 阶段四：能量归一
    # ------------------------------------------------------------------
    def energy_normalize(self, grid):
        """把权重网格除以其 L1 能量（权重和），返回总和为 1 的新网格。

        输入可以是嵌套序列或扁平序列；空能量（全 0）时原样返回全 0
        网格，避免除零。不修改输入。
        """
        if isinstance(grid, (list, tuple)) and grid and \
                isinstance(grid[0], (list, tuple)):
            flat = [float(v) for row in grid for v in row]
            nested = True
        else:
            flat = [float(v) for v in grid]
            nested = False
        total = math.fsum(flat)
        if total == 0.0:
            normalized = [0.0] * len(flat)
        else:
            inv_total = 1.0 / total
            normalized = [v * inv_total for v in flat]
        if not nested:
            return normalized
        width = len(grid[0])
        return [normalized[y * width:(y + 1) * width]
                for y in range(len(grid))]

    def energy_weights(self, mask):
        """能量归一后的羽化权重场（嵌套 float），其权重和为 1（≤1e-12）。"""
        return self.energy_normalize(self.weights(mask))

    def weight_sum(self, mask):
        """能量归一化权重的总和（float）。

        即 ``sum(energy_weights(mask))``，能量归一后恒为 1（浮点舍入
        误差在 1e-12 以内）。未归一化覆盖场的 L1 能量见
        :meth:`coverage_energy`。
        """
        grid = self.energy_weights(mask)
        return math.fsum(math.fsum(row) for row in grid)

    def coverage_energy(self, mask):
        """未归一化羽化覆盖场的 L1 能量 ``sum(weights(mask))``（float）。"""
        grid = self.weights(mask)
        return math.fsum(math.fsum(row) for row in grid)
