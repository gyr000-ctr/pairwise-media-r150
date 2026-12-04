"""imgmatting 核心 API（仅 Python 标准库）。

算法概要
--------
1. **测地距离初值**：把图像的 RGB 差异当作路径代价，用多源 Dijkstra
   分别求出每个未知像素到已知前景、已知背景的测地距离 ``d_fg`` / ``d_bg``，
   初值取 ``d_bg / (d_bg + d_fg)``（不可达时退化为 0 / 1）。
2. **拉普拉斯精化**：以颜色亲和权 ``exp(-||Ip-Iq||^2 / sigma^2)`` 构造
   图拉普拉斯系统 ``(L + mu I) alpha = b``（已知像素作为 Dirichlet 边界），
   从测地初值出发用预条件共轭梯度迭代求解。
3. alpha 始终被夹紧到 ``[0, 1]``；已知前景 / 背景像素精确为 1 / 0。
"""

import heapq
import math

__all__ = [
    "Matting",
    "MattingError",
    "InvalidIterationError",
    "InvalidImageError",
    "InvalidTrimapError",
]

# 三分图标签
_LABEL_BG = 0
_LABEL_FG = 1
_LABEL_UNKNOWN = 2

# 测地距离边代价：sqrt(delta^2 + eps)，保证平移区域仍可走
_GEODESIC_EPS = 1e-6
# 拉普拉斯颜色亲和：exp(-delta^2 / sigma^2)，加保护下限保证连通
_AFFINITY_SIGMA2 = 0.02
_AFFINITY_FLOOR = 1e-9
# 数据项权重（把测地初值以很弱的方式保留在系统里，保证每个连通块可解）
_DATA_WEIGHT = 1e-3
# 收敛判据（归一化残差）
_TOL = 1e-12
# 与 0/1 的差距小于该值的 alpha 直接吸附到精确端点
_SNAP = 1e-12

_INF = float("inf")


class MattingError(ValueError):
    """imgmatting 参数错误的基类（同时是 ValueError）。"""


class InvalidIterationError(MattingError):
    """非法的迭代次数。"""


class InvalidImageError(MattingError):
    """非法的图像输入。"""


class InvalidTrimapError(MattingError):
    """非法的三分图输入。"""


# ---------------------------------------------------------------------------
# 输入校验
# ---------------------------------------------------------------------------
def _checked_number(value, what):
    """返回有限浮点数；否则抛出 ValueError，且拒绝 bool。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("%s must be a finite number" % what)
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("%s must be a finite number" % what)
    return number


def _validate_image(image):
    """校验并复制图像为 H×W×3 的浮点元组结构。"""
    if not isinstance(image, (list, tuple)) or len(image) == 0:
        raise InvalidImageError("invalid image: expected a non-empty 2D sequence")

    rows = []
    width = None
    for row in image:
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            raise InvalidImageError("invalid image: rows must be non-empty sequences")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise InvalidImageError("invalid image: all rows must have equal length")
        pixel_row = []
        for pixel in row:
            if not isinstance(pixel, (list, tuple)) or len(pixel) != 3:
                raise InvalidImageError("invalid image: pixels must be RGB triples")
            try:
                pixel_row.append(
                    (
                        _checked_number(pixel[0], "image channel"),
                        _checked_number(pixel[1], "image channel"),
                        _checked_number(pixel[2], "image channel"),
                    )
                )
            except ValueError as exc:
                raise InvalidImageError(str(exc)) from None
        rows.append(pixel_row)
    return rows


def _validate_trimap(trimap, height, width):
    """校验并复制三分图为 H×W 的整数标签（0=背景, 1=前景, 2=未知）。"""
    if not isinstance(trimap, (list, tuple)) or len(trimap) == 0:
        raise InvalidTrimapError("invalid trimap: expected a non-empty 2D sequence")
    if len(trimap) != height:
        raise InvalidTrimapError(
            "invalid trimap: height %d does not match image height %d"
            % (len(trimap), height)
        )

    labels = []
    for row in trimap:
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            raise InvalidTrimapError("invalid trimap: rows must be non-empty sequences")
        if len(row) != width:
            raise InvalidTrimapError(
                "invalid trimap: width %d does not match image width %d"
                % (len(row), width)
            )
        label_row = []
        for value in row:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise InvalidTrimapError(
                    "invalid trimap: labels must be integers 0, 1 or 2"
                )
            number = float(value)
            if not math.isfinite(number):
                raise InvalidTrimapError(
                    "invalid trimap: labels must be finite integers 0, 1 or 2"
                )
            if number != int(number) or int(number) not in (
                _LABEL_BG,
                _LABEL_FG,
                _LABEL_UNKNOWN,
            ):
                raise InvalidTrimapError(
                    "invalid trimap: labels must be integers 0, 1 or 2"
                )
            label_row.append(int(number))
        labels.append(label_row)

    return labels


# ---------------------------------------------------------------------------
# 测地距离
# ---------------------------------------------------------------------------
def _color_distance(first, second):
    dr = first[0] - second[0]
    dg = first[1] - second[1]
    db = first[2] - second[2]
    return dr * dr + dg * dg + db * db


def _geodesic_field(labels, colors, target_label):
    """多源 Dijkstra：每个像素到最近 target_label 已知像素的测地距离。

    只在未知像素之间传播；非目标已知像素视为屏障。未到达为 inf。
    """
    height = len(labels)
    width = len(labels[0])
    dist = [[_INF] * width for _ in range(height)]

    heap = []
    push = heapq.heappush
    for row in range(height):
        label_row = labels[row]
        dist_row = dist[row]
        for col in range(width):
            if label_row[col] == target_label:
                dist_row[col] = 0.0
                push(heap, (0.0, row, col))

    pop = heapq.heappop
    eps = _GEODESIC_EPS
    unknown = _LABEL_UNKNOWN
    while heap:
        distance, row, col = pop(heap)
        if distance > dist[row][col]:
            continue  # 过期堆元素
        color = colors[row][col]

        if row > 0 and labels[row - 1][col] == unknown:
            nd = distance + math.sqrt(
                eps + _color_distance(color, colors[row - 1][col])
            )
            if nd < dist[row - 1][col]:
                dist[row - 1][col] = nd
                push(heap, (nd, row - 1, col))
        if row + 1 < height and labels[row + 1][col] == unknown:
            nd = distance + math.sqrt(
                eps + _color_distance(color, colors[row + 1][col])
            )
            if nd < dist[row + 1][col]:
                dist[row + 1][col] = nd
                push(heap, (nd, row + 1, col))
        if col > 0 and labels[row][col - 1] == unknown:
            nd = distance + math.sqrt(
                eps + _color_distance(color, colors[row][col - 1])
            )
            if nd < dist[row][col - 1]:
                dist[row][col - 1] = nd
                push(heap, (nd, row, col - 1))
        if col + 1 < width and labels[row][col + 1] == unknown:
            nd = distance + math.sqrt(
                eps + _color_distance(color, colors[row][col + 1])
            )
            if nd < dist[row][col + 1]:
                dist[row][col + 1] = nd
                push(heap, (nd, row, col + 1))
    return dist


def _snap(value):
    """夹紧到 [0,1] 并把端点附近的值精确吸附到 0 / 1。"""
    if value <= _SNAP:
        return 0.0
    if value >= 1.0 - _SNAP:
        return 1.0
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _geodesic_alpha(labels, colors):
    """由测地距离构造 alpha 初值（已知像素精确为 1 / 0）。"""
    height = len(labels)
    width = len(labels[0])

    dist_bg = _geodesic_field(labels, colors, _LABEL_BG)
    dist_fg = _geodesic_field(labels, colors, _LABEL_FG)

    alpha = [[0.0] * width for _ in range(height)]
    for row in range(height):
        label_row = labels[row]
        alpha_row = alpha[row]
        bg_row = dist_bg[row]
        fg_row = dist_fg[row]
        for col in range(width):
            label = label_row[col]
            if label == _LABEL_FG:
                alpha_row[col] = 1.0
                continue
            if label == _LABEL_BG:
                alpha_row[col] = 0.0
                continue
            db = bg_row[col]
            df = fg_row[col]
            if db == _INF and df == _INF:
                value = 0.5
            elif db == _INF:
                value = 1.0
            elif df == _INF:
                value = 0.0
            elif db + df <= 0.0:
                value = 0.5
            else:
                value = db / (db + df)
            alpha_row[col] = _snap(value)
    return alpha


# ---------------------------------------------------------------------------
# 拉普拉斯系统
# ---------------------------------------------------------------------------
def _build_system(labels, colors, initial):
    """构造未知像素上的 (L + mu I) alpha = b。

    返回 ``(positions, rows, diagonal, rhs, guess)``：
    positions 为未知像素坐标，rows[i] 为 (未知邻居下标, 亲和权) 列表。
    """
    height = len(labels)
    width = len(labels[0])

    positions = []
    index_map = [[-1] * width for _ in range(height)]
    for row in range(height):
        label_row = labels[row]
        index_row = index_map[row]
        for col in range(width):
            if label_row[col] == _LABEL_UNKNOWN:
                index_row[col] = len(positions)
                positions.append((row, col))

    count = len(positions)
    rows = [[] for _ in range(count)]
    diagonal = [0.0] * count
    rhs = [0.0] * count
    guess = [0.0] * count

    sigma2 = _AFFINITY_SIGMA2
    floor = _AFFINITY_FLOOR
    mu = _DATA_WEIGHT

    for index, (row, col) in enumerate(positions):
        color = colors[row][col]
        label_row = labels[row]
        diag = mu
        base = mu * initial[row][col]
        row_edges = rows[index]
        row_index = index_map[row]

        neighbours = []
        if row > 0:
            neighbours.append((row - 1, col))
        if row + 1 < height:
            neighbours.append((row + 1, col))
        if col > 0:
            neighbours.append((row, col - 1))
        if col + 1 < width:
            neighbours.append((row, col + 1))

        for nr, nc in neighbours:
            weight = math.exp(-_color_distance(color, colors[nr][nc]) / sigma2)
            if weight < floor:
                weight = floor
            diag += weight
            neighbour_label = labels[nr][nc]
            if neighbour_label == _LABEL_UNKNOWN:
                row_edges.append((index_map[nr][nc], weight))
            elif neighbour_label == _LABEL_FG:
                base += weight  # 已知前景 alpha = 1
            # 已知背景 alpha = 0，对右端项无贡献
        diagonal[index] = diag
        rhs[index] = base
        guess[index] = initial[row][col]

    return positions, rows, diagonal, rhs, guess


def _pcg(rows, diagonal, rhs, guess, iters):
    """预条件共轭梯度，返回 (x, history, residual)。

    CG 在未夹紧的迭代点 ``x`` 上推进；每一步把 ``x`` 投影到 [0,1] 盒内得到
    候选解。候选解与 ``x`` 一致时直接复用 CG 残差（一次矩阵向量乘）；
    只有发生夹紧时才为候选解精确重算残差。全程保留“迄今最优”的可行候选，
    因此：

    * 返回的 alpha 一定在 [0,1]，``residual`` 即该 alpha 的真实残差；
    * ``history`` 是最优残差序列，长度恰为 ``iters``，严格单调不增；
    * 迭代数增大只是在同一轨迹上延长前缀，最优值必然不会变差。
    """
    count = len(guess)
    if count == 0:
        return [], [0.0] * iters, 0.0

    x = list(guess)

    scale = 0.0
    for value in rhs:
        scale += value * value
    scale = math.sqrt(scale / count)
    scale = 1.0 + scale

    def matvec(vector):
        result = [0.0] * count
        for i in range(count):
            total = diagonal[i] * vector[i]
            for j, weight in rows[i]:
                total -= weight * vector[j]
            result[i] = total
        return result

    def residual_norm(candidate):
        product = matvec(candidate)
        total = 0.0
        for i in range(count):
            value = rhs[i] - product[i]
            total += value * value
        return math.sqrt(total / count) / scale

    best = [_snap(value) for value in x]
    best_value = residual_norm(best)

    product = matvec(x)
    residual = [rhs[i] - product[i] for i in range(count)]

    z = [residual[i] / diagonal[i] for i in range(count)]
    direction = list(z)
    rz = 0.0
    for i in range(count):
        rz += residual[i] * z[i]

    history = []  # 第 0 步（测地初值）不计入迭代轨迹；iters 步至少有 iters 项

    for step_index in range(iters):
        if best_value <= _TOL:
            break

        product = matvec(direction)
        curvature = 0.0
        for i in range(count):
            curvature += direction[i] * product[i]

        if curvature <= 0.0:
            break

        coefficient = rz / curvature
        clamped = False
        candidate = [0.0] * count
        for i in range(count):
            x[i] += coefficient * direction[i]
            residual[i] -= coefficient * product[i]
            value = _snap(x[i])
            candidate[i] = value
            if value != x[i]:
                clamped = True

        if clamped:
            value = residual_norm(candidate)
        else:
            total = 0.0
            for i in range(count):
                total += residual[i] * residual[i]
            value = math.sqrt(total / count) / scale

        if value < best_value:
            best_value = value
            best = candidate
        history.append(best_value)
        if best_value <= _TOL:
            break

        z = [residual[i] / diagonal[i] for i in range(count)]
        rz_next = 0.0
        for i in range(count):
            rz_next += residual[i] * z[i]
        if rz == 0.0:
            break
        beta = rz_next / rz
        for i in range(count):
            direction[i] = z[i] + beta * direction[i]
        rz = rz_next

    # history 长度恰为 iters；已收敛 / 提前结束时用最优值补齐
    history.extend([best_value] * (iters - len(history)))
    return best, history, best_value


# ---------------------------------------------------------------------------
# 公共 API
# ---------------------------------------------------------------------------
class Matting:
    """三分图抠像求解器。"""

    def __init__(self, iters):
        if isinstance(iters, bool) or not isinstance(iters, int):
            raise InvalidIterationError(
                "invalid iteration count: expected a positive integer"
            )
        if iters <= 0:
            raise InvalidIterationError(
                "invalid iteration count: expected a positive integer, got %r"
                % (iters,)
            )
        self._iters = iters
        self._alpha = None
        self._labels = None
        self._history = []
        self._residual = 0.0

    # -- 内部 ---------------------------------------------------------------
    def _prepare(self, image, trimap):
        colors = _validate_image(image)
        height = len(colors)
        width = len(colors[0])
        labels = _validate_trimap(trimap, height, width)
        return labels, colors

    def _run(self, image, trimap):
        labels, colors = self._prepare(image, trimap)

        initial = _geodesic_alpha(labels, colors)
        positions, rows, diagonal, rhs, guess = _build_system(
            labels, colors, initial
        )

        solved, history, residual = _pcg(rows, diagonal, rhs, guess, self._iters)

        alpha = [[0.0] * len(labels[0]) for _ in range(len(labels))]
        for row in range(len(labels)):
            label_row = labels[row]
            alpha_row = alpha[row]
            for col in range(len(label_row)):
                label = label_row[col]
                if label == _LABEL_FG:
                    alpha_row[col] = 1.0
                elif label == _LABEL_BG:
                    alpha_row[col] = 0.0
        for (row, col), value in zip(positions, solved):
            alpha[row][col] = value

        self._alpha = alpha
        self._labels = labels
        self._history = history
        self._residual = residual
        return alpha

    # -- 公共 ---------------------------------------------------------------
    def geodesic(self, image, trimap):
        """返回由测地距离得到的 alpha 初值（list，形状与图像一致）。"""
        labels, colors = self._prepare(image, trimap)
        return _geodesic_alpha(labels, colors)

    def laplacian(self, image, trimap):
        """返回经拉普拉斯系统精化后的 alpha（等同 ``solve``）。"""
        return self.solve(image, trimap)

    def solve(self, image, trimap):
        """求解 alpha：测地初值 + 拉普拉斯精化，返回二维浮点列表。"""
        return self._run(image, trimap)

    def residual(self):
        """最近一次求解的归一化残差（float）；未求解时为 0.0。"""
        return float(self._residual)

    def history(self):
        """最近一次求解每一步的残差（单调不增，长度等于迭代次数）。"""
        return list(self._history)

    def alpha(self):
        """最近一次求解得到的 alpha 副本；未求解时抛 ValueError。"""
        if self._alpha is None:
            raise MattingError("alpha is not available before solve()")
        return [row[:] for row in self._alpha]

    def composite(self, image):
        """用最近一次 alpha 把图像合成回去（已知区域保持原色）。"""
        if self._alpha is None:
            raise MattingError("solve() must be called before composite()")
        colors = _validate_image(image)
        height = len(colors)
        width = len(colors[0])
        if height != len(self._alpha) or width != len(self._alpha[0]):
            raise InvalidImageError("invalid image: shape differs from solved image")

        mean_fg = _mean_color(colors, self._labels, _LABEL_FG)
        mean_bg = _mean_color(colors, self._labels, _LABEL_BG)

        result = []
        for row in range(height):
            output_row = []
            label_row = self._labels[row]
            alpha_row = self._alpha[row]
            for col in range(width):
                label = label_row[col]
                value = alpha_row[col]
                if label == _LABEL_FG or label == _LABEL_BG:
                    output_row.append(tuple(colors[row][col]))
                    continue
                fg = mean_fg if mean_fg is not None else colors[row][col]
                bg = mean_bg if mean_bg is not None else colors[row][col]
                output_row.append(
                    (
                        value * fg[0] + (1.0 - value) * bg[0],
                        value * fg[1] + (1.0 - value) * bg[1],
                        value * fg[2] + (1.0 - value) * bg[2],
                    )
                )
            result.append(output_row)
        return result

    def apply(self, image):
        """``composite`` 的别名。"""
        return self.composite(image)


def _mean_color(colors, labels, target):
    total_r = total_g = total_b = 0.0
    count = 0
    for row in range(len(labels)):
        label_row = labels[row]
        color_row = colors[row]
        for col in range(len(label_row)):
            if label_row[col] == target:
                pixel = color_row[col]
                total_r += pixel[0]
                total_g += pixel[1]
                total_b += pixel[2]
                count += 1
    if count == 0:
        return None
    return (total_r / count, total_g / count, total_b / count)
