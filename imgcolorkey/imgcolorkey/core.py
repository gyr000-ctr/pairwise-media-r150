"""色键去背核心实现（仅 Python 标准库）。

处理管线：
  1. alpha  —— 按 RGB 色彩空间欧氏距离生成解析 alpha：
                  d = sqrt((r-kr)^2 + (g-kg)^2 + (b-kb)^2)
                  alpha = min(1, d / tol)        （钳制到 [0, 1]）
  2. spill  —— 溢色抑制：键色主导通道向非主导通道中性化，
               按 (1-alpha) 混合，透明区（alpha=0）键色色调被完全清除。
  3. refine —— 边缘细化：仅边缘像素做 3x3 邻域均值，内部像素
               （alpha 恰为 0/1 且邻居同值）逐位保持解析式结果，
               细化后不存在相邻的硬 0/1 对，因此无锯齿。
  4. apply  —— 组合以上三步，输出 RGBA。
"""

import math


class ColorKeyError(ValueError):
    """色键相关错误的基类（本身即 ValueError）。"""


class InvalidKeyColorError(ColorKeyError):
    """非法键色：不是长度为 3 的有限实数序列。"""


class InvalidToleranceError(ColorKeyError):
    """非法容差：不是正的有限实数。"""


class InvalidImageError(ColorKeyError):
    """非法图像：非空矩形二维结构，像素须为 3 个有限实数。"""


def _is_finite_real(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def _validate_key(key):
    if not isinstance(key, (tuple, list)) or len(key) != 3:
        raise InvalidKeyColorError(
            "key color must be a sequence of exactly 3 real numbers")
    if not all(_is_finite_real(c) for c in key):
        raise InvalidKeyColorError(
            "key color channels must be finite real numbers")
    return (float(key[0]), float(key[1]), float(key[2]))


def _validate_tol(tol):
    if not isinstance(tol, (int, float)) or not math.isfinite(tol) \
            or tol <= 0:
        raise InvalidToleranceError(
            "tolerance must be a positive finite real number")
    return float(tol)


def _validate_image(image):
    if not isinstance(image, (tuple, list)) or len(image) == 0:
        raise InvalidImageError(
            "image must be a non-empty 2D sequence of pixels")
    rows = []
    width = None
    for row in image:
        if not isinstance(row, (tuple, list)) or len(row) == 0:
            raise InvalidImageError(
                "each image row must be a non-empty sequence of pixels")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise InvalidImageError("image rows must have equal width")
        out_row = []
        for pixel in row:
            if not isinstance(pixel, (tuple, list)) or len(pixel) != 3:
                raise InvalidImageError(
                    "each pixel must be a sequence of exactly 3 channels")
            if not all(_is_finite_real(c) for c in pixel):
                raise InvalidImageError(
                    "pixel channels must be finite real numbers")
            out_row.append((float(pixel[0]), float(pixel[1]),
                            float(pixel[2])))
        rows.append(out_row)
    return rows, len(rows), width


class ColorKey:
    """色键去背器。

    参数
    ----
    key: (r, g, b) 键色，每个通道为有限实数。
    tol: 色彩距离容差，正的有限实数；距离为 0 时完全透明，
         距离 >= tol 时完全不透明。
    """

    def __init__(self, key, tol):
        self._key = _validate_key(key)
        self._tol = _validate_tol(tol)

        # 键色主导通道（取键色最大分量对应的通道）；
        # 灰/白键色没有主导通道，此时无彩色溢色可抑制。
        kr, kg, kb = self._key
        k_max = max(kr, kg, kb)
        self._dominant = [i for i in range(3) if self._key[i] == k_max]
        self._neutral = [i for i in range(3) if self._key[i] != k_max]

    # ------------------------------------------------------------------
    # 第一步：解析 alpha
    # ------------------------------------------------------------------
    def _alpha_grid(self, image):
        """返回与 image 同形的 alpha 二维列表（float）。"""
        kr, kg, kb = self._key
        inv_tol = 1.0 / self._tol
        sqrt = math.sqrt
        grid = []
        for row in image:
            out = []
            for r, g, b in row:
                dr = r - kr
                dg = g - kg
                db = b - kb
                dist = sqrt(dr * dr + dg * dg + db * db)
                a = dist * inv_tol
                if a > 1.0:
                    a = 1.0
                elif a < 0.0:
                    a = 0.0
                out.append(a)
            grid.append(out)
        return grid

    def alpha(self, image):
        """按色彩距离生成 alpha 遮罩（二维 float 列表）。"""
        rows, _, _ = _validate_image(image)
        return self._alpha_grid(rows)

    # ------------------------------------------------------------------
    # 第二步：溢色抑制
    # ------------------------------------------------------------------
    def _spill_row(self, row, alpha_row):
        """对一行像素做溢色抑制，返回 RGB 二维行。"""
        dominant = self._dominant
        neutral = self._neutral
        out_row = []
        for idx, (r, g, b) in enumerate(row):
            a = alpha_row[idx]
            if a >= 1.0 or not neutral:
                # 完全不透明，或键色无彩色主导通道（灰/白键色）：原样保留。
                out_row.append((r, g, b))
                continue
            channels = [r, g, b]
            neutral_level = max(channels[i] for i in neutral)
            weight = 1.0 - a
            for c in dominant:
                v = channels[c]
                # 只抑制超出中性水平的键色分量（只减不增）；a=0 时主导
                # 通道被完全拉到中性水平，键色色调被彻底清除。
                target = v if v <= neutral_level else neutral_level
                channels[c] = a * v + weight * target
            out_row.append((channels[0], channels[1], channels[2]))
        return out_row

    def spill(self, image):
        """返回溢色抑制后的 RGB 图像（不修改输入）。"""
        rows, _, _ = _validate_image(image)
        alpha_grid = self._alpha_grid(rows)
        return [self._spill_row(row, alpha_grid[y])
                for y, row in enumerate(rows)]

    # ------------------------------------------------------------------
    # 第三步：边缘细化
    # ------------------------------------------------------------------
    def refine(self, image):
        """边缘细化 alpha。

        仅对边缘像素（alpha 为分数，或与硬 0/1 边界相邻）做 3x3
        邻域均值；内部像素逐位保持解析 alpha。细化后任意 4-邻域
        都不会出现相邻的硬 0/1 对，消除锯齿阶梯。
        """
        rows, height, width = _validate_image(image)
        alpha = self._alpha_grid(rows)
        return self._refine_grid(alpha, height, width)

    @staticmethod
    def _refine_grid(alpha, height, width):
        # 标记边缘像素：自身为分数 alpha，或与取值不同的硬边界相邻。
        edge = bytearray(height * width)
        for y in range(height):
            row = alpha[y]
            up = alpha[y - 1] if y > 0 else None
            down = alpha[y + 1] if y + 1 < height else None
            base = y * width
            for x in range(width):
                a = row[x]
                if 0.0 < a < 1.0:
                    edge[base + x] = 1
                    continue
                if (x > 0 and row[x - 1] != a) or \
                   (x + 1 < width and row[x + 1] != a) or \
                   (up is not None and up[x] != a) or \
                   (down is not None and down[x] != a):
                    edge[base + x] = 1

        refined = [row[:] for row in alpha]
        for y in range(height):
            row = alpha[y]
            out = refined[y]
            up = alpha[y - 1] if y > 0 else None
            down = alpha[y + 1] if y + 1 < height else None
            base = y * width
            for x in range(width):
                if not edge[base + x]:
                    continue
                total = row[x]
                count = 1
                if x > 0:
                    total += row[x - 1]
                    count += 1
                if x + 1 < width:
                    total += row[x + 1]
                    count += 1
                if up is not None:
                    total += up[x]
                    count += 1
                    if x > 0:
                        total += up[x - 1]
                        count += 1
                    if x + 1 < width:
                        total += up[x + 1]
                        count += 1
                if down is not None:
                    total += down[x]
                    count += 1
                    if x > 0:
                        total += down[x - 1]
                        count += 1
                    if x + 1 < width:
                        total += down[x + 1]
                        count += 1
                out[x] = total / count
        return refined

    # ------------------------------------------------------------------
    # 组合管线：去背
    # ------------------------------------------------------------------
    def apply(self, image):
        """完整去背，返回 RGBA 二维列表（输入不被修改）。"""
        rows, height, width = _validate_image(image)
        alpha_grid = self._alpha_grid(rows)
        refined = self._refine_grid(alpha_grid, height, width)
        result = []
        for y, row in enumerate(rows):
            spill_row = self._spill_row(row, alpha_grid[y])
            alpha_row = refined[y]
            result.append([
                (spill_row[x][0], spill_row[x][1], spill_row[x][2],
                 alpha_row[x])
                for x in range(width)
            ])
        return result
