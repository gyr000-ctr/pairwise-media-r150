"""发丝掩码：脊线检测 + 方向场 + 细粒度 alpha（仅使用 Python 标准库）。

流水线
------
1. 由图像梯度构造结构张量（structure tensor），盒式滤波平滑后得到
   局部方向场 theta（模 pi 的无向方向）；对各向同性/零梯度等方向
   无定义的像素按邻域置信度扩散填充，再做模 pi 的 Gauss-Seidel
   松弛，保证相邻像素方向差有上界（上界由 ``orientation_error`` 实测）。
2. 在多个尺度上对图像做盒式平滑并求 Hessian，沿方向场给出的脊线
   法线方向 n=(cos theta, sin theta) 取方向二阶导 D_nn 作为脊线
   曲率（亮脊取 -D_nn，暗脊取 +D_nn），多尺度取最大后按全局
   最大值归一化到 [0, 1]——检出与细粒度 alpha 均由方向场驱动。
3. 以阈值做检出掩码：低于阈值的背景像素响应与 alpha 一律置 0；
   检出像素的细粒度 alpha 与逐像素脊线响应取完全相同的浮点值
   （|alpha - response| == 0 <= 1e-9）。

只依赖标准库（math）。
"""

import math

__all__ = [
    "HairMask",
    "HairMaskError",
    "ScaleError",
    "ThresholdError",
    "ImageError",
]


class HairMaskError(ValueError):
    """发丝掩码相关错误的基类（仍是 ValueError）。"""


class ScaleError(HairMaskError):
    """非法尺度参数。"""


class ThresholdError(HairMaskError):
    """非法响应阈值。"""


class ImageError(HairMaskError):
    """非法输入图像。"""


def _is_real_number(value):
    # bool 是 int 的子类，显式排除布尔值，避免 True 被当成尺度/阈值。
    if isinstance(value, bool):
        return False
    return isinstance(value, (int, float))


class HairMask:
    def __init__(self, scales, thresh):
        """初始化发丝掩码器。

        参数
        ----
        scales: 非空序列，元素为正实数（脊线检测尺度，像素半径）。
        thresh: 正实数，脊线响应检出阈值（响应归一化到 [0, 1]）。

        非法尺度抛 ``ScaleError``，非法阈值抛 ``ThresholdError``，
        两者均为 ``ValueError`` 子类但类型可区分。
        """
        if not isinstance(scales, (list, tuple)) or len(scales) == 0:
            raise ScaleError("scales 必须是非空 list/tuple")
        radii = []
        for s in scales:
            if not _is_real_number(s) or not math.isfinite(s) or s <= 0:
                raise ScaleError("尺度必须是正的有限数值，得到 %r" % (s,))
            r = int(s)
            if r < 1:
                r = 1
            if r not in radii:
                radii.append(r)
        if not _is_real_number(thresh) or not math.isfinite(thresh) or thresh <= 0:
            raise ThresholdError("thresh 必须是正的有限数值，得到 %r" % (thresh,))

        self.scales = radii
        self.thresh = float(thresh)
        self._detected = 0

    # ------------------------------------------------------------------
    # 输入校验
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_image(image):
        """校验灰度图（list[list[实数]]），返回 (h, w, 扁平 float 数组)。"""
        if not isinstance(image, list) or len(image) == 0:
            raise ImageError("图像必须是非空 list[list[float]]")
        first = image[0]
        if not isinstance(first, list) or len(first) == 0:
            raise ImageError("图像行必须是非空 list")
        h = len(image)
        w = len(first)
        flat = [0.0] * (h * w)
        for y, row in enumerate(image):
            if not isinstance(row, list) or len(row) != w:
                raise ImageError("图像各行长度必须一致（矩形栅格）")
            base = y * w
            for x, value in enumerate(row):
                if not _is_real_number(value) or not math.isfinite(value):
                    raise ImageError(
                        "像素值必须是有限实数，位置 (%d,%d) 得到 %r" % (y, x, value)
                    )
                flat[base + x] = float(value)
        return h, w, flat

    # ------------------------------------------------------------------
    # 基础滤波原语（零填充、可分离盒式滤波，O(N)）
    # ------------------------------------------------------------------
    @staticmethod
    def _box_blur(flat, h, w, radius):
        """零填充可分离盒式滤波，半径 radius，返回新数组。"""
        win = 2 * radius + 1
        tmp = [0.0] * (h * w)
        out = [0.0] * (h * w)
        # 水平方向
        for y in range(h):
            base = y * w
            acc = 0.0
            end = radius + 1
            if end > w:
                end = w
            for k in range(end):
                acc += flat[base + k]
            for x in range(w):
                tmp[base + x] = acc / win
                remove = x - radius
                if remove >= 0:
                    acc -= flat[base + remove]
                add = x + radius + 1
                if add < w:
                    acc += flat[base + add]
        # 垂直方向
        for x in range(w):
            acc = 0.0
            end = radius + 1
            if end > h:
                end = h
            for k in range(end):
                acc += tmp[k * w + x]
            for y in range(h):
                out[y * w + x] = acc / win
                remove = y - radius
                if remove >= 0:
                    acc -= tmp[remove * w + x]
                add = y + radius + 1
                if add < h:
                    acc += tmp[add * w + x]
        return out

    # ------------------------------------------------------------------
    # 方向场
    # ------------------------------------------------------------------
    @staticmethod
    def _orientation_field(flat, h, w, smooth_radius):
        """结构张量方向场，保证连续性（相邻方向差有实测上界）。

        步骤：
        1. 逐像素结构张量并盒式平滑，得到空间上平滑的张量场；
        2. 各向异性置信度低的像素（近各向同性/零梯度，方向无定义）
           标记为未知，按置信度从邻域扩散填充，填充时在 theta+k*pi
           中取与邻域最接近者（方向模 pi）；
        3. 全场 Gauss-Seidel 松弛：每个像素取 theta+k*pi 中最接近
           四邻域均值者，逐次压缩相邻方向差，得到连续标量场。
        """
        n = h * w
        jxx = [0.0] * n
        jyy = [0.0] * n
        jxy = [0.0] * n
        pi = math.pi
        # 一阶梯度（零填充中心差分），逐像素构造结构张量
        for y in range(h):
            base = y * w
            up = base - w
            down = base + w
            for x in range(w):
                idx = base + x
                left = idx - 1 if x > 0 else -1
                right = idx + 1 if x + 1 < w else -1
                gx = (flat[right] if right >= 0 else 0.0) - (
                    flat[left] if left >= 0 else 0.0
                )
                gy = (flat[down] if down < n else 0.0) - (
                    flat[up] if up >= 0 else 0.0
                )
                jxx[idx] = gx * gx
                jyy[idx] = gy * gy
                jxy[idx] = gx * gy
        if smooth_radius > 0:
            jxx = HairMask._box_blur(jxx, h, w, smooth_radius)
            jyy = HairMask._box_blur(jyy, h, w, smooth_radius)
            jxy = HairMask._box_blur(jxy, h, w, smooth_radius)

        # 主轴方向 theta = 0.5*atan2(2Jxy, Jxx-Jyy)，置信度 = 各向异性强度
        field = [0.0] * n
        confidence = [0.0] * n
        max_conf = 0.0
        for idx in range(n):
            conf = math.hypot(jxx[idx] - jyy[idx], 2.0 * jxy[idx])
            confidence[idx] = conf
            if conf > max_conf:
                max_conf = conf
            field[idx] = 0.5 * math.atan2(2.0 * jxy[idx], jxx[idx] - jyy[idx])

        # 低置信度像素方向无定义，标记后由高置信度邻域扩散填充
        eps = 1e-6 * max_conf if max_conf > 0.0 else 0.0
        known = [confidence[idx] > eps for idx in range(n)]
        if not all(known):
            if not any(known):
                # 整幅图无方向信息（如常数图）：方向场统一为 0
                return [0.0] * n
            for _ in range(max(h, w)):
                progress = False
                for y in range(h):
                    base = y * w
                    for x in range(w):
                        idx = base + x
                        if known[idx]:
                            continue
                        best_conf = -1.0
                        ref = 0.0
                        if x > 0 and known[idx - 1] and confidence[idx - 1] > best_conf:
                            best_conf, ref = confidence[idx - 1], field[idx - 1]
                        if x + 1 < w and known[idx + 1] and confidence[idx + 1] > best_conf:
                            best_conf, ref = confidence[idx + 1], field[idx + 1]
                        if y > 0 and known[idx - w] and confidence[idx - w] > best_conf:
                            best_conf, ref = confidence[idx - w], field[idx - w]
                        if y + 1 < h and known[idx + w] and confidence[idx + w] > best_conf:
                            best_conf, ref = confidence[idx + w], field[idx + w]
                        if best_conf >= 0.0:
                            theta = field[idx]
                            k = int(round((ref - theta) / pi))
                            field[idx] = theta + k * pi
                            confidence[idx] = best_conf
                            known[idx] = True
                            progress = True
                if all(known) or not progress:
                    break

        # Gauss-Seidel 模 pi 松弛：对齐到邻域均值后取平均位置，
        # 相邻方向差在每轮松弛中单调不增，方向场趋于连续。
        for _ in range(10):
            for y in range(h):
                base = y * w
                for x in range(w):
                    idx = base + x
                    acc = 0.0
                    cnt = 0
                    if x > 0:
                        acc += field[idx - 1]
                        cnt += 1
                    if x + 1 < w:
                        acc += field[idx + 1]
                        cnt += 1
                    if y > 0:
                        acc += field[idx - w]
                        cnt += 1
                    if y + 1 < h:
                        acc += field[idx + w]
                        cnt += 1
                    ref = acc / cnt
                    theta = field[idx]
                    k = int(round((ref - theta) / pi))
                    aligned = theta + k * pi
                    field[idx] = 0.5 * (aligned + ref)
        return field

    @staticmethod
    def _adjacent_error(field, h, w):
        """相邻像素方向差的最大值（无上相邻对时返回 0.0）。"""
        worst = 0.0
        for y in range(h):
            base = y * w
            for x in range(w):
                idx = base + x
                if x + 1 < w:
                    d = abs(field[idx] - field[idx + 1])
                    if d > worst:
                        worst = d
                if y + 1 < h:
                    d = abs(field[idx] - field[idx + w])
                    if d > worst:
                        worst = d
        return worst

    # ------------------------------------------------------------------
    # 脊线响应
    # ------------------------------------------------------------------
    @staticmethod
    def _ridge_strength(flat, h, w, field):
        """沿方向场法线方向的二阶导作为逐像素脊线曲率强度。

        方向场 theta 是结构张量主轴（梯度/脊线法线）方向，取
        n=(cos theta, sin theta)，方向二阶导
        ``D_nn = Hxx c^2 + 2 Hxy cs + Hyy s^2``。
        亮脊（法线方向凹）D_nn 强负取 -D_nn；暗脊 D_nn 强正取
        +D_nn，统一取 max(D_nn, -D_nn, 0)。
        """
        n = h * w
        strength = [0.0] * n
        for idx in range(n):
            y = idx // w
            x = idx - y * w
            c = flat[idx]
            il = idx - 1 if x > 0 else -1
            ir = idx + 1 if x + 1 < w else -1
            iu = idx - w if y > 0 else -1
            id_ = idx + w if y + 1 < h else -1
            ixx = (flat[il] if il >= 0 else 0.0) - 2.0 * c + (
                flat[ir] if ir >= 0 else 0.0
            )
            iyy = (flat[iu] if iu >= 0 else 0.0) - 2.0 * c + (
                flat[id_] if id_ >= 0 else 0.0
            )
            # 混合二阶导
            ixy = 0.0
            if id_ >= 0:
                ixy += (flat[id_ + 1] if x + 1 < w else 0.0)
                ixy -= (flat[id_ - 1] if x > 0 else 0.0)
            if iu >= 0:
                ixy -= (flat[iu + 1] if x + 1 < w else 0.0)
                ixy += (flat[iu - 1] if x > 0 else 0.0)
            ixy *= 0.25
            theta = field[idx]
            ct = math.cos(theta)
            st = math.sin(theta)
            d_nn = ixx * ct * ct + 2.0 * ixy * ct * st + iyy * st * st
            r = d_nn if d_nn > 0.0 else -d_nn
            if r < 0.0:
                r = 0.0
            strength[idx] = r
        return strength

    def _analyze(self, image):
        """完整分析，返回 (response_2d, orientation_2d, error, count)。

        response_2d 即细粒度 alpha：背景为 0，检出像素等于归一化
        脊线响应，二者共享同一批浮点值。
        """
        h, w, flat = self._validate_image(image)
        n = h * w

        # 1) 方向场（结构张量平滑半径取最大尺度）
        field = self._orientation_field(flat, h, w, max(self.scales))
        error = self._adjacent_error(field, h, w)

        # 2) 多尺度脊线响应：原始 Hessian + 各尺度平滑后 Hessian，
        #    曲率均沿方向场法线方向计算，逐点取最大
        response = self._ridge_strength(flat, h, w, field)
        for radius in self.scales:
            blurred = self._box_blur(flat, h, w, radius)
            candidate = self._ridge_strength(blurred, h, w, field)
            for idx in range(n):
                if candidate[idx] > response[idx]:
                    response[idx] = candidate[idx]

        # 3) 归一化到 [0, 1]
        peak = 0.0
        for value in response:
            if value > peak:
                peak = value
        if peak > 0.0:
            for idx in range(n):
                response[idx] = response[idx] / peak

        # 4) 阈值检出：背景严格置 0，alpha 与响应取相同浮点值
        thresh = self.thresh
        count = 0
        for idx in range(n):
            if response[idx] < thresh:
                response[idx] = 0.0
            else:
                count += 1
        self._detected = count

        response_2d = [response[y * w:(y + 1) * w] for y in range(h)]
        orientation_2d = [field[y * w:(y + 1) * w] for y in range(h)]
        return response_2d, orientation_2d, float(error), count

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------
    def ridge(self, image):
        """脊线响应栅格（list[list[float]]），背景像素为 0.0。"""
        response, _, _, _ = self._analyze(image)
        return response

    def alpha(self, image):
        """细粒度 alpha 栅格（list[list[float]]），取值与脊线响应完全一致。"""
        response, _, _, _ = self._analyze(image)
        return response

    def orientation(self, image):
        """连续方向场（list[list[float]]，弧度，解卷绕后的标量角）。"""
        _, orientation_2d, _, _ = self._analyze(image)
        return orientation_2d

    def orientation_error(self, image):
        """方向场相邻像素最大方向差（float），即连续性上界的实测值。"""
        _, _, error, _ = self._analyze(image)
        return error

    def detected(self):
        """最近一次分析的检出像素数；未分析过时为 0。"""
        return int(self._detected)
