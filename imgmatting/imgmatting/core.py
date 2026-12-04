"""imgmatting 核心 API（初始未实现，仅标准库）。"""


class Matting:
    def __init__(self, iters):
        """构造"""
        raise NotImplementedError

    def solve(self, image, trimap):
        """求解"""
        raise NotImplementedError

    def residual(self):
        """残差"""
        raise NotImplementedError
