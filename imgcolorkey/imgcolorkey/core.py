"""imgcolorkey 核心 API（初始未实现，仅标准库）。"""


class ColorKey:
    def __init__(self, key, tol):
        """构造"""
        raise NotImplementedError

    def alpha(self, image):
        """alpha"""
        raise NotImplementedError

    def apply(self, image):
        """去背"""
        raise NotImplementedError
