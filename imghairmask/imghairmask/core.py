"""imghairmask 核心 API（初始未实现，仅标准库）。"""


class HairMask:
    def __init__(self, scales, thresh):
        """构造"""
        raise NotImplementedError

    def ridge(self, image):
        """脊线"""
        raise NotImplementedError

    def alpha(self, image):
        """alpha"""
        raise NotImplementedError
