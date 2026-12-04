"""imgmaskfeather 核心 API（初始未实现，仅标准库）。"""


class MaskFeather:
    def __init__(self, radius, curve):
        """构造"""
        raise NotImplementedError

    def weights(self, mask):
        """权重"""
        raise NotImplementedError

    def distance(self, mask):
        """距离"""
        raise NotImplementedError
