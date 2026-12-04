"""imgtrimap 核心 API（初始未实现，仅标准库）。"""


class Trimap:
    def __init__(self, r_erode, r_dilate):
        """构造"""
        raise NotImplementedError

    def build(self, mask):
        """生成"""
        raise NotImplementedError

    def band(self, mask):
        """未知带"""
        raise NotImplementedError
