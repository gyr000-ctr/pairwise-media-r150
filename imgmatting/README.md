# imgmatting

## 题面（可直接粘贴）

抠像（三分图 + 测地距离 + 拉普拉斯求解）。约束：必须用测地距离估初值并用拉普拉斯系统精化 alpha，alpha 必须在 [0,1]（逐像素可测）；纯前景与纯背景必须精确为 1 与 0（≤1e-12）；迭代增加时残差单调下降（可测）；合成回原图后前景区误差 ≤1e-6（可测）；1 万像素不超过 900 ms；非法三分图与非法迭代数可区分报错。 工作目录为仓库内的 imgmatting/。 验收：cd imgmatting && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgmatting && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
