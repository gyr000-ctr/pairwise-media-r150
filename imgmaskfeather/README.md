# imgmaskfeather

## 题面（可直接粘贴）

掩码羽化（距离变换 + 坡度曲线 + 能量归一）。约束：必须用距离变换生成羽化权重并套用坡度曲线，羽化后权重和为 1（≤1e-12）；边界处必须为 0.5（逐像素可测）；羽化半径增大时过渡带宽单调增（可测）；半径 0 时必须退化为硬边（可测）；10 万像素不超过 800 ms；非法半径与非法曲线参数可区分报错。 工作目录为仓库内的 imgmaskfeather/。 验收：cd imgmaskfeather && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgmaskfeather && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
