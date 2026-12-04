# imghairmask

## 题面（可直接粘贴）

发丝掩码（脊线检测 + 方向场 + 细粒度 alpha）。约束：必须用脊线响应检测发丝并按方向场做细粒度 alpha，alpha 与逐像素响应 ≤1e-9；方向场必须连续的（相邻方向差有上界，可测）；背景区 alpha 必须为 0（可测）；响应阈值提高时检出像素数单调不增（可测）；1 万像素不超过 900 ms；非法尺度与非法阈值可区分报错。 工作目录为仓库内的 imghairmask/。 验收：cd imghairmask && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imghairmask && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
