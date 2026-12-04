# imgcolorkey

## 题面（可直接粘贴）

色键去背（色空间距离 + 溢色抑制 + 边缘细化）。约束：必须按色彩距离生成 alpha 并做溢色抑制，alpha 与解析式 ≤1e-9；透明区必须清除溢色（可测）；边缘必须做细化且不产生锯齿（可测）；键色为图像外颜色时 alpha 必须全 1（可测）；10 万像素不超过 800 ms；非法键色与非法容差可区分报错。 工作目录为仓库内的 imgcolorkey/。 验收：cd imgcolorkey && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgcolorkey && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
