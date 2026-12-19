# musicflow

将同一首曲子的 PDF 乐谱、MusicXML/MXL 乐谱和演奏录音合成为谱面与录音同步的 MP4 视频。

- `switch` 从原始 PDF 裁切谱行，按演奏顺序切换显示；所有谱行按同一比例缩放。
- `flow` 用 Verovio 生成连续谱面，让谱面滚动经过固定的阅读线。

两种模式共用同一条演奏路线，并以原录音为时间基准。输入、校正和视频参数都写在
YAML 输入卡片里，命令行只接收卡片路径。

## 安装与运行

使用 `uv` 安装 Python 3.12，并确保能通过 `PATH` 调用 FFmpeg。运行验收测试还需要 ffprobe。
Verovio 和 resvg 随 Python 依赖一并安装，视频编码在 CPU 上完成。

在仓库根目录运行以下 PowerShell 命令。

```powershell
uv sync
uv run musicflow analyze test_cases/case1/card.yaml
uv run musicflow render test_cases/case1/card.yaml
uv run musicflow batch test_cases
```

`render` 按卡片里的 `modes` 输出 `<out_dir>/<PDF 文件名>.<mode>.mp4`，`analyze` 只做分析并写出
`report.json`。`batch` 读取每个案例目录下的 `card.yaml`，按各自的卡片输出。
`test_cases/case1` 到 `case4` 都带有卡片；`card.yaml` 可以复制到新的输入目录后直接修改。

## 输入卡片

卡片中的 `pdf`、`audio`、`symbolic` 必填，路径相对卡片所在目录解析。其余字段都有默认值：

```yaml
pdf: case1.pdf
audio: case1.mp3
symbolic: case1.mxl

modes: [switch, flow]
preview: null
workdir: build/case1
out_dir: build
debug_images: false

video:
  width: 1920
  height: 1080
  fps: 30
  background: "#FAF8F1"
  line_color: "#287D9F"
  line_x_ratio: 0.35
  line_width: 3
  content_height_ratio: 0.75

route:
  spans: [[1, 2]]
anchors:
  anchors: [[0.0, 0.0], [8.0, 4.0]]
staffs:
  systems: [[1, 1, 2]]
```

- `content_height_ratio` 控制谱面高度占画面的比例；`flow` 用它决定谱面高度，`switch` 用它限制
  最大高度。
- `preview` 只渲染前 N 秒；`debug_images` 让分析生成 PDF 检测调试图。
- `workdir` 和 `out_dir` 相对运行命令时的当前目录解析；`workdir` 默认是 `build/<PDF 文件名>`。
- `route` 按演奏顺序列出小节范围；`staffs` 指定 PDF 谱行对应的小节范围。
- `anchors` 指定演奏谱位（四分音符）对应的录音时间（秒）。
- 未列出的校正项不做人工覆盖。`report.json` 记录检查结果、阶段耗时和待确认问题。

## 测试与验收

```powershell
uv run pytest
uv run ruff check .
uv run pytest tools/acceptance.py -s --log-cli-level=INFO
```

验收测试将四个案例分别以两种模式渲染为 1080p、每秒 30 帧的视频。加上 `-k case4` 可单独运行
第四个案例。验收产物保存在 `build/acceptance/`。

[设计](doc/design.md) · [需求](doc/PLAN.md) · [测试数据与许可](doc/TEST_DATA.md) · [验收记录](doc/ACCEPTANCE.md)
