# CaptionMill

CaptionMill 是一个在本地批量提取视频硬字幕的工具。它读取用户选择的视频目录，
通过 OCR 将画面中的字幕转换为带时间戳的 JSON 和 SRT，并为每个视频保存可移植的
原数据。输出可继续用于全文检索、RAG、数据分析或其他程序；本项目本身不负责视频检索。

## 核心能力

- 单视频处理和目录递归批处理；
- 保留输入目录层级，输出到用户指定的独立目录；
- 使用 FFmpeg 读取视频、定时采样并裁剪字幕区域；
- 使用 RapidOCR 和 ONNX Runtime 在本地识别中文字幕；
- 合并文字框、去除重复帧并恢复字幕开始和结束时间；
- 可选使用阿里云百炼复核低置信度字幕；
- 使用 SQLite 保存任务清单、成功状态和失败原因；
- 使用多进程并发处理，适合本地批量运行；
- 采用临时目录和原子发布，失败或停机不会把半成品标记为成功；
- 支持清理旧结果并重新执行指定任务；
- 提供只在本机访问的 Web 页面，兼容 macOS 和 Windows。

## 工作流程

```text
选择输入目录和输出目录
        ↓
递归扫描视频并建立任务清单
        ↓
多个工作进程分别读取视频
        ↓
采样画面 → 裁剪字幕区 → OCR
        ↓
低置信度字幕可选交给百炼复核
        ↓
合并字幕并生成 JSON / SRT / 原数据
        ↓
完整校验后一次性发布结果并标记成功
```

## 环境要求与安装

- Python 3.11 或更高版本；
- FFmpeg，并确保 `ffmpeg` 和 `ffprobe` 可以从终端直接运行。

macOS 或 Linux：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
```

Windows PowerShell：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

## 使用本地 Web 前台

macOS 或 Linux：

```bash
.venv/bin/captionmill web
```

默认只允许 Linux 本机访问。如果需要让同一局域网中的 Mac 直接访问，可以显式监听
所有 IPv4 网卡：

```bash
.venv/bin/captionmill web --host 0.0.0.0 --no-browser
```

然后在 Mac 浏览器访问 `http://Linux_IP:8765/`。只有在确认 Linux 防火墙和网络环境
可信时才建议这样开放；不需要远程访问时请保留默认的 `127.0.0.1`。

Windows 可以双击：

```text
scripts\start_web_windows.bat
```

程序会自动打开浏览器，默认地址为 `http://127.0.0.1:8765/`。如果端口已被其他程序
占用，可以换一个端口：

```bash
.venv/bin/captionmill web --port 8766
```

在页面中填写视频根目录、输出目录和并发数，先扫描清单，再开始处理。8 核电脑建议从
2 个工作进程开始，再根据内存和硬盘负载调整为 3 或 4。网页不会上传视频，Python
后端直接读取本机文件。

任务清单没有勾选任何项目时，“开始处理”会运行全部等待任务；勾选部分项目后，只会
运行所选项目中处于等待状态的任务。成功和失败任务不会因勾选后点击“开始处理”而自动
重跑；需要先使用“重新处理选中任务”将它们恢复为等待状态。

## 输入、输出和写入边界

- 输入目录只读，不修改、移动或重命名原视频；
- 任务数据库、中间文件和最终结果只写入用户指定的输出目录；
- 代码仓库不保存视频、字幕结果或任务状态；
- Web 会话令牌只保存在内存，页面响应禁止浏览器缓存；
- 不在 Windows AppData、用户文档目录或其他未指定位置写入任务数据。

例如输入目录中存在：

```text
佛学知识/2022/禅修课程/第一讲.mp4
```

输出目录会镜像相同层级：

```text
Output/
├── captionmill.db
└── 2022/禅修课程/第一讲.mp4/
    ├── subtitle.json
    ├── subtitle.srt
    ├── subtitle.unfiltered.json
    ├── subtitle.unfiltered.srt
    ├── metadata.json
    ├── process_report.json
    └── _SUCCESS
```

处理中间文件位于输出目录的 `.work/`。程序只有在所有结果写入并校验完成后才会发布
结果目录和 `_SUCCESS` 标记。意外停机后，下次启动会清理未完成内容，并将相应任务
恢复为可重新执行状态。

## 可移植原数据

`metadata.json`、字幕 JSON 和处理报告会保存：

- `video_id`：任务首次扫描时生成的稳定视频标识；
- `source_video`：处理时使用的绝对路径，便于本机排查；
- `input_root`：本次扫描选择的输入根目录；
- `source_relative_path`：相对于输入根目录的 POSIX 格式路径；
- `output_relative_directory`：对应的输出相对目录。

下游系统应优先保存 `video_id` 和 `source_relative_path`。视频复制到其他电脑后，只需
使用“新的视频根目录 + 相对路径”定位文件，不需要重新执行 OCR。

## 命令行批处理

```bash
# 扫描目录
.venv/bin/captionmill batch-scan --input /path/to/videos --output-root /path/to/output

# 使用两个进程处理等待任务
.venv/bin/captionmill batch-run \
  --input /path/to/videos \
  --output-root /path/to/output \
  --workers 2

# 查看任务清单
.venv/bin/captionmill batch-list --output-root /path/to/output

# 删除指定任务的旧结果并恢复为等待处理
.venv/bin/captionmill batch-reset \
  --output-root /path/to/output \
  --job-id 3 8 12
```

## 处理单个视频

```bash
.venv/bin/captionmill process \
  --video /path/to/example.mp4 \
  --skip-start 10 \
  --skip-end 35
```

不填写 `--output` 时，程序会在视频旁边创建以 `.captionmill` 结尾的结果目录；批量处理
始终写入指定输出根目录。`--skip-start` 和 `--skip-end` 只过滤最终字幕，不修改视频。

如果只想重新过滤已有结果，不重新执行 OCR：

```bash
.venv/bin/captionmill filter-output \
  --output /path/to/existing-result \
  --skip-start 10 \
  --skip-end 35
```

## 可选的百炼低置信度复核

默认情况下程序完全离线，不读取云端密钥，也不会产生付费请求。启用后，只对最终字幕
中低于配置阈值的项目调用百炼视觉模型。

```bash
cp config/paid_ocr.example.toml config/paid_ocr.toml
cp config/secrets.env.example config/secrets.env
```

在 `config/secrets.env` 中填写：

```bash
DASHSCOPE_API_KEY="你的百炼 API Key"
```

运行时明确传入配置：

```bash
.venv/bin/captionmill batch-run \
  --input /path/to/videos \
  --output-root /path/to/output \
  --workers 2 \
  --paid-ocr-config config/paid_ocr.toml
```

`max_requests_per_video` 限制单个视频的最大付费请求数。超过上限时，该视频处理失败且
不发布不完整结果，避免费用失控。处理报告会记录请求数、修正数、确认数和失败数。

真实的 `config/secrets.env` 和 `config/paid_ocr.toml` 已由 `.gitignore` 排除；GitHub
只应提交两个 `.example` 示例文件。

## 辅助命令

```bash
.venv/bin/captionmill inspect --video /path/to/example.mp4
.venv/bin/captionmill sample --video /path/to/example.mp4 --output /path/to/samples
.venv/bin/captionmill ocr-directory \
  --input /path/to/samples/subtitle \
  --output /path/to/ocr.json
```

## 项目结构

```text
CaptionMill/
├── config/                 # 百炼配置和密钥示例
├── scripts/                # Windows 启动脚本
├── src/captionmill/        # Python 程序包
│   ├── ocr/                # 本地 OCR
│   ├── paid_ocr/           # 可选云端复核
│   ├── pipeline/           # 单视频字幕流水线
│   ├── web/                # 本地 Web 页面
│   ├── batch.py            # 任务清单、并发和原子发布
│   ├── cli.py              # 命令行入口
│   └── webserver.py        # 本地 Web 服务
├── tests/                  # 自动化测试
├── pyproject.toml          # Python 项目和依赖配置
└── README.md
```

详细设计见 [docs/项目架构.md](docs/项目架构.md)。
