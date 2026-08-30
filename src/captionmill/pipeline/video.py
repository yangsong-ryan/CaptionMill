from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


class VideoToolError(RuntimeError):
    """FFmpeg 工具缺失或媒体操作失败。"""


@dataclass(frozen=True)
class VideoMetadata:
    path: str
    file_name: str
    file_stem: str
    file_extension: str
    date_code: str | None
    content_number: str | None
    title: str | None
    technical_label: str | None
    duration_seconds: float
    size_bytes: int
    codec: str
    width: int
    height: int
    fps: float
    pixel_format: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class NormalizedRoi:
    x: float = 0.0
    y: float = 0.80
    width: float = 1.0
    height: float = 0.17

    def __post_init__(self) -> None:
        values = (self.x, self.y, self.width, self.height)
        if any(value < 0 or value > 1 for value in values):
            raise ValueError("字幕区域坐标必须在 0 到 1 之间")
        if self.width == 0 or self.height == 0:
            raise ValueError("字幕区域的宽度和高度必须大于零")
        if self.x + self.width > 1 or self.y + self.height > 1:
            raise ValueError("字幕区域不能超出视频画面")

    def crop_filter(self, frame_width: int, frame_height: int) -> str:
        x = round(self.x * frame_width)
        y = round(self.y * frame_height)
        width = round(self.width * frame_width)
        height = round(self.height * frame_height)
        return f"crop={width}:{height}:{x}:{y}"


def _require_tool(name: str) -> str:
    executable = shutil.which(name)
    if executable is None:
        raise VideoToolError(f"系统找不到必需的程序：{name}")
    return executable


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.strip() or exc.stdout.strip() or str(exc)
        raise VideoToolError(detail) from exc


def _fraction(value: str) -> float:
    numerator, separator, denominator = value.partition("/")
    if not separator:
        return float(value)
    divisor = float(denominator)
    return float(numerator) / divisor if divisor else 0.0


def parse_filename_metadata(video_path: Path) -> dict[str, str | None]:
    """保留原始文件名，并按约定尝试拆分日期、编号、标题和技术标签。"""
    stem = video_path.stem
    parsed: dict[str, str | None] = {
        "file_name": video_path.name,
        "file_stem": stem,
        "file_extension": video_path.suffix,
        "date_code": None,
        "content_number": None,
        "title": None,
        "technical_label": None,
    }
    match = re.match(
        r"^(?P<date>\d{6,8})\s+№(?P<number>\d+)\s+(?P<remainder>.+)$", stem
    )
    if not match:
        parsed["title"] = stem
        return parsed

    remainder = match.group("remainder")
    technical_match = re.search(
        r"\s+(?=(?:H\.?26[45]|HEVC|AVC|4K|8K|超清|高清|标清|1080P|720P))",
        remainder,
        flags=re.IGNORECASE,
    )
    if technical_match:
        title = remainder[: technical_match.start()].strip()
        technical_label = remainder[technical_match.end() :].strip()
    else:
        title = remainder.strip()
        technical_label = None
    parsed.update(
        {
            "date_code": match.group("date"),
            "content_number": match.group("number"),
            "title": title,
            "technical_label": technical_label,
        }
    )
    return parsed


def probe_video(video_path: Path) -> VideoMetadata:
    video_path = video_path.expanduser().resolve()
    if not video_path.is_file():
        raise FileNotFoundError(video_path)

    result = _run(
        [
            _require_tool("ffprobe"),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "format=duration,size:stream=codec_name,width,height,avg_frame_rate,pix_fmt",
            "-of",
            "json",
            str(video_path),
        ]
    )
    payload = json.loads(result.stdout)
    streams = payload.get("streams", [])
    if not streams:
        raise VideoToolError(f"文件中没有找到视频轨道：{video_path}")
    stream = streams[0]
    media_format = payload.get("format", {})
    filename_metadata = parse_filename_metadata(video_path)
    return VideoMetadata(
        path=str(video_path),
        **filename_metadata,
        duration_seconds=float(media_format["duration"]),
        size_bytes=int(media_format["size"]),
        codec=stream["codec_name"],
        width=int(stream["width"]),
        height=int(stream["height"]),
        fps=_fraction(stream["avg_frame_rate"]),
        pixel_format=stream.get("pix_fmt"),
    )


def representative_timestamps(duration_seconds: float, count: int = 5) -> list[float]:
    if duration_seconds <= 0:
        raise ValueError("视频时长必须大于零")
    if count <= 0:
        raise ValueError("采样数量必须大于零")
    return [duration_seconds * (index + 1) / (count + 1) for index in range(count)]


def extract_frame(
    video_path: Path,
    timestamp_seconds: float,
    output_path: Path,
    roi: NormalizedRoi | None = None,
    metadata: VideoMetadata | None = None,
) -> Path:
    if timestamp_seconds < 0:
        raise ValueError("时间戳不能为负数")
    video_path = video_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        _require_tool("ffmpeg"),
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{timestamp_seconds:.3f}",
        "-i",
        str(video_path),
    ]
    if roi is not None:
        metadata = metadata or probe_video(video_path)
        command.extend(["-vf", roi.crop_filter(metadata.width, metadata.height)])
    command.extend(["-frames:v", "1", "-y", str(output_path)])
    _run(command)
    return output_path
