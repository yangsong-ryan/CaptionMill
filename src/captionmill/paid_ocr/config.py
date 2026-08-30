from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PaidOcrConfig:
    """付费 OCR 的非敏感配置；密钥只从环境变量读取。"""

    enabled: bool
    provider: str
    confidence_threshold: float = 0.95
    request_timeout_seconds: float = 30.0
    max_requests_per_video: int = 50
    max_retries: int = 2
    retry_backoff_seconds: float = 1.0
    require_all_reviews: bool = True
    model: str = "qwen3-vl-flash"
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    secrets_file: Path | None = None

    def __post_init__(self) -> None:
        if not 0 < self.confidence_threshold <= 1:
            raise ValueError("付费 OCR 置信度阈值必须在 0 到 1 之间")
        if self.request_timeout_seconds <= 0:
            raise ValueError("付费 OCR 请求超时时间必须大于零")
        if self.max_requests_per_video < 0:
            raise ValueError("每个视频的付费 OCR 调用上限不能为负数")
        if self.max_retries < 0:
            raise ValueError("百炼重试次数不能为负数")
        if self.retry_backoff_seconds < 0:
            raise ValueError("百炼重试等待时间不能为负数")


def _load_secrets_file(path: Path) -> None:
    """读取本机 env 文件，已存在的系统环境变量优先。"""
    if not path.is_file():
        raise FileNotFoundError(path)
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"密钥文件第 {line_number} 行格式错误")
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


def load_paid_ocr_config(config_path: Path | None) -> PaidOcrConfig | None:
    """没有传入配置文件或配置未启用时，返回 None 并保持纯本地流程。"""
    if config_path is None:
        return None
    config_path = config_path.expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    section = payload.get("paid_ocr")
    if not isinstance(section, dict):
        raise ValueError("配置文件缺少 [paid_ocr] 段")
    secrets_value = str(section.get("secrets_file", "secrets.env")).strip()
    secrets_file = Path(secrets_value).expanduser()
    if not secrets_file.is_absolute():
        secrets_file = config_path.parent / secrets_file
    config = PaidOcrConfig(
        enabled=bool(section.get("enabled", False)),
        provider=str(section.get("provider", "")).strip().lower(),
        confidence_threshold=float(section.get("confidence_threshold", 0.95)),
        request_timeout_seconds=float(section.get("request_timeout_seconds", 30.0)),
        max_requests_per_video=int(section.get("max_requests_per_video", 50)),
        max_retries=int(section.get("max_retries", 2)),
        retry_backoff_seconds=float(section.get("retry_backoff_seconds", 1.0)),
        require_all_reviews=bool(section.get("require_all_reviews", True)),
        model=str(section.get("model", "qwen3-vl-flash")).strip(),
        base_url=str(
            section.get(
                "base_url",
                "https://dashscope.aliyuncs.com/compatible-mode/v1",
            )
        ).strip(),
        secrets_file=secrets_file.resolve(),
    )
    if not config.enabled:
        return None
    if not config.provider:
        raise ValueError("启用付费 OCR 时必须填写 provider")
    if config.secrets_file is not None:
        _load_secrets_file(config.secrets_file)
    return config
