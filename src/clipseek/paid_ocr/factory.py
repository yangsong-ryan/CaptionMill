from __future__ import annotations

from clipseek.paid_ocr.aliyun_bailian import AliyunBailianVisionProvider
from clipseek.paid_ocr.base import PaidOcrProvider
from clipseek.paid_ocr.config import PaidOcrConfig


def create_paid_ocr_provider(config: PaidOcrConfig) -> PaidOcrProvider:
    """根据配置创建供应商；新增供应商时只需在这里注册适配器。"""
    if config.provider == "aliyun_bailian":
        return AliyunBailianVisionProvider(
            timeout_seconds=config.request_timeout_seconds,
            model=config.model,
            base_url=config.base_url,
            max_retries=config.max_retries,
            retry_backoff_seconds=config.retry_backoff_seconds,
        )
    raise ValueError(f"暂不支持付费 OCR 供应商：{config.provider}")
