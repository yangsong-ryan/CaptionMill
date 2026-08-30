"""可选的付费 OCR 配置、统一接口和供应商适配器。"""

from captionmill.paid_ocr.base import PaidOcrProvider, PaidOcrResult
from captionmill.paid_ocr.config import PaidOcrConfig, load_paid_ocr_config
from captionmill.paid_ocr.factory import create_paid_ocr_provider

__all__ = [
    "PaidOcrConfig",
    "PaidOcrProvider",
    "PaidOcrResult",
    "create_paid_ocr_provider",
    "load_paid_ocr_config",
]

