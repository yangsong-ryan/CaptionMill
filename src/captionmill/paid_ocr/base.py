from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class PaidOcrResult:
    """付费 OCR 供应商返回的统一结果。"""

    text: str
    confidence: float | None
    provider: str
    request_id: str | None = None


class PaidOcrProvider(Protocol):
    """所有付费 OCR 适配器都需要实现的最小接口。"""

    name: str

    def recognize(self, image: Any) -> PaidOcrResult:
        """识别一张 OpenCV 图像，每次调用计为一次云端请求。"""
        ...

