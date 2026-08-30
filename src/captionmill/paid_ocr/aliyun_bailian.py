from __future__ import annotations

import base64
import json
import os
import time
from typing import Any

import cv2
import requests

from captionmill.paid_ocr.base import PaidOcrResult


_PROMPT = """你是视频硬字幕复核器。
只提取画面中真正的视频字幕，忽略人物、物品、水果、桌面、装饰、背景文字和 OCR 噪声。
不要解释、不要补写、不要润色。没有字幕时 text 必须为空字符串。
仅返回 JSON 对象，格式为：{"text":"字幕内容"}。"""


class AliyunBailianVisionProvider:
    """使用百炼视觉模型对低置信度硬字幕进行复核。"""

    def __init__(
        self,
        timeout_seconds: float = 30.0,
        model: str = "qwen3-vl-flash",
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        max_retries: int = 2,
        retry_backoff_seconds: float = 1.0,
    ) -> None:
        self._api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
        if not self._api_key:
            raise ValueError(
                "阿里云百炼复核已启用，但 config/secrets.env 中缺少 "
                "DASHSCOPE_API_KEY"
            )
        self._timeout_seconds = timeout_seconds
        self._model = model
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._max_retries = max_retries
        self._retry_backoff_seconds = retry_backoff_seconds
        self.name = f"aliyun_bailian:{model}"

    @staticmethod
    def _parse_text(content: str) -> str:
        content = content.strip()
        if content.startswith("```"):
            lines = content.splitlines()
            content = "\n".join(lines[1:-1]).strip()
            if content.startswith("json"):
                content = content[4:].lstrip()
        try:
            payload = json.loads(content)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"百炼返回的内容不是有效 JSON：{content[:200]}") from exc
        if not isinstance(payload, dict) or "text" not in payload:
            raise RuntimeError("百炼返回结果缺少 text 字段")
        return str(payload["text"] or "").strip()

    def recognize(self, image: Any) -> PaidOcrResult:
        success, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not success:
            raise RuntimeError("字幕图片编码失败，无法调用阿里云百炼")
        image_base64 = base64.b64encode(encoded.tobytes()).decode("ascii")
        request_body = {
                "model": self._model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": "data:image/jpeg;base64," + image_base64
                                },
                            },
                            {"type": "text", "text": _PROMPT},
                        ],
                    }
                ],
                "temperature": 0,
                "max_tokens": 80,
                "response_format": {"type": "json_object"},
            }
        response = None
        for attempt in range(self._max_retries + 1):
            try:
                response = requests.post(
                    self._url,
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                    },
                    json=request_body,
                    timeout=self._timeout_seconds,
                )
                response.raise_for_status()
                break
            except requests.RequestException:
                if attempt >= self._max_retries:
                    raise
                time.sleep(self._retry_backoff_seconds * (2**attempt))
        if response is None:
            raise RuntimeError("百炼请求未返回响应")
        payload = response.json()
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"百炼返回结构异常：{payload}") from exc
        return PaidOcrResult(
            text=self._parse_text(str(content)),
            confidence=None,
            provider=self.name,
            request_id=str(payload.get("id")) if payload.get("id") else None,
        )
