from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


@dataclass(frozen=True)
class OcrFragment:
    text: str
    confidence: float
    box: list[list[float]]


@dataclass(frozen=True)
class OcrResult:
    text: str
    confidence: float
    fragments: list[OcrFragment]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _left_edge(box: Sequence[Sequence[float]]) -> float:
    return min(point[0] for point in box)


def merge_fragments(fragments: Iterable[OcrFragment]) -> OcrResult:
    ordered = sorted(fragments, key=lambda fragment: _left_edge(fragment.box))
    if not ordered:
        return OcrResult(text="", confidence=0.0, fragments=[])
    confidence = sum(fragment.confidence for fragment in ordered) / len(ordered)
    return OcrResult(
        text="".join(fragment.text.strip() for fragment in ordered),
        confidence=confidence,
        fragments=ordered,
    )


class RapidOcrEngine:
    """基于 RapidOCR 和 ONNX Runtime 的轻量离线中文 OCR 后端。"""

    def __init__(self) -> None:
        try:
            from rapidocr import RapidOCR
        except ImportError as exc:
            raise RuntimeError(
                "尚未安装 RapidOCR，请先安装 CaptionMill 项目依赖。"
            ) from exc
        self._engine = RapidOCR()

    def recognize(self, image_path: Path) -> OcrResult:
        image_path = image_path.expanduser().resolve()
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        raw = self._engine(str(image_path))
        texts = raw.txts if raw.txts is not None else ()
        scores = raw.scores if raw.scores is not None else ()
        boxes = raw.boxes if raw.boxes is not None else ()
        fragments = [
            OcrFragment(
                text=str(text),
                confidence=float(score),
                box=[[float(value) for value in point] for point in box],
            )
            for text, score, box in zip(texts, scores, boxes, strict=True)
        ]
        return merge_fragments(fragments)

    def recognize_array(self, image: Any) -> OcrResult:
        """直接识别内存中的 OpenCV 图像，避免为每个采样帧写临时文件。"""
        raw = self._engine(image)
        texts = raw.txts if raw.txts is not None else ()
        scores = raw.scores if raw.scores is not None else ()
        boxes = raw.boxes if raw.boxes is not None else ()
        fragments = [
            OcrFragment(
                text=str(text),
                confidence=float(score),
                box=[[float(value) for value in point] for point in box],
            )
            for text, score, box in zip(texts, scores, boxes, strict=True)
        ]
        return merge_fragments(fragments)
