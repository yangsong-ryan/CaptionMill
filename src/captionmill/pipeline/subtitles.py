from __future__ import annotations

import json
import re
import shutil
import time
import uuid
from dataclasses import asdict, dataclass, replace
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import cv2

from captionmill.ocr import RapidOcrEngine
from captionmill.paid_ocr import (
    PaidOcrProvider,
    create_paid_ocr_provider,
    load_paid_ocr_config,
)
from captionmill.pipeline.video import NormalizedRoi, VideoMetadata, probe_video


@dataclass(frozen=True)
class SubtitleObservation:
    """某个采样时间点的 OCR 观察结果。"""

    timestamp: float
    text: str
    confidence: float


@dataclass
class ObservationGroup:
    """连续相同或相近的 OCR 观察结果。"""

    observations: list[SubtitleObservation]

    @property
    def text(self) -> str:
        if not self.observations:
            return ""
        return max(self.observations, key=lambda item: item.confidence).text

    @property
    def start(self) -> float:
        return self.observations[0].timestamp

    @property
    def confidence(self) -> float:
        values = [item.confidence for item in self.observations if item.text]
        return sum(values) / len(values) if values else 0.0

    @property
    def representative_timestamp(self) -> float:
        """返回本组中最高置信度文字所在的精确时间。"""
        if not self.observations:
            return 0.0
        return max(self.observations, key=lambda item: item.confidence).timestamp


@dataclass(frozen=True)
class SubtitleCue:
    """最终导出的单条字幕。"""

    id: int
    start: float
    end: float
    text: str
    confidence: float
    sample_count: int
    ocr_source: str = "rapidocr"
    review: dict[str, Any] | None = None
    representative_timestamp: float | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["duration"] = round(self.end - self.start, 3)
        return payload


@dataclass(frozen=True)
class PaidReviewSummary:
    """一次视频处理中付费 OCR 的调用审计摘要。"""

    enabled: bool
    provider: str | None
    confidence_threshold: float | None
    requested_count: int = 0
    corrected_count: int = 0
    confirmed_count: int = 0
    failed_count: int = 0
    skipped_due_to_limit_count: int = 0
    removed_count: int = 0


def normalize_text(text: str) -> str:
    """移除空白和常见标点，用于判断两次 OCR 是否属于同一条字幕。"""
    return re.sub(r"[\s，。！？、；：,.!?;:'\"“”‘’（）()【】\[\]《》<>—…·]", "", text)


def texts_similar(left: str, right: str, threshold: float = 0.84) -> bool:
    left_normalized = normalize_text(left)
    right_normalized = normalize_text(right)
    if not left_normalized or not right_normalized:
        return not left_normalized and not right_normalized
    if left_normalized == right_normalized:
        return True
    return SequenceMatcher(None, left_normalized, right_normalized).ratio() >= threshold


def group_observations(
    observations: list[SubtitleObservation], similarity_threshold: float = 0.84
) -> list[ObservationGroup]:
    """合并连续且文本相近的结果，并消除一次采样长度的识别抖动。"""
    groups: list[ObservationGroup] = []
    for observation in observations:
        if groups and texts_similar(
            groups[-1].text, observation.text, threshold=similarity_threshold
        ):
            groups[-1].observations.append(observation)
        else:
            groups.append(ObservationGroup([observation]))

    index = 1
    while index < len(groups) - 1:
        previous, current, following = groups[index - 1 : index + 2]
        if (
            len(current.observations) == 1
            and texts_similar(previous.text, following.text, threshold=similarity_threshold)
        ):
            previous.observations.extend(current.observations)
            previous.observations.extend(following.observations)
            del groups[index : index + 2]
        else:
            index += 1
    return groups


def build_cues(
    observations: list[SubtitleObservation],
    sample_interval: float,
    similarity_threshold: float = 0.84,
    minimum_confidence: float = 0.70,
) -> list[SubtitleCue]:
    """从 OCR 观察序列恢复字幕的开始和结束时间。"""
    groups = group_observations(observations, similarity_threshold)
    cues: list[SubtitleCue] = []
    for index, group in enumerate(groups):
        text = group.text.strip()
        if not text or group.confidence < minimum_confidence:
            continue
        next_start = (
            groups[index + 1].start
            if index + 1 < len(groups)
            else group.observations[-1].timestamp + sample_interval
        )
        end = max(group.start + sample_interval, next_start)
        cues.append(
            SubtitleCue(
                id=len(cues) + 1,
                start=round(group.start, 3),
                end=round(end, 3),
                text=text,
                confidence=round(group.confidence, 5),
                sample_count=len(group.observations),
                representative_timestamp=round(group.representative_timestamp, 3),
            )
        )
    return cues


def _srt_timestamp(seconds: float) -> str:
    milliseconds = round(max(0.0, seconds) * 1000)
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d},{milliseconds:03d}"


def render_srt(cues: list[SubtitleCue]) -> str:
    blocks = []
    for cue in cues:
        blocks.append(
            f"{cue.id}\n{_srt_timestamp(cue.start)} --> {_srt_timestamp(cue.end)}\n{cue.text}"
        )
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def filter_cues_by_content_range(
    cues: list[SubtitleCue],
    video_duration: float,
    skip_start: float = 0.0,
    skip_end: float = 0.0,
) -> list[SubtitleCue]:
    """删除固定片头和片尾范围内的字幕，并重新连续编号。"""
    if skip_start < 0 or skip_end < 0:
        raise ValueError("片头和片尾跳过时长不能为负数")
    content_end = video_duration - skip_end
    if skip_start >= content_end:
        raise ValueError("片头和片尾跳过时长已经覆盖整个视频")

    filtered: list[SubtitleCue] = []
    for cue in cues:
        if cue.start < skip_start or cue.start >= content_end:
            continue
        end = min(cue.end, content_end)
        if end <= cue.start:
            continue
        filtered.append(
            SubtitleCue(
                id=len(filtered) + 1,
                start=cue.start,
                end=round(end, 3),
                text=cue.text,
                confidence=cue.confidence,
                sample_count=cue.sample_count,
                ocr_source=cue.ocr_source,
                review=cue.review,
                representative_timestamp=cue.representative_timestamp,
            )
        )
    return filtered


def _crop_frame(frame: Any, roi: NormalizedRoi) -> Any:
    height, width = frame.shape[:2]
    x1 = round(roi.x * width)
    y1 = round(roi.y * height)
    x2 = round((roi.x + roi.width) * width)
    y2 = round((roi.y + roi.height) * height)
    return frame[y1:y2, x1:x2]


def needs_paid_review(cue: SubtitleCue, confidence_threshold: float) -> bool:
    """只有存在本地文本且置信度低于阈值时，才消耗一次付费调用。"""
    return bool(cue.text) and cue.confidence < confidence_threshold


def review_cues_with_paid_ocr(
    video_path: Path,
    cues: list[SubtitleCue],
    roi: NormalizedRoi,
    provider: PaidOcrProvider,
    confidence_threshold: float,
    max_requests: int,
) -> tuple[list[SubtitleCue], PaidReviewSummary]:
    """每条低置信度字幕只调用一次付费 OCR，失败时保留本地结果。"""
    capture = cv2.VideoCapture(str(video_path.expanduser().resolve()))
    if not capture.isOpened():
        raise RuntimeError(f"无法为付费 OCR 复核打开视频：{video_path}")
    reviewed: list[SubtitleCue] = []
    requested_count = 0
    corrected_count = 0
    confirmed_count = 0
    failed_count = 0
    eligible = [cue for cue in cues if needs_paid_review(cue, confidence_threshold)]
    selected_ids = {
        cue.id for cue in sorted(eligible, key=lambda item: item.confidence)[:max_requests]
    }
    skipped_due_to_limit_count = max(0, len(eligible) - len(selected_ids))
    removed_count = 0
    try:
        for cue in cues:
            if not needs_paid_review(cue, confidence_threshold):
                reviewed.append(cue)
                continue
            if cue.id not in selected_ids:
                reviewed.append(
                    replace(
                        cue,
                        review={
                            "status": "SKIPPED_LIMIT",
                            "provider": provider.name,
                            "local_text": cue.text,
                            "local_confidence": cue.confidence,
                        },
                    )
                )
                continue
            requested_count += 1
            timestamp = (
                cue.representative_timestamp
                if cue.representative_timestamp is not None
                else (cue.start + cue.end) / 2
            )
            capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
            success, frame = capture.read()
            if not success:
                failed_count += 1
                reviewed.append(
                    replace(
                        cue,
                        review={
                            "status": "FAILED",
                            "provider": provider.name,
                            "local_text": cue.text,
                            "error": "无法读取字幕中间时刻的画面",
                        },
                    )
                )
                continue
            try:
                result = provider.recognize(_crop_frame(frame, roi))
                cloud_text = result.text.strip()
                corrected = normalize_text(cloud_text) != normalize_text(cue.text)
                corrected_count += int(corrected)
                confirmed_count += int(not corrected)
                if not cloud_text:
                    removed_count += 1
                    continue
                reviewed.append(
                    replace(
                        cue,
                        text=cloud_text,
                        ocr_source=result.provider,
                        review={
                            "status": "CORRECTED" if corrected else "CONFIRMED",
                            "provider": result.provider,
                            "local_text": cue.text,
                            "local_confidence": cue.confidence,
                            "paid_text": cloud_text,
                            "paid_confidence": result.confidence,
                            "request_id": result.request_id,
                            "timestamp": round(timestamp, 3),
                        },
                    )
                )
            except Exception as exc:
                failed_count += 1
                reviewed.append(
                    replace(
                        cue,
                        review={
                            "status": "FAILED",
                            "provider": provider.name,
                            "local_text": cue.text,
                            "local_confidence": cue.confidence,
                            "error": str(exc),
                            "timestamp": round(timestamp, 3),
                        },
                    )
                )
    finally:
        capture.release()
    reviewed = [replace(cue, id=index) for index, cue in enumerate(reviewed, start=1)]
    return reviewed, PaidReviewSummary(
        enabled=True,
        provider=provider.name,
        confidence_threshold=confidence_threshold,
        requested_count=requested_count,
        corrected_count=corrected_count,
        confirmed_count=confirmed_count,
        failed_count=failed_count,
        skipped_due_to_limit_count=skipped_due_to_limit_count,
        removed_count=removed_count,
    )


def default_output_dir(video_path: Path) -> Path:
    """按完整视频文件名生成默认结果目录，不包含扩展名。"""
    video_path = video_path.expanduser().resolve()
    if video_path.parent.name == "videos" and video_path.parent.parent.name == "raw":
        data_root = video_path.parent.parent.parent
        return data_root / "processed" / "subtitles" / video_path.stem
    return video_path.parent / f"{video_path.stem}.captionmill"


def observe_video(
    video_path: Path,
    sample_rate: float,
    roi: NormalizedRoi,
    minimum_confidence: float = 0.70,
) -> tuple[VideoMetadata, list[SubtitleObservation]]:
    """顺序解码视频，并按固定频率对字幕区域执行 OCR。"""
    if sample_rate <= 0:
        raise ValueError("每秒采样次数必须大于零")
    metadata = probe_video(video_path)
    capture = cv2.VideoCapture(str(video_path.expanduser().resolve()))
    if not capture.isOpened():
        raise RuntimeError(f"无法打开视频：{video_path}")

    engine = RapidOcrEngine()
    frame_step = max(1, round(metadata.fps / sample_rate))
    expected_samples = max(1, int(metadata.duration_seconds * sample_rate) + 1)
    observations: list[SubtitleObservation] = []
    frame_index = 0
    sample_index = 0
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            if frame_index % frame_step == 0:
                timestamp = frame_index / metadata.fps
                result = engine.recognize_array(_crop_frame(frame, roi))
                text = result.text if result.confidence >= minimum_confidence else ""
                observations.append(
                    SubtitleObservation(
                        timestamp=round(timestamp, 3),
                        text=text,
                        confidence=result.confidence if text else 0.0,
                    )
                )
                sample_index += 1
                if sample_index == 1 or sample_index % 20 == 0:
                    percent = min(100.0, sample_index / expected_samples * 100)
                    print(
                        f"识别进度：{sample_index}/{expected_samples}（{percent:.1f}%）",
                        flush=True,
                    )
            frame_index += 1
    finally:
        capture.release()
    return metadata, observations


def process_video(
    video_path: Path,
    output_dir: Path | None = None,
    sample_rate: float = 2.0,
    roi: NormalizedRoi | None = None,
    minimum_confidence: float = 0.70,
    similarity_threshold: float = 0.84,
    skip_start: float = 0.0,
    skip_end: float = 0.0,
    paid_ocr_config_path: Path | None = None,
    video_id: str | None = None,
    input_root: Path | None = None,
    source_relative_path: str | None = None,
    output_relative_directory: str | None = None,
) -> dict[str, Any]:
    """完整处理一个视频并输出字幕、元数据和处理报告。"""
    started_at = time.time()
    roi = roi or NormalizedRoi()
    output_dir = (
        output_dir.expanduser().resolve()
        if output_dir is not None
        else default_output_dir(video_path)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_video_path = video_path.expanduser().resolve()
    resolved_input_root = (
        input_root.expanduser().resolve()
        if input_root is not None
        else resolved_video_path.parent
    )
    if source_relative_path is None:
        source_relative_path = resolved_video_path.relative_to(
            resolved_input_root
        ).as_posix()
    if output_relative_directory is None:
        output_relative_directory = source_relative_path
    if video_id is None:
        video_id = str(uuid.uuid5(uuid.NAMESPACE_URL, str(resolved_video_path)))
    metadata, observations = observe_video(
        video_path, sample_rate, roi, minimum_confidence
    )
    sample_interval = 1.0 / sample_rate
    unfiltered_cues = build_cues(
        observations,
        sample_interval,
        similarity_threshold,
        minimum_confidence,
    )
    cues = filter_cues_by_content_range(
        unfiltered_cues,
        metadata.duration_seconds,
        skip_start=skip_start,
        skip_end=skip_end,
    )
    paid_ocr_config = load_paid_ocr_config(paid_ocr_config_path)
    if paid_ocr_config is not None:
        paid_provider = create_paid_ocr_provider(paid_ocr_config)
        cues, paid_review = review_cues_with_paid_ocr(
            video_path,
            cues,
            roi,
            paid_provider,
            paid_ocr_config.confidence_threshold,
            paid_ocr_config.max_requests_per_video,
        )
        if paid_ocr_config.require_all_reviews and (
            paid_review.failed_count > 0
            or paid_review.skipped_due_to_limit_count > 0
        ):
            raise RuntimeError(
                "百炼复核未全部完成："
                f"失败 {paid_review.failed_count} 条，"
                f"超出上限 {paid_review.skipped_due_to_limit_count} 条"
            )
    else:
        paid_review = PaidReviewSummary(
            enabled=False,
            provider=None,
            confidence_threshold=None,
        )

    portable_source = {
        "video_id": video_id,
        "dataset_root_name": resolved_input_root.name,
        "input_root_at_processing": str(resolved_input_root),
        "source_absolute_path": str(resolved_video_path),
        "source_relative_path": source_relative_path,
        "output_relative_directory": output_relative_directory,
    }
    subtitle_payload = {
        **portable_source,
        "source_video": metadata.path,
        "sample_rate": sample_rate,
        "subtitles": [cue.to_dict() for cue in cues],
    }
    unfiltered_payload = {
        **portable_source,
        "source_video": metadata.path,
        "sample_rate": sample_rate,
        "subtitles": [cue.to_dict() for cue in unfiltered_cues],
    }
    report = {
        "status": "SUCCESS",
        **portable_source,
        "source_video": metadata.path,
        "output_directory": str(output_dir),
        "sample_count": len(observations),
        "recognized_sample_count": sum(bool(item.text) for item in observations),
        "unfiltered_subtitle_count": len(unfiltered_cues),
        "subtitle_count": len(cues),
        "paid_ocr": asdict(paid_review),
        "elapsed_seconds": round(time.time() - started_at, 3),
        "settings": {
            "sample_rate": sample_rate,
            "sample_interval": sample_interval,
            "minimum_confidence": minimum_confidence,
            "similarity_threshold": similarity_threshold,
            "skip_start": skip_start,
            "skip_end": skip_end,
            "content_start": skip_start,
            "content_end": round(metadata.duration_seconds - skip_end, 3),
            "roi": asdict(roi),
        },
    }

    (output_dir / "subtitle.json").write_text(
        json.dumps(subtitle_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "subtitle.srt").write_text(render_srt(cues), encoding="utf-8")
    (output_dir / "subtitle.unfiltered.json").write_text(
        json.dumps(unfiltered_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "subtitle.unfiltered.srt").write_text(
        render_srt(unfiltered_cues), encoding="utf-8"
    )
    metadata_payload = {**metadata.to_dict(), **portable_source}
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "process_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def filter_existing_output(
    output_dir: Path, skip_start: float, skip_end: float
) -> dict[str, Any]:
    """不重复 OCR，直接对已有结果重新应用片头片尾过滤规则。"""
    output_dir = output_dir.expanduser().resolve()
    subtitle_path = output_dir / "subtitle.json"
    srt_path = output_dir / "subtitle.srt"
    metadata_path = output_dir / "metadata.json"
    report_path = output_dir / "process_report.json"
    for path in (subtitle_path, srt_path, metadata_path, report_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    unfiltered_json_path = output_dir / "subtitle.unfiltered.json"
    unfiltered_srt_path = output_dir / "subtitle.unfiltered.srt"
    if not unfiltered_json_path.exists():
        shutil.copy2(subtitle_path, unfiltered_json_path)
    if not unfiltered_srt_path.exists():
        shutil.copy2(srt_path, unfiltered_srt_path)

    original = json.loads(unfiltered_json_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    cues = [
        SubtitleCue(
            id=int(item["id"]),
            start=float(item["start"]),
            end=float(item["end"]),
            text=str(item["text"]),
            confidence=float(item["confidence"]),
            sample_count=int(item["sample_count"]),
            ocr_source=str(item.get("ocr_source", "rapidocr")),
            review=item.get("review"),
            representative_timestamp=(
                float(item["representative_timestamp"])
                if item.get("representative_timestamp") is not None
                else None
            ),
        )
        for item in original["subtitles"]
    ]
    filtered = filter_cues_by_content_range(
        cues,
        float(metadata["duration_seconds"]),
        skip_start=skip_start,
        skip_end=skip_end,
    )
    cleaned_payload = {
        **{
            key: original[key]
            for key in (
                "video_id",
                "dataset_root_name",
                "input_root_at_processing",
                "source_absolute_path",
                "source_relative_path",
                "output_relative_directory",
            )
            if key in original
        },
        "source_video": original["source_video"],
        "sample_rate": original["sample_rate"],
        "subtitles": [cue.to_dict() for cue in filtered],
    }
    subtitle_path.write_text(
        json.dumps(cleaned_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    srt_path.write_text(render_srt(filtered), encoding="utf-8")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["unfiltered_subtitle_count"] = len(cues)
    report["subtitle_count"] = len(filtered)
    settings = report.setdefault("settings", {})
    settings.update(
        {
            "skip_start": skip_start,
            "skip_end": skip_end,
            "content_start": skip_start,
            "content_end": round(float(metadata["duration_seconds"]) - skip_end, 3),
        }
    )
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report
