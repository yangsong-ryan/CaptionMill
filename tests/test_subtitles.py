import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from captionmill.pipeline.subtitles import (
    SubtitleObservation,
    build_cues,
    default_output_dir,
    filter_cues_by_content_range,
    normalize_text,
    render_srt,
    texts_similar,
    process_video,
)
from captionmill.pipeline.video import VideoMetadata


class SubtitleTimelineTests(unittest.TestCase):
    def test_normalizes_common_chinese_punctuation(self) -> None:
        self.assertEqual(normalize_text("你好， 世界！"), "你好世界")

    def test_accepts_small_ocr_difference(self) -> None:
        self.assertTrue(texts_similar("菩萨的心菩提心", "菩萨的心、菩提心"))

    def test_builds_cues_and_keeps_blank_gap(self) -> None:
        observations = [
            SubtitleObservation(0.0, "第一句", 0.99),
            SubtitleObservation(0.5, "第一句", 0.98),
            SubtitleObservation(1.0, "", 0.0),
            SubtitleObservation(1.5, "第二句", 0.97),
            SubtitleObservation(2.0, "第二句", 0.96),
        ]
        cues = build_cues(observations, sample_interval=0.5)
        self.assertEqual([cue.text for cue in cues], ["第一句", "第二句"])
        self.assertEqual((cues[0].start, cues[0].end), (0.0, 1.0))
        self.assertEqual((cues[1].start, cues[1].end), (1.5, 2.5))

    def test_renders_srt(self) -> None:
        cues = build_cues(
            [SubtitleObservation(1.0, "测试字幕", 0.99)], sample_interval=0.5
        )
        self.assertIn("00:00:01,000 --> 00:00:01,500", render_srt(cues))

    def test_filters_fixed_intro_and_outro(self) -> None:
        cues = build_cues(
            [
                SubtitleObservation(2.0, "片头文字", 0.99),
                SubtitleObservation(12.0, "正文字幕", 0.99),
                SubtitleObservation(90.0, "片尾文字", 0.99),
            ],
            sample_interval=1.0,
        )
        filtered = filter_cues_by_content_range(
            cues, video_duration=100.0, skip_start=10.0, skip_end=20.0
        )
        self.assertEqual([cue.text for cue in filtered], ["正文字幕"])
        self.assertEqual(filtered[0].id, 1)

    def test_uses_full_video_stem_as_default_output_directory(self) -> None:
        video = Path("/tmp/captionmill-data/raw/videos/220626 №51657 标题 1080P.mp4")
        output = default_output_dir(video)
        self.assertEqual(output.name, "220626 №51657 标题 1080P")

    def test_writes_portable_video_identity_and_relative_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_root = root / "佛学知识"
            video = input_root / "2022" / "禅修" / "第一讲.mp4"
            video.parent.mkdir(parents=True)
            video.write_bytes(b"video")
            output = root / "output"
            metadata = VideoMetadata(
                path=str(video.resolve()),
                file_name=video.name,
                file_stem=video.stem,
                file_extension=video.suffix,
                date_code=None,
                content_number=None,
                title="第一讲",
                technical_label=None,
                duration_seconds=60.0,
                size_bytes=5,
                codec="h264",
                width=1920,
                height=1080,
                fps=25.0,
                pixel_format="yuv420p",
            )
            with patch(
                "captionmill.pipeline.subtitles.observe_video",
                return_value=(metadata, []),
            ):
                process_video(
                    video,
                    output_dir=output,
                    video_id="video-123",
                    input_root=input_root,
                    source_relative_path="2022/禅修/第一讲.mp4",
                    output_relative_directory="2022/禅修/第一讲.mp4",
                )
            for name in ("metadata.json", "subtitle.json", "process_report.json"):
                payload = json.loads((output / name).read_text(encoding="utf-8"))
                self.assertEqual(payload["video_id"], "video-123")
                self.assertEqual(
                    payload["source_relative_path"], "2022/禅修/第一讲.mp4"
                )
                self.assertEqual(payload["source_absolute_path"], str(video.resolve()))


if __name__ == "__main__":
    unittest.main()
