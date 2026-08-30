import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from captionmill.paid_ocr.aliyun_bailian import AliyunBailianVisionProvider
from captionmill.paid_ocr.base import PaidOcrResult
from captionmill.paid_ocr.config import load_paid_ocr_config
from captionmill.pipeline.subtitles import (
    SubtitleCue,
    needs_paid_review,
    review_cues_with_paid_ocr,
)
from captionmill.pipeline.video import NormalizedRoi


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class FakeCapture:
    def __init__(self):
        self.last_position_ms = None

    def isOpened(self):
        return True

    def set(self, _property, position_ms):
        self.last_position_ms = position_ms
        return True

    def read(self):
        return True, np.zeros((1080, 1920, 3), dtype=np.uint8)

    def release(self):
        return None


class FakePaidProvider:
    name = "fake_paid"

    def __init__(self):
        self.calls = 0

    def recognize(self, _image):
        self.calls += 1
        return PaidOcrResult("万一呢", 0.99, self.name, "request-1")


class PaidOcrConfigTests(unittest.TestCase):
    def test_no_config_means_local_only(self):
        self.assertIsNone(load_paid_ocr_config(None))

    def test_reads_enabled_config(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paid.toml"
            (Path(directory) / "secrets.env").write_text(
                'DASHSCOPE_API_KEY="test-key"\n', encoding="utf-8"
            )
            path.write_text(
                '[paid_ocr]\nenabled=true\nprovider="aliyun_bailian"\n'
                "confidence_threshold=0.95\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                config = load_paid_ocr_config(path)
            self.assertIsNotNone(config)
            self.assertEqual(config.provider, "aliyun_bailian")
            self.assertEqual(config.model, "qwen3-vl-flash")
            self.assertEqual(config.confidence_threshold, 0.95)
            self.assertEqual(config.max_requests_per_video, 50)


class PaidOcrReviewTests(unittest.TestCase):
    def test_only_low_confidence_cue_is_called_once(self):
        low = SubtitleCue(1, 1.0, 2.0, "万一呢小", 0.91, 2)
        high = SubtitleCue(2, 2.0, 3.0, "正确字幕", 0.99, 2)
        provider = FakePaidProvider()
        with patch(
            "captionmill.pipeline.subtitles.cv2.VideoCapture", return_value=FakeCapture()
        ):
            reviewed, summary = review_cues_with_paid_ocr(
                Path("video.mp4"),
                [low, high],
                NormalizedRoi(),
                provider,
                0.95,
                50,
            )
        self.assertEqual(provider.calls, 1)
        self.assertEqual(reviewed[0].text, "万一呢")
        self.assertEqual(reviewed[0].review["local_text"], "万一呢小")
        self.assertEqual(reviewed[1].text, "正确字幕")
        self.assertEqual(summary.requested_count, 1)
        self.assertEqual(summary.corrected_count, 1)

    def test_blank_text_does_not_trigger_paid_review(self):
        cue = SubtitleCue(1, 1.0, 2.0, "", 0.0, 1)
        self.assertFalse(needs_paid_review(cue, 0.95))

    def test_uses_representative_frame_instead_of_midpoint(self):
        cue = SubtitleCue(
            1, 182.5, 185.0, "骂a", 0.85, 1, representative_timestamp=183.5
        )
        provider = FakePaidProvider()
        capture = FakeCapture()
        with patch(
            "captionmill.pipeline.subtitles.cv2.VideoCapture", return_value=capture
        ):
            review_cues_with_paid_ocr(
                Path("video.mp4"), [cue], NormalizedRoi(), provider, 0.95, 50
            )
        self.assertEqual(capture.last_position_ms, 183500.0)

    def test_confirmed_empty_text_removes_false_positive(self):
        cue = SubtitleCue(1, 10.0, 11.0, "一", 0.8, 1)
        provider = FakePaidProvider()
        provider.recognize = lambda _image: PaidOcrResult("", None, provider.name)
        with patch(
            "captionmill.pipeline.subtitles.cv2.VideoCapture", return_value=FakeCapture()
        ):
            reviewed, summary = review_cues_with_paid_ocr(
                Path("video.mp4"), [cue], NormalizedRoi(), provider, 0.95, 50
            )
        self.assertEqual(reviewed, [])
        self.assertEqual(summary.removed_count, 1)


class AliyunBailianProviderTests(unittest.TestCase):
    def test_parses_structured_response(self):
        response = FakeResponse(
            {
                "id": "request-123",
                "choices": [{"message": {"content": '{"text":"万一呢"}'}}],
            }
        )
        with patch.dict(
            os.environ, {"DASHSCOPE_API_KEY": "test-api-key"}, clear=False
        ), patch(
            "captionmill.paid_ocr.aliyun_bailian.requests.post", return_value=response
        ) as request:
            provider = AliyunBailianVisionProvider()
            result = provider.recognize(np.zeros((100, 300, 3), dtype=np.uint8))
        self.assertEqual(request.call_count, 1)
        self.assertEqual(result.text, "万一呢")
        self.assertIsNone(result.confidence)
        self.assertEqual(result.request_id, "request-123")


if __name__ == "__main__":
    unittest.main()
