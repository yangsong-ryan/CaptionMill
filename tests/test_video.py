import unittest
from pathlib import Path

from captionmill.pipeline.video import (
    NormalizedRoi,
    parse_filename_metadata,
    representative_timestamps,
)
from captionmill.ocr.rapid import OcrFragment, merge_fragments


class NormalizedRoiTests(unittest.TestCase):
    def test_builds_pixel_crop_filter(self) -> None:
        roi = NormalizedRoi(x=0.1, y=0.8, width=0.8, height=0.15)
        self.assertEqual(roi.crop_filter(1920, 1080), "crop=1536:162:192:864")

    def test_rejects_roi_outside_frame(self) -> None:
        with self.assertRaises(ValueError):
            NormalizedRoi(x=0.5, y=0.8, width=0.6, height=0.3)


class RepresentativeTimestampTests(unittest.TestCase):
    def test_spreads_samples_inside_video_bounds(self) -> None:
        self.assertEqual(representative_timestamps(60, 5), [10, 20, 30, 40, 50])


class FilenameMetadataTests(unittest.TestCase):
    def test_parses_date_number_title_and_technical_label(self) -> None:
        metadata = parse_filename_metadata(
            Path("220626 №51657 要心如清凉月 H265-超清-1080P.mp4")
        )
        self.assertEqual(metadata["date_code"], "220626")
        self.assertEqual(metadata["content_number"], "51657")
        self.assertEqual(metadata["title"], "要心如清凉月")
        self.assertEqual(metadata["technical_label"], "H265-超清-1080P")


class OcrMergeTests(unittest.TestCase):
    def test_merges_fragments_from_left_to_right(self) -> None:
        right = OcrFragment("隔两天又忘了", 0.9, [[100, 0], [200, 0], [200, 20], [100, 20]])
        left = OcrFragment("修得忘了", 1.0, [[0, 0], [90, 0], [90, 20], [0, 20]])
        result = merge_fragments([right, left])
        self.assertEqual(result.text, "修得忘了隔两天又忘了")
        self.assertAlmostEqual(result.confidence, 0.95)


if __name__ == "__main__":
    unittest.main()
