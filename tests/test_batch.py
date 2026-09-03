import json
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from captionmill.batch import (
    BatchManager,
    BatchSettings,
    JobStore,
    REQUIRED_OUTPUT_FILES,
    SUCCESS_MARKER,
    run_video_job,
)


def write_valid_output(video_path, output_dir, **_kwargs):
    del video_path
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in REQUIRED_OUTPUT_FILES:
        path = output_dir / name
        if name == "process_report.json":
            path.write_text('{"status":"SUCCESS"}', encoding="utf-8")
        elif name.endswith(".json"):
            path.write_text("{}", encoding="utf-8")
        else:
            path.write_text("测试\n", encoding="utf-8")


class JobStoreTests(unittest.TestCase):
    def test_migrates_existing_database_without_portable_path_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "captionmill.db"
            connection = sqlite3.connect(database)
            connection.execute(
                """
                CREATE TABLE jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_path TEXT NOT NULL UNIQUE,
                    filename TEXT NOT NULL,
                    output_name TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    modified_ns INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    output_directory TEXT,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT
                )
                """
            )
            connection.commit()
            connection.close()
            with JobStore(database) as store:
                columns = {
                    row[1]
                    for row in store.connection.execute("PRAGMA table_info(jobs)")
                }
            self.assertTrue(
                {
                    "video_id",
                    "input_root",
                    "source_relative_path",
                    "output_relative_directory",
                }.issubset(columns)
            )

    def test_scans_flat_video_directory_and_recovers_running(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            videos = root / "videos"
            videos.mkdir()
            (videos / "第一集.mp4").write_bytes(b"video")
            (videos / "说明.txt").write_text("ignore", encoding="utf-8")
            with JobStore(root / "output" / "captionmill.db") as store:
                self.assertEqual(store.scan_directory(videos), 1)
                job = store.list_jobs()[0]
                self.assertEqual(job["status"], "PENDING")
                self.assertEqual(job["source_relative_path"], "第一集.mp4")
                self.assertEqual(job["output_relative_directory"], "第一集.mp4")
                self.assertTrue(job["video_id"])
                store.mark_running(job["id"])
                self.assertEqual(store.recover_interrupted(), 1)
                self.assertEqual(store.list_jobs()[0]["status"], "PENDING")

    def test_reset_deletes_old_result_and_returns_to_pending(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            videos = root / "videos"
            videos.mkdir()
            video = videos / "第一集.mp4"
            video.write_bytes(b"video")
            manager = BatchManager(root / "output")
            try:
                manager.store.scan_directory(videos)
                job = manager.store.list_jobs()[0]
                final_dir = manager.output_root / video.name
                final_dir.mkdir(parents=True)
                (final_dir / SUCCESS_MARKER).write_text("{}", encoding="utf-8")
                count = manager.store.reset_jobs([job["id"]], manager.output_root)
                self.assertEqual(count, 1)
                self.assertFalse(final_dir.exists())
                self.assertEqual(manager.store.list_jobs()[0]["status"], "PENDING")
            finally:
                manager.close()

    def test_reset_refuses_to_delete_path_outside_output_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            videos = root / "videos"
            videos.mkdir()
            video = videos / "第一集.mp4"
            video.write_bytes(b"video")
            outside = root / "cannot-delete"
            outside.mkdir()
            manager = BatchManager(root / "output")
            try:
                manager.store.scan_directory(videos)
                job = manager.store.list_jobs()[0]
                manager.store.connection.execute(
                    "UPDATE jobs SET output_directory=? WHERE id=?",
                    (str(outside), job["id"]),
                )
                manager.store.connection.commit()
                with self.assertRaises(ValueError):
                    manager.store.reset_jobs([job["id"]], manager.output_root)
                self.assertTrue(outside.is_dir())
            finally:
                manager.close()

    def test_recover_records_atomically_published_result_after_crash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            videos = root / "videos"
            videos.mkdir()
            video = videos / "第一集.mp4"
            video.write_bytes(b"video")
            manager = BatchManager(root / "output")
            try:
                manager.store.scan_directory(videos)
                job = manager.store.list_jobs()[0]
                manager.store.mark_running(job["id"])
                final_dir = manager.output_root / video.name
                write_valid_output(video, final_dir)
                (final_dir / SUCCESS_MARKER).write_text(
                    json.dumps(
                        {
                            "job_id": job["id"],
                            "video_id": job["video_id"],
                            "source_path": str(video.resolve()),
                        }
                    ),
                    encoding="utf-8",
                )
                manager.recover()
                recovered = manager.store.list_jobs()[0]
                self.assertEqual(recovered["status"], "SUCCESS")
                self.assertEqual(recovered["output_directory"], str(final_dir))
            finally:
                manager.close()


class SelectedBatchTests(unittest.TestCase):
    def _manager_with_two_videos(self, root: Path) -> tuple[BatchManager, list[dict]]:
        videos = root / "videos"
        videos.mkdir()
        (videos / "第一集.mp4").write_bytes(b"video-1")
        (videos / "第二集.mp4").write_bytes(b"video-2")
        manager = BatchManager(root / "output")
        manager.store.scan_directory(videos)
        return manager, manager.store.list_jobs()

    def test_run_only_processes_selected_pending_jobs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manager, jobs = self._manager_with_two_videos(root)
            try:
                settings = BatchSettings(output_root=str(manager.output_root))
                with (
                    patch("captionmill.batch.ProcessPoolExecutor", ThreadPoolExecutor),
                    patch("captionmill.batch.process_video", side_effect=write_valid_output),
                ):
                    results = manager.run(settings, workers=2, job_ids=[jobs[1]["id"]])
                self.assertEqual([result.job_id for result in results], [jobs[1]["id"]])
                statuses = {
                    job["id"]: job["status"] for job in manager.store.list_jobs()
                }
                self.assertEqual(statuses[jobs[0]["id"]], "PENDING")
                self.assertEqual(statuses[jobs[1]["id"]], "SUCCESS")
            finally:
                manager.close()

    def test_run_without_selection_processes_all_pending_jobs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manager, jobs = self._manager_with_two_videos(root)
            try:
                settings = BatchSettings(output_root=str(manager.output_root))
                with (
                    patch("captionmill.batch.ProcessPoolExecutor", ThreadPoolExecutor),
                    patch("captionmill.batch.process_video", side_effect=write_valid_output),
                ):
                    results = manager.run(settings, workers=2)
                self.assertEqual(
                    {result.job_id for result in results},
                    {job["id"] for job in jobs},
                )
                self.assertTrue(
                    all(job["status"] == "SUCCESS" for job in manager.store.list_jobs())
                )
            finally:
                manager.close()


class TransactionalOutputTests(unittest.TestCase):
    def test_success_preserves_nested_input_hierarchy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_root = root / "佛学知识"
            video = input_root / "2022" / "课程" / "第一讲.mp4"
            video.parent.mkdir(parents=True)
            video.write_bytes(b"video")
            output_root = root / "output"
            relative = "2022/课程/第一讲.mp4"
            settings = BatchSettings(output_root=str(output_root))
            with patch("captionmill.batch.process_video", side_effect=write_valid_output):
                result = run_video_job(
                    1,
                    str(video),
                    "video-id-1",
                    str(input_root),
                    relative,
                    relative,
                    settings,
                )
            self.assertTrue(result.success)
            self.assertEqual(
                Path(result.output_directory), output_root / "2022" / "课程" / "第一讲.mp4"
            )

    def test_success_is_published_as_complete_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "视频.mp4"
            video.write_bytes(b"video")
            settings = BatchSettings(output_root=str(root / "output"))
            with patch("captionmill.batch.process_video", side_effect=write_valid_output):
                result = run_video_job(
                    1,
                    str(video),
                    "video-id-1",
                    str(root),
                    video.name,
                    video.name,
                    settings,
                )
            self.assertTrue(result.success)
            final_dir = Path(result.output_directory)
            self.assertTrue((final_dir / SUCCESS_MARKER).is_file())
            marker = json.loads((final_dir / SUCCESS_MARKER).read_text(encoding="utf-8"))
            self.assertEqual(marker["job_id"], 1)

    def test_failure_removes_stage_and_never_creates_final_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "视频.mp4"
            video.write_bytes(b"video")
            settings = BatchSettings(output_root=str(root / "output"))
            with patch(
                "captionmill.batch.process_video", side_effect=RuntimeError("网络中断")
            ):
                result = run_video_job(
                    1,
                    str(video),
                    "video-id-1",
                    str(root),
                    video.name,
                    video.name,
                    settings,
                )
            self.assertFalse(result.success)
            self.assertFalse((root / "output" / video.name).exists())
            work_root = root / "output" / ".work"
            self.assertEqual(list(work_root.iterdir()), [])


class NestedDirectoryTests(unittest.TestCase):
    def test_recursively_scans_and_mirrors_relative_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_root = root / "佛学知识"
            nested = input_root / "2022" / "禅修课程"
            nested.mkdir(parents=True)
            video = nested / "第一讲.mp4"
            video.write_bytes(b"video")
            with JobStore(root / "output" / "captionmill.db") as store:
                self.assertEqual(store.scan_directory(input_root), 1)
                job = store.list_jobs()[0]
                expected = "2022/禅修课程/第一讲.mp4"
                self.assertEqual(job["source_relative_path"], expected)
                self.assertEqual(job["output_relative_directory"], expected)
                first_video_id = job["video_id"]
                store.scan_directory(input_root)
                self.assertEqual(store.list_jobs()[0]["video_id"], first_video_id)

                moved_root = root / "别人电脑上的佛学知识"
                input_root.rename(moved_root)
                store.scan_directory(moved_root)
                moved_job = store.list_jobs()[0]
                self.assertEqual(moved_job["video_id"], first_video_id)
                self.assertEqual(
                    moved_job["source_path"],
                    str((moved_root / "2022" / "禅修课程" / "第一讲.mp4").resolve()),
                )

    def test_rejects_output_directory_inside_input_tree(self):
        with tempfile.TemporaryDirectory() as directory:
            input_root = Path(directory) / "videos"
            input_root.mkdir()
            output_root = input_root / "output"
            with JobStore(output_root / "captionmill.db") as store:
                with self.assertRaises(ValueError):
                    store.scan_directory(input_root)


if __name__ == "__main__":
    unittest.main()
