from __future__ import annotations

import json
import os
import shutil
import sqlite3
import traceback
import uuid
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable

from captionmill.pipeline.subtitles import process_video


VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".m4v", ".webm"}
REQUIRED_OUTPUT_FILES = {
    "subtitle.json",
    "subtitle.srt",
    "subtitle.unfiltered.json",
    "subtitle.unfiltered.srt",
    "metadata.json",
    "process_report.json",
}
SUCCESS_MARKER = "_SUCCESS"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _portable_relative_path(value: str) -> Path:
    """把数据库中的 POSIX 相对路径安全转换为当前系统路径。"""
    portable = PurePosixPath(value)
    if portable.is_absolute() or not portable.parts or ".." in portable.parts:
        raise ValueError(f"非法的相对路径：{value}")
    return Path(*portable.parts)


def _output_path_inside_root(output_root: Path, candidate: Path) -> Path:
    """验证所有发布和删除目标都严格位于用户指定的 Output 内部。"""
    resolved_root = output_root.expanduser().resolve()
    resolved_candidate = candidate.expanduser().resolve()
    if resolved_candidate == resolved_root or not resolved_candidate.is_relative_to(
        resolved_root
    ):
        raise ValueError(f"结果路径超出 Output 根目录：{resolved_candidate}")
    return resolved_candidate


@dataclass(frozen=True)
class BatchSettings:
    """传入工作进程的批量处理参数。"""

    output_root: str
    paid_ocr_config: str | None = None
    sample_rate: float = 2.0
    minimum_confidence: float = 0.70
    similarity_threshold: float = 0.84
    skip_start: float = 10.0
    skip_end: float = 35.0


@dataclass(frozen=True)
class JobResult:
    job_id: int
    success: bool
    output_directory: str | None = None
    error: str | None = None


def validate_completed_output(output_dir: Path) -> None:
    """确认所有正式文件存在、JSON 可解析且报告明确为成功。"""
    missing = sorted(name for name in REQUIRED_OUTPUT_FILES if not (output_dir / name).is_file())
    if missing:
        raise RuntimeError(f"结果缺少文件：{', '.join(missing)}")
    for name in ("subtitle.json", "subtitle.unfiltered.json", "metadata.json"):
        json.loads((output_dir / name).read_text(encoding="utf-8"))
    report = json.loads((output_dir / "process_report.json").read_text(encoding="utf-8"))
    if report.get("status") != "SUCCESS":
        raise RuntimeError("处理报告没有标记为 SUCCESS")


def _write_success_marker(
    stage_dir: Path,
    source_path: Path,
    job_id: int,
    video_id: str,
    source_relative_path: str,
) -> None:
    marker = {
        "job_id": job_id,
        "video_id": video_id,
        "source_path": str(source_path),
        "source_relative_path": source_relative_path,
        "completed_at": _now(),
    }
    (stage_dir / SUCCESS_MARKER).write_text(
        json.dumps(marker, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def run_video_job(
    job_id: int,
    source_path_value: str,
    video_id: str,
    input_root_value: str,
    source_relative_path: str,
    output_relative_directory: str,
    settings: BatchSettings,
) -> JobResult:
    """工作进程入口：正式目录要么完整出现，要么完全不存在。"""
    source_path = Path(source_path_value)
    output_root = Path(settings.output_root)
    work_root = output_root / ".work"
    stage_dir = work_root / f"job-{job_id}-{uuid.uuid4().hex}"
    final_dir = _output_path_inside_root(
        output_root,
        output_root / _portable_relative_path(output_relative_directory),
    )
    stage_dir.mkdir(parents=True, exist_ok=False)
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        process_video(
            video_path=source_path,
            output_dir=stage_dir,
            sample_rate=settings.sample_rate,
            minimum_confidence=settings.minimum_confidence,
            similarity_threshold=settings.similarity_threshold,
            skip_start=settings.skip_start,
            skip_end=settings.skip_end,
            paid_ocr_config_path=(
                Path(settings.paid_ocr_config) if settings.paid_ocr_config else None
            ),
            video_id=video_id,
            input_root=Path(input_root_value),
            source_relative_path=source_relative_path,
            output_relative_directory=output_relative_directory,
        )
        validate_completed_output(stage_dir)
        _write_success_marker(
            stage_dir, source_path, job_id, video_id, source_relative_path
        )
        if final_dir.exists():
            raise RuntimeError(f"正式结果目录已经存在：{final_dir}")
        os.replace(stage_dir, final_dir)
        return JobResult(job_id, True, str(final_dir))
    except BaseException as exc:
        shutil.rmtree(stage_dir, ignore_errors=True)
        return JobResult(
            job_id,
            False,
            error="".join(traceback.format_exception_only(type(exc), exc)).strip(),
        )


class JobStore:
    """SQLite 任务清单；只有调度主进程读写，工作进程不碰数据库。"""

    def __init__(self, database_path: Path) -> None:
        self.path = database_path.expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self._create_schema()

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> JobStore:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def _create_schema(self) -> None:
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_path TEXT NOT NULL UNIQUE,
                filename TEXT NOT NULL,
                output_name TEXT NOT NULL,
                video_id TEXT,
                input_root TEXT,
                source_relative_path TEXT,
                output_relative_directory TEXT,
                file_size INTEGER NOT NULL,
                modified_ns INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'PENDING'
                    CHECK(status IN ('PENDING','RUNNING','SUCCESS','FAILED')),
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
        existing_columns = {
            str(row[1]) for row in self.connection.execute("PRAGMA table_info(jobs)")
        }
        migrations = {
            "video_id": "TEXT",
            "input_root": "TEXT",
            "source_relative_path": "TEXT",
            "output_relative_directory": "TEXT",
        }
        for name, declaration in migrations.items():
            if name not in existing_columns:
                self.connection.execute(
                    f"ALTER TABLE jobs ADD COLUMN {name} {declaration}"
                )
        self.connection.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS jobs_video_id ON jobs(video_id)"
        )
        self.connection.commit()

    def recover_interrupted(self) -> int:
        """上次直接停机留下的 RUNNING 任务恢复为未处理。"""
        cursor = self.connection.execute(
            """
            UPDATE jobs
            SET status='PENDING', error=NULL, started_at=NULL, updated_at=?
            WHERE status='RUNNING'
            """,
            (_now(),),
        )
        self.connection.commit()
        return cursor.rowcount

    def mark_pending(self, job_id: int, error: str | None = None) -> None:
        self.connection.execute(
            """
            UPDATE jobs SET status='PENDING', output_directory=NULL, error=?,
                started_at=NULL, finished_at=NULL, updated_at=? WHERE id=?
            """,
            (error, _now(), job_id),
        )
        self.connection.commit()

    def scan_directory(self, input_dir: Path) -> int:
        input_dir = input_dir.expanduser().resolve()
        if not input_dir.is_dir():
            raise FileNotFoundError(input_dir)
        output_root = self.path.parent
        if output_root == input_dir or output_root.is_relative_to(input_dir):
            raise ValueError("输出目录不能位于输入目录内部")
        videos: list[Path] = []
        for directory, directory_names, file_names in os.walk(
            input_dir, followlinks=False
        ):
            directory_path = Path(directory)
            directory_names[:] = sorted(
                name
                for name in directory_names
                if not (directory_path / name).is_symlink()
            )
            for name in sorted(file_names):
                path = directory_path / name
                if (
                    not path.is_symlink()
                    and path.suffix.lower() in VIDEO_EXTENSIONS
                ):
                    videos.append(path.resolve())
        videos.sort(key=lambda path: path.relative_to(input_dir).as_posix())
        now = _now()
        for path in videos:
            stat = path.stat()
            source_relative_path = path.relative_to(input_dir).as_posix()
            output_relative_directory = source_relative_path
            existing = self.connection.execute(
                """
                SELECT file_size, modified_ns, status, video_id, output_directory,
                       output_relative_directory
                FROM jobs WHERE source_path=?
                """,
                (str(path),),
            ).fetchone()
            if existing is None:
                existing = self.connection.execute(
                    """
                    SELECT file_size, modified_ns, status, video_id, output_directory,
                           output_relative_directory
                    FROM jobs WHERE source_relative_path=?
                    """,
                    (source_relative_path,),
                ).fetchone()
                if existing is not None:
                    self.connection.execute(
                        "UPDATE jobs SET source_path=? WHERE source_relative_path=?",
                        (str(path), source_relative_path),
                    )
            if existing is None:
                self.connection.execute(
                    """
                    INSERT INTO jobs (
                        source_path, filename, output_name, video_id, input_root,
                        source_relative_path, output_relative_directory,
                        file_size, modified_ns, status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?)
                    """,
                    (
                        str(path),
                        path.name,
                        path.name,
                        str(uuid.uuid4()),
                        str(input_dir),
                        source_relative_path,
                        output_relative_directory,
                        stat.st_size,
                        stat.st_mtime_ns,
                        now,
                        now,
                    ),
                )
                continue

            changed = (
                int(existing["file_size"]) != stat.st_size
                or int(existing["modified_ns"]) != stat.st_mtime_ns
            )
            video_id = str(existing["video_id"] or uuid.uuid4())
            if changed:
                old_paths: list[Path] = []
                if existing["output_directory"]:
                    old_paths.append(
                        _output_path_inside_root(
                            output_root, Path(str(existing["output_directory"]))
                        )
                    )
                if existing["output_relative_directory"]:
                    old_paths.append(
                        output_root
                        / _portable_relative_path(
                            str(existing["output_relative_directory"])
                        )
                    )
                for old_final_dir in old_paths:
                    if old_final_dir.exists():
                        shutil.rmtree(old_final_dir)
                self.connection.execute(
                    """
                    UPDATE jobs SET filename=?, output_name=?, video_id=?, input_root=?,
                        source_relative_path=?, output_relative_directory=?,
                        file_size=?, modified_ns=?,
                        status='PENDING', output_directory=NULL, error=NULL,
                        started_at=NULL, finished_at=NULL, updated_at=?
                    WHERE source_path=?
                    """,
                    (
                        path.name,
                        path.name,
                        video_id,
                        str(input_dir),
                        source_relative_path,
                        output_relative_directory,
                        stat.st_size,
                        stat.st_mtime_ns,
                        now,
                        str(path),
                    ),
                )
            else:
                self.connection.execute(
                    """
                    UPDATE jobs SET filename=?, output_name=?, video_id=?, input_root=?,
                        source_relative_path=?, output_relative_directory=?, updated_at=?
                    WHERE source_path=?
                    """,
                    (
                        path.name,
                        path.name,
                        video_id,
                        str(input_dir),
                        source_relative_path,
                        output_relative_directory,
                        now,
                        str(path),
                    ),
                )
        self.connection.commit()
        return len(videos)

    def list_jobs(
        self,
        statuses: Iterable[str] | None = None,
        job_ids: Iterable[int] | None = None,
    ) -> list[dict[str, Any]]:
        """按状态和可选任务编号读取任务；不提供编号表示不限制范围。"""
        clauses: list[str] = []
        values: list[Any] = []
        if statuses:
            status_values = tuple(statuses)
            clauses.append(
                f"status IN ({','.join('?' for _ in status_values)})"
            )
            values.extend(status_values)
        if job_ids is not None:
            id_values = tuple(dict.fromkeys(int(job_id) for job_id in job_ids))
            if not id_values:
                return []
            clauses.append(f"id IN ({','.join('?' for _ in id_values)})")
            values.extend(id_values)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.connection.execute(
            f"SELECT * FROM jobs{where} ORDER BY id", values
        ).fetchall()
        return [dict(row) for row in rows]

    def mark_running(self, job_id: int) -> None:
        now = _now()
        self.connection.execute(
            """
            UPDATE jobs SET status='RUNNING', attempts=attempts+1, error=NULL,
                started_at=?, finished_at=NULL, updated_at=? WHERE id=?
            """,
            (now, now, job_id),
        )
        self.connection.commit()

    def record_result(self, result: JobResult) -> None:
        now = _now()
        self.connection.execute(
            """
            UPDATE jobs SET status=?, output_directory=?, error=?,
                finished_at=?, updated_at=? WHERE id=?
            """,
            (
                "SUCCESS" if result.success else "FAILED",
                result.output_directory if result.success else None,
                result.error,
                now,
                now,
                result.job_id,
            ),
        )
        self.connection.commit()

    def reset_jobs(self, job_ids: Iterable[int], output_root: Path) -> int:
        """明确重跑：删除旧正式结果，并把所选任务恢复为 PENDING。"""
        count = 0
        for job_id in job_ids:
            row = self.connection.execute(
                """
                SELECT output_name, output_directory, output_relative_directory
                FROM jobs WHERE id=?
                """,
                (job_id,),
            ).fetchone()
            if row is None:
                continue
            paths: list[Path] = []
            if row["output_directory"]:
                paths.append(
                    _output_path_inside_root(
                        output_root, Path(str(row["output_directory"]))
                    )
                )
            if row["output_relative_directory"]:
                paths.append(
                    output_root
                    / _portable_relative_path(str(row["output_relative_directory"]))
                )
            else:
                paths.append(output_root / "results" / str(row["output_name"]))
            for final_dir in paths:
                if final_dir.exists():
                    shutil.rmtree(final_dir)
            self.connection.execute(
                """
                UPDATE jobs SET status='PENDING', output_directory=NULL, error=NULL,
                    started_at=NULL, finished_at=NULL, updated_at=? WHERE id=?
                """,
                (_now(), job_id),
            )
            count += 1
        self.connection.commit()
        return count


class BatchManager:
    """扫描、恢复并以多进程方式调度视频任务。"""

    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root.expanduser().resolve()
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.store = JobStore(self.output_root / "captionmill.db")

    def close(self) -> None:
        self.store.close()

    def recover(self) -> int:
        """清理中间文件，并修复“结果已发布但数据库未落账”的停机窗口。"""
        work_root = self.output_root / ".work"
        if work_root.exists():
            for child in work_root.iterdir():
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
        for job in self.store.list_jobs():
            job_id = int(job["id"])
            if job.get("output_directory"):
                try:
                    final_dir = _output_path_inside_root(
                        self.output_root, Path(str(job["output_directory"]))
                    )
                except ValueError:
                    self.store.mark_pending(job_id, "结果路径超出 Output 根目录")
                    continue
            elif job.get("output_relative_directory"):
                final_dir = self.output_root / _portable_relative_path(
                    str(job["output_relative_directory"])
                )
            else:
                final_dir = self.output_root / "results" / str(job["output_name"])
            if str(job["status"]) == "SUCCESS":
                try:
                    validate_completed_output(final_dir)
                    marker = json.loads(
                        (final_dir / SUCCESS_MARKER).read_text(encoding="utf-8")
                    )
                    if job.get("video_id") and marker.get("video_id") not in {
                        None,
                        job["video_id"],
                    }:
                        raise RuntimeError("成功标记与 Video ID 不匹配")
                except Exception:
                    shutil.rmtree(final_dir, ignore_errors=True)
                    self.store.mark_pending(job_id, "上次成功结果不完整，已等待重跑")
                continue
            if final_dir.exists():
                try:
                    validate_completed_output(final_dir)
                    marker = json.loads(
                        (final_dir / SUCCESS_MARKER).read_text(encoding="utf-8")
                    )
                    if marker.get("source_path") != str(job["source_path"]):
                        raise RuntimeError("成功标记与源视频不匹配")
                    if marker.get("video_id") != job.get("video_id"):
                        raise RuntimeError("成功标记与 Video ID 不匹配")
                    self.store.record_result(JobResult(job_id, True, str(final_dir)))
                except Exception:
                    shutil.rmtree(final_dir, ignore_errors=True)
        return self.store.recover_interrupted()

    def run(
        self,
        settings: BatchSettings,
        workers: int = 2,
        should_stop: Callable[[], bool] | None = None,
        on_result: Callable[[JobResult], None] | None = None,
        job_ids: Iterable[int] | None = None,
    ) -> list[JobResult]:
        if workers < 1:
            raise ValueError("并发进程数必须至少为 1")
        jobs = self.store.list_jobs(["PENDING"], job_ids=job_ids)
        results: list[JobResult] = []
        with ProcessPoolExecutor(max_workers=workers) as executor:
            pending_jobs = iter(jobs)
            futures = {}

            def submit_next() -> bool:
                if should_stop is not None and should_stop():
                    return False
                try:
                    job = next(pending_jobs)
                except StopIteration:
                    return False
                self.store.mark_running(int(job["id"]))
                future = executor.submit(
                    run_video_job,
                    int(job["id"]),
                    str(job["source_path"]),
                    str(job["video_id"]),
                    str(job["input_root"]),
                    str(job["source_relative_path"]),
                    str(job["output_relative_directory"]),
                    settings,
                )
                futures[future] = int(job["id"])
                return True

            for _ in range(min(workers, len(jobs))):
                submit_next()
            while futures:
                completed, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in completed:
                    job_id = futures.pop(future)
                    try:
                        result = future.result()
                    except BaseException as exc:
                        result = JobResult(job_id, False, error=str(exc))
                    self.store.record_result(result)
                    results.append(result)
                    if on_result is not None:
                        on_result(result)
                    submit_next()
        return results


def settings_to_dict(settings: BatchSettings) -> dict[str, Any]:
    return asdict(settings)
