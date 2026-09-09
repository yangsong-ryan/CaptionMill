from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from captionmill.batch import BatchManager, BatchSettings
from captionmill.pipeline.video import (
    NormalizedRoi,
    VideoToolError,
    extract_frame,
    probe_video,
    representative_timestamps,
)
from captionmill.ocr import RapidOcrEngine
from captionmill.pipeline.subtitles import filter_existing_output, process_video


def _roi_from_args(args: argparse.Namespace) -> NormalizedRoi:
    return NormalizedRoi(args.roi_x, args.roi_y, args.roi_width, args.roi_height)


def _inspect(args: argparse.Namespace) -> int:
    metadata = probe_video(args.video)
    print(json.dumps(metadata.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _sample(args: argparse.Namespace) -> int:
    metadata = probe_video(args.video)
    output_dir = args.output.expanduser().resolve()
    full_dir = output_dir / "full"
    subtitle_dir = output_dir / "subtitle"
    roi = _roi_from_args(args)
    samples: list[dict[str, object]] = []

    for index, timestamp in enumerate(
        representative_timestamps(metadata.duration_seconds, args.count), start=1
    ):
        stem = f"sample_{index:02d}_{timestamp:09.3f}s"
        full_path = extract_frame(args.video, timestamp, full_dir / f"{stem}.jpg")
        subtitle_path = extract_frame(
            args.video,
            timestamp,
            subtitle_dir / f"{stem}.jpg",
            roi=roi,
            metadata=metadata,
        )
        samples.append(
            {
                "timestamp_seconds": round(timestamp, 3),
                "full_frame": str(full_path),
                "subtitle_crop": str(subtitle_path),
            }
        )

    manifest = {
        "video": metadata.to_dict(),
        "roi": asdict(roi),
        "samples": samples,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def _ocr_directory(args: argparse.Namespace) -> int:
    input_dir = args.input.expanduser().resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError(input_dir)
    image_paths = sorted(
        path
        for path in input_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    engine = RapidOcrEngine()
    records = []
    for image_path in image_paths:
        result = engine.recognize(image_path)
        records.append({"image": str(image_path), **result.to_dict()})

    payload = {"input_directory": str(input_dir), "results": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _process(args: argparse.Namespace) -> int:
    report = process_video(
        video_path=args.video,
        output_dir=args.output,
        sample_rate=args.sample_rate,
        roi=_roi_from_args(args),
        minimum_confidence=args.minimum_confidence,
        similarity_threshold=args.similarity_threshold,
        skip_start=args.skip_start,
        skip_end=args.skip_end,
        paid_ocr_config_path=args.paid_ocr_config,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _filter_output(args: argparse.Namespace) -> int:
    report = filter_existing_output(args.output, args.skip_start, args.skip_end)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _batch_scan(args: argparse.Namespace) -> int:
    manager = BatchManager(args.output_root)
    try:
        recovered = manager.recover()
        discovered = manager.store.scan_directory(args.input)
        jobs = manager.store.list_jobs()
        print(
            json.dumps(
                {
                    "discovered_video_count": discovered,
                    "recovered_interrupted_count": recovered,
                    "database": str(manager.store.path),
                    "jobs": jobs,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    finally:
        manager.close()
    return 0


def _batch_list(args: argparse.Namespace) -> int:
    manager = BatchManager(args.output_root)
    try:
        jobs = manager.store.list_jobs()
        counts: dict[str, int] = {}
        for job in jobs:
            status = str(job["status"])
            counts[status] = counts.get(status, 0) + 1
        print(
            json.dumps(
                {"database": str(manager.store.path), "counts": counts, "jobs": jobs},
                ensure_ascii=False,
                indent=2,
            )
        )
    finally:
        manager.close()
    return 0


def _batch_run(args: argparse.Namespace) -> int:
    manager = BatchManager(args.output_root)
    try:
        recovered = manager.recover()
        discovered = manager.store.scan_directory(args.input)
        settings = BatchSettings(
            output_root=str(args.output_root.expanduser().resolve()),
            paid_ocr_config=(
                str(args.paid_ocr_config.expanduser().resolve())
                if args.paid_ocr_config
                else None
            ),
            sample_rate=args.sample_rate,
            minimum_confidence=args.minimum_confidence,
            similarity_threshold=args.similarity_threshold,
            skip_start=args.skip_start,
            skip_end=args.skip_end,
        )
        results = manager.run(settings, workers=args.workers)
        print(
            json.dumps(
                {
                    "discovered_video_count": discovered,
                    "recovered_interrupted_count": recovered,
                    "processed_count": len(results),
                    "success_count": sum(item.success for item in results),
                    "failed_count": sum(not item.success for item in results),
                    "results": [asdict(item) for item in results],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if all(item.success for item in results) else 2
    finally:
        manager.close()


def _batch_reset(args: argparse.Namespace) -> int:
    manager = BatchManager(args.output_root)
    try:
        reset_count = manager.store.reset_jobs(args.job_id, manager.output_root)
        print(json.dumps({"reset_count": reset_count}, ensure_ascii=False, indent=2))
    finally:
        manager.close()
    return 0


def _web(args: argparse.Namespace) -> int:
    from captionmill.webserver import serve_web

    serve_web(host=args.host, port=args.port, open_browser=not args.no_browser)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="captionmill", description="可靠的本地批量视频硬字幕提取工具"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect", help="查看视频元数据")
    inspect_parser.add_argument("--video", type=Path, required=True)
    inspect_parser.set_defaults(handler=_inspect)

    sample_parser = subparsers.add_parser(
        "sample", help="抽取代表画面和字幕裁剪图"
    )
    sample_parser.add_argument("--video", type=Path, required=True)
    sample_parser.add_argument("--output", type=Path, required=True)
    sample_parser.add_argument("--count", type=int, default=5)
    sample_parser.add_argument("--roi-x", type=float, default=0.0)
    sample_parser.add_argument("--roi-y", type=float, default=0.80)
    sample_parser.add_argument("--roi-width", type=float, default=1.0)
    sample_parser.add_argument("--roi-height", type=float, default=0.17)
    sample_parser.set_defaults(handler=_sample)

    ocr_parser = subparsers.add_parser(
        "ocr-directory", help="识别并合并目录中的字幕图片"
    )
    ocr_parser.add_argument("--input", type=Path, required=True)
    ocr_parser.add_argument("--output", type=Path, required=True)
    ocr_parser.set_defaults(handler=_ocr_directory)

    process_parser = subparsers.add_parser(
        "process", help="处理单个视频并输出 JSON、SRT 和处理报告"
    )
    process_parser.add_argument("--video", type=Path, required=True)
    process_parser.add_argument(
        "--output",
        type=Path,
        help="结果目录；不填写时按完整视频文件名自动创建",
    )
    process_parser.add_argument("--sample-rate", type=float, default=2.0)
    process_parser.add_argument("--minimum-confidence", type=float, default=0.70)
    process_parser.add_argument("--similarity-threshold", type=float, default=0.84)
    process_parser.add_argument(
        "--skip-start", type=float, default=0.0, help="跳过片头秒数"
    )
    process_parser.add_argument(
        "--skip-end", type=float, default=0.0, help="跳过片尾秒数"
    )
    process_parser.add_argument(
        "--paid-ocr-config",
        type=Path,
        help="可选的付费 OCR 配置文件；不填写时完全不调用云端",
    )
    process_parser.add_argument("--roi-x", type=float, default=0.0)
    process_parser.add_argument("--roi-y", type=float, default=0.80)
    process_parser.add_argument("--roi-width", type=float, default=1.0)
    process_parser.add_argument("--roi-height", type=float, default=0.17)
    process_parser.set_defaults(handler=_process)

    filter_parser = subparsers.add_parser(
        "filter-output", help="不重复 OCR，重新过滤已有结果的片头和片尾"
    )
    filter_parser.add_argument("--output", type=Path, required=True)
    filter_parser.add_argument("--skip-start", type=float, required=True)
    filter_parser.add_argument("--skip-end", type=float, required=True)
    filter_parser.set_defaults(handler=_filter_output)

    batch_scan_parser = subparsers.add_parser(
        "batch-scan", help="扫描文件夹并创建或更新批量任务清单"
    )
    batch_scan_parser.add_argument("--input", type=Path, required=True)
    batch_scan_parser.add_argument("--output-root", type=Path, required=True)
    batch_scan_parser.set_defaults(handler=_batch_scan)

    batch_list_parser = subparsers.add_parser(
        "batch-list", help="查看全部视频任务及其状态"
    )
    batch_list_parser.add_argument("--output-root", type=Path, required=True)
    batch_list_parser.set_defaults(handler=_batch_list)

    batch_run_parser = subparsers.add_parser(
        "batch-run", help="扫描文件夹并多进程处理所有等待任务"
    )
    batch_run_parser.add_argument("--input", type=Path, required=True)
    batch_run_parser.add_argument("--output-root", type=Path, required=True)
    batch_run_parser.add_argument(
        "--workers", type=int, default=2, help="并发工作进程数，8 核电脑建议 2 到 4"
    )
    batch_run_parser.add_argument("--sample-rate", type=float, default=2.0)
    batch_run_parser.add_argument("--minimum-confidence", type=float, default=0.70)
    batch_run_parser.add_argument("--similarity-threshold", type=float, default=0.84)
    batch_run_parser.add_argument("--skip-start", type=float, default=10.0)
    batch_run_parser.add_argument("--skip-end", type=float, default=35.0)
    batch_run_parser.add_argument("--paid-ocr-config", type=Path)
    batch_run_parser.set_defaults(handler=_batch_run)

    batch_reset_parser = subparsers.add_parser(
        "batch-reset", help="删除所选任务的旧结果并恢复为等待处理"
    )
    batch_reset_parser.add_argument("--output-root", type=Path, required=True)
    batch_reset_parser.add_argument("--job-id", type=int, nargs="+", required=True)
    batch_reset_parser.set_defaults(handler=_batch_reset)

    web_parser = subparsers.add_parser("web", help="启动批量处理 Web 前台")
    web_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="监听地址；默认仅本机访问，远程访问可使用 0.0.0.0",
    )
    web_parser.add_argument("--port", type=int, default=8765)
    web_parser.add_argument(
        "--no-browser", action="store_true", help="启动后不自动打开浏览器"
    )
    web_parser.set_defaults(handler=_web)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.handler(args))
    except (FileNotFoundError, ValueError, VideoToolError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
