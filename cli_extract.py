"""
Command-line interface for extracting Trip Pool rides from video(s) to Excel/CSV.

Usage:
    python cli_extract.py path/to/video.mp4 -o trips.xlsx
    python cli_extract.py path/to/videos_folder -o combined_trips.xlsx --fps 5 --mode hybrid
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

from rapidocr_onnxruntime import RapidOCR

from exporter import results_to_dataframe, save_excel
from extractor import extract_trips_from_video

VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v")


def collect_videos(inputs: list[str]) -> list[str]:
    paths: list[str] = []
    for inp in inputs:
        if os.path.isdir(inp):
            for entry in sorted(os.listdir(inp)):
                if entry.lower().endswith(VIDEO_EXTS):
                    paths.append(os.path.join(inp, entry))
        elif os.path.isfile(inp):
            paths.append(inp)
        else:
            for m in sorted(glob.glob(inp)):
                if os.path.isfile(m):
                    paths.append(m)
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract Trip Pool ride data and timestamps from screen-recording videos."
    )
    parser.add_argument("inputs", nargs="+", help="Video file(s), glob, or folder path")
    parser.add_argument("-o", "--output", default="extracted_trips.xlsx", help="Output .xlsx path")
    parser.add_argument("--csv", default="", help="Optional output .csv path")
    parser.add_argument("--fps", type=float, default=5.0, help="Sampling FPS (default: 5.0)")
    parser.add_argument(
        "--mode",
        choices=["hybrid", "winocr_fast", "rapid_only"],
        default="hybrid",
        help="OCR mode (default: hybrid)",
    )
    parser.add_argument("--date", default="", help="Optional recording date (YYYY-MM-DD)")
    parser.add_argument(
        "--start-time",
        default="",
        help="Optional exact start wall-clock HH:MM:SS (overrides auto clock calibration)",
    )

    args = parser.parse_args()
    videos = collect_videos(args.inputs)
    if not videos:
        print("Error: No video files found matching input.", file=sys.stderr)
        return 1

    cores = os.cpu_count() or 4
    ocr_engine = RapidOCR(
        use_cls=False,
        intra_op_num_threads=min(6, cores),
        inter_op_num_threads=1,
    )

    results = []
    for i, vp in enumerate(videos, start=1):
        print(f"[{i}/{len(videos)}] Processing: {vp}", flush=True)

        def on_prog(frac: float, msg: str) -> None:
            print(f"  {int(frac * 100):3d}% - {msg}", flush=True)

        res = extract_trips_from_video(
            video_path=vp,
            sample_fps=args.fps,
            ocr_mode=args.mode,
            manual_start_hhmmss=args.start_time or None,
            progress_cb=on_prog,
            ocr_engine=ocr_engine,
        )
        print(
            f"  -> Extracted {len(res.trips)} trips in {res.processing_sec:.1f}s "
            f"(calibrated start: {res.clock_start_calibrated or 'N/A'})",
            flush=True,
        )
        results.append(res)

    main_df, audit_df = results_to_dataframe(results, recording_date=args.date or None)
    save_excel(args.output, main_df, audit_df, results=results)
    print(f"\nSaved Excel spreadsheet: {os.path.abspath(args.output)} ({len(main_df)} rows)")

    if args.csv:
        main_df.to_csv(args.csv, index=False, encoding="utf-8-sig")
        print(f"Saved CSV: {os.path.abspath(args.csv)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
