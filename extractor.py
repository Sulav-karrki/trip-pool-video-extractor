"""
Trip Pool Video Extractor Engine.

Extracts structured ride request data and precise timeline/clock timestamps
from ride-hailing Trip Pool screen recording videos.
"""

from __future__ import annotations

import difflib
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable, Optional

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class CardDetection:
    y1: int
    y2: int
    height: int
    is_new: bool
    is_surge: bool
    sig: np.ndarray  # normalized grayscale thumbnail of inner card
    body_sig: np.ndarray  # lower-half / route+fare focused sig (ignores badges)
    crop_bgr: np.ndarray  # full card crop including top badge strip
    is_light: bool = False


@dataclass
class ParsedCard:
    fare_rs: Optional[int] = None
    passenger_name: str = ""
    rating: Optional[float] = None
    passenger_trips: str = ""
    pickup_km: Optional[float] = None
    pickup_min: Optional[int] = None
    pickup_location: str = ""
    dropoff_km: Optional[float] = None
    dropoff_min: Optional[int] = None
    dropoff_location: str = ""
    is_new: bool = False
    is_surge: bool = False
    raw_rapid: str = ""
    raw_winocr: str = ""
    confidence: float = 0.0


@dataclass
class TrackedTrip:
    trip_id: int
    video_name: str
    first_seen_sec: float
    last_seen_sec: float
    clock_first: str
    clock_last: str
    settled_score: float
    parsed: ParsedCard
    crop_bgr: np.ndarray
    est_wall_first: str = ""
    est_wall_last: str = ""
    seen_at_video_start: bool = False
    seen_at_video_end: bool = False
    had_new_badge: bool = False
    had_surge_badge: bool = False
    pickup_km_history: list[float] = field(default_factory=list)
    pickup_min_history: list[int] = field(default_factory=list)
    sigs: list[np.ndarray] = field(default_factory=list)
    sample_count: int = 1
    last_seen_idx: int = 0


# ---------------------------------------------------------------------------
# Image & card segmentation helpers
# ---------------------------------------------------------------------------


def detect_is_light_theme(frame: np.ndarray) -> bool:
    """Detect whether the screen recording uses Light Mode (white bg) or Dark Mode (black bg)."""
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    left_m = gray[int(h * 0.18) : int(h * 0.88), : max(2, int(w * 0.03))]
    right_m = gray[int(h * 0.18) : int(h * 0.88), min(w - 2, int(w * 0.97)) :]
    margins = np.concatenate([left_m.ravel(), right_m.ravel()])
    return float(np.median(margins)) > 128.0


def is_trip_pool_screen(frame: np.ndarray) -> bool:
    """Quick structural sanity check supporting both Dark Mode and Light Mode."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    is_light = detect_is_light_theme(gray)
    if is_light:
        return float(np.mean(gray > 195)) > 0.55
    return float(np.mean(gray < 60)) > 0.55


def detect_cards_in_frame(frame: np.ndarray) -> list[CardDetection]:
    """
    Detect non-skeleton ride cards in the Trip Pool body area.
    Supports both Dark Mode (dark cards on black) and Light Mode (light-gray cards on white),
    using resolution-independent ratios so any phone recording resolution works.
    """
    h, w = frame.shape[:2]
    y_top = int(h * 0.19)
    y_bot = int(h * 0.90)
    if y_bot <= y_top:
        return []

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    is_light = detect_is_light_theme(gray)
    # Normalize polarity so background is ~0, card fill is ~12-40, text is ~95-255
    norm = (255 - gray) if is_light else gray

    x1, x2 = int(w * 0.08), int(w * 0.92)
    card_thresh = 8 if is_light else 17
    row_fill = np.mean(norm[y_top:y_bot, x1:x2] > card_thresh, axis=1)
    in_card = row_fill > 0.72

    segs: list[tuple[int, int]] = []
    start: Optional[int] = None
    min_card_h = max(24, int(h * 0.075))
    for i, val in enumerate(in_card):
        if val and start is None:
            start = i
        elif not val and start is not None:
            if i - start >= min_card_h:
                segs.append((y_top + start, y_top + i))
            start = None
    if start is not None and len(in_card) - start >= min_card_h:
        segs.append((y_top + start, y_top + len(in_card)))

    cards: list[CardDetection] = []
    for cy1, cy2 in segs:
        cnorm = norm[cy1:cy2, :]
        # Skeleton cards have zero high-contrast text pixels (> 95 in normalized polarity)
        text_frac = float(np.mean(cnorm > 95))
        if text_frac < 0.010:
            continue

        # Ensure it's not a partially cut off bottom sliver without route text
        ch = cy2 - cy1
        lower_half = cnorm[int(ch * 0.45) :, :]
        if lower_half.size == 0 or float(np.mean(lower_half > 95)) < 0.005:
            continue

        # Detect orange "New" pill and purple lightning pill on top border (in original BGR HSV)
        by1 = max(0, cy1 - int(h * 0.015))
        by2 = min(h, cy1 + int(h * 0.009))
        badge_roi = frame[by1:by2, int(w * 0.04) : int(w * 0.38)]
        is_new = False
        is_surge = False
        if badge_roi.size > 0:
            hsv = cv2.cvtColor(badge_roi, cv2.COLOR_BGR2HSV)
            orange_px = int(
                np.sum(
                    (hsv[:, :, 0] >= 5)
                    & (hsv[:, :, 0] <= 26)
                    & (hsv[:, :, 1] > 110)
                    & (hsv[:, :, 2] > 110)
                )
            )
            purple_px = int(
                np.sum(
                    (hsv[:, :, 0] >= 122)
                    & (hsv[:, :, 0] <= 165)
                    & (hsv[:, :, 1] > 65)
                    & (hsv[:, :, 2] > 110)
                )
            )
            min_badge_px = max(12, int((w * h) * 0.000075))
            is_new = orange_px > min_badge_px
            is_surge = purple_px > min_badge_px

        # Full inner visual signature (normalized polarity)
        iy1 = int(ch * 0.10)
        iy2 = int(ch * 0.94)
        ix1 = int(w * 0.05)
        ix2 = int(w * 0.95)
        inner_norm = cnorm[iy1:iy2, ix1:ix2]
        sig = cv2.resize(inner_norm, (128, 44), interpolation=cv2.INTER_AREA)

        # Body signature (fare + pickup/dropoff, ignoring top badges & far-right avatar)
        body_norm = cnorm[int(ch * 0.14) : int(ch * 0.94), int(w * 0.05) : int(w * 0.85)]
        body_sig = cv2.resize(body_norm, (128, 44), interpolation=cv2.INTER_AREA)

        crop_top = max(0, cy1 - int(h * 0.025))
        crop_bot = min(h, cy2 + int(h * 0.005))
        crop_bgr = frame[crop_top:crop_bot, :].copy()

        cards.append(
            CardDetection(
                y1=cy1,
                y2=cy2,
                height=ch,
                is_new=is_new,
                is_surge=is_surge,
                sig=sig,
                body_sig=body_sig,
                crop_bgr=crop_bgr,
                is_light=is_light,
            )
        )
    return cards


def visual_diff_pct(sig1: np.ndarray, sig2: np.ndarray, thresh: int = 18) -> float:
    if sig1.shape != sig2.shape:
        return 100.0
    return float(np.mean(cv2.absdiff(sig1, sig2) > thresh) * 100.0)


# ---------------------------------------------------------------------------
# OCR engines: RapidOCR + Windows Native OCR (WinRT)
# ---------------------------------------------------------------------------


_WINOCR_PS_SCRIPT = r"""
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
function Await($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    $netTask.Result
}
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($null -eq $engine) { exit 2 }

foreach ($imgPath in $args) {
    if (-not (Test-Path -LiteralPath $imgPath)) { continue }
    $file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($imgPath)) ([Windows.Storage.StorageFile])
    $stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
    $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    $result = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
    $lines = @()
    foreach ($line in $result.Lines) { $lines += $line.Text }
    [PSCustomObject]@{ file = $imgPath; lines = $lines } | ConvertTo-Json -Compress
    $stream.Dispose()
}
"""


def is_winocr_available() -> bool:
    if os.name != "nt":
        return False
    try:
        res = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
                "$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]; "
                "$e = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages(); "
                "if ($null -ne $e) { exit 0 } else { exit 1 }",
            ],
            capture_output=True,
            timeout=10,
        )
        return res.returncode == 0
    except Exception:
        return False


def run_winocr_batch(
    crops_bgr: list[np.ndarray],
    is_light_flags: Optional[list[bool]] = None,
) -> list[list[str]]:
    """Run Windows native OCR on a batch of card crops in a single PowerShell call."""
    if not crops_bgr or os.name != "nt":
        return [[] for _ in crops_bgr]

    results: list[list[str]] = [[] for _ in crops_bgr]
    with tempfile.TemporaryDirectory(prefix="trip_winocr_") as tmpdir:
        ps_path = os.path.join(tmpdir, "run_ocr.ps1")
        with open(ps_path, "w", encoding="utf-8") as f:
            f.write(_WINOCR_PS_SCRIPT)

        img_paths: list[str] = []
        path_to_idx: dict[str, int] = {}
        for i, crop in enumerate(crops_bgr):
            h, w = crop.shape[:2]
            scale = max(1.0, 1100.0 / max(1, w))
            up = (
                cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                if scale > 1.05
                else crop
            )
            g = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
            is_light = (
                is_light_flags[i]
                if is_light_flags is not None and i < len(is_light_flags)
                else float(np.median(g)) > 128.0
            )
            if is_light:
                # Light mode: black text on ~236 gray card -> stretch [85..230] -> [0..255]
                proc = np.clip((g.astype(np.float32) - 85.0) * (255.0 / 145.0), 0, 255).astype(
                    np.uint8
                )
            else:
                # Dark mode: light text on ~28 dark card -> stretch [34..149] & invert
                st = np.clip((g.astype(np.float32) - 34.0) * (255.0 / 115.0), 0, 255).astype(
                    np.uint8
                )
                proc = 255 - st
            proc = cv2.copyMakeBorder(proc, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255)
            p = os.path.join(tmpdir, f"card_{i:04d}.png")
            cv2.imwrite(p, proc)
            img_paths.append(p)
            path_to_idx[os.path.abspath(p)] = i

        # Invoke in chunks of 40 so Windows command-line length limit is never hit
        import json

        for start in range(0, len(img_paths), 40):
            chunk = img_paths[start : start + 40]
            try:
                proc = subprocess.run(
                    [
                        "powershell",
                        "-NoProfile",
                        "-ExecutionPolicy",
                        "Bypass",
                        "-File",
                        ps_path,
                    ]
                    + chunk,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=90,
                )
                for line in proc.stdout.splitlines():
                    line = line.strip()
                    if not line.startswith("{"):
                        continue
                    try:
                        obj = json.loads(line)
                        fpath = os.path.abspath(obj.get("file", ""))
                        if fpath in path_to_idx:
                            idx = path_to_idx[fpath]
                            raw_lines = obj.get("lines") or []
                            if isinstance(raw_lines, str):
                                raw_lines = [raw_lines]
                            results[idx] = [str(x).strip() for x in raw_lines if str(x).strip()]
                    except Exception:
                        continue
            except Exception:
                pass
    return results


# ---------------------------------------------------------------------------
# Text alignment, fusion & card field parsing
# ---------------------------------------------------------------------------


def _normalize_common_ocr_artifacts(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return s


def fuse_text_with_winocr(rapid_text: str, win_lines: list[str]) -> str:
    """
    Fuse RapidOCR output (accurate digits/km/decimals) with WinOCR output
    (accurate word spacing & commas) when both refer to the same route/name line.
    """
    if not rapid_text or not win_lines:
        return rapid_text

    def strip_alnum(x: str) -> str:
        return re.sub(r"[^A-Za-z0-9]", "", x).lower()

    r_clean = strip_alnum(rapid_text)
    if len(r_clean) < 4:
        return rapid_text

    # Find best matching WinOCR line (or concatenation of 2 adjacent lines)
    candidates = list(win_lines)
    for i in range(len(win_lines) - 1):
        candidates.append(f"{win_lines[i]} {win_lines[i+1]}")

    best_win = None
    best_ratio = 0.0
    for c in candidates:
        c_clean = strip_alnum(c)
        if not c_clean:
            continue
        ratio = difflib.SequenceMatcher(None, r_clean, c_clean).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_win = c

    if best_win is None or best_ratio < 0.78:
        # Still fix obvious concatenated words from RapidOCR if no WinOCR match
        return _heuristic_space_fix(rapid_text)

    # Align RapidOCR (digit-accurate) and WinOCR (space & comma accurate):
    # Strip spaces in both, align with SequenceMatcher, and rebuild using:
    # - WinOCR's spaces and commas
    # - RapidOCR's digits/letters when WinOCR misread a digit as I/S/O
    r_ns = rapid_text.replace(" ", "")
    w_ns = best_win.replace(" ", "")

    # Track space positions after each non-space character index in w_ns
    space_after: set[int] = set()
    non_space_idx = -1
    for ch in best_win:
        if ch == " ":
            if non_space_idx >= 0:
                space_after.add(non_space_idx)
        else:
            non_space_idx += 1

    sm = difflib.SequenceMatcher(None, r_ns, w_ns)
    out: list[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        r_seg = r_ns[i1:i2]
        w_seg = w_ns[j1:j2]
        if tag == "equal":
            for k, ch in enumerate(w_seg):
                out.append(ch)
                if (j1 + k) in space_after:
                    out.append(" ")
        elif tag == "replace":
            # Prefer comma over period when WinOCR sees ',' and RapidOCR saw '.'
            # Prefer RapidOCR digits over WinOCR letters like 'I','S','O'
            if len(r_seg) == len(w_seg):
                for k in range(len(r_seg)):
                    rc, wc = r_seg[k], w_seg[k]
                    if wc == "," and rc == ".":
                        chosen = ","
                    elif rc.isdigit():
                        chosen = rc
                    elif wc.isalpha() and rc.isalpha():
                        # Preserve case/correct spelling; prefer RapidOCR only if exact
                        chosen = wc if len(w_seg) > 1 else rc
                    else:
                        chosen = rc
                    out.append(chosen)
                    if (j1 + k) in space_after:
                        out.append(" ")
            else:
                # e.g. '1.5' vs '1S' -> keep RapidOCR segment, then apply space at end of w_seg
                out.append(r_seg)
                if j2 > j1 and (j2 - 1) in space_after:
                    out.append(" ")
        elif tag == "delete":
            out.append(r_seg)
        elif tag == "insert":
            # e.g. WinOCR has an extra comma or space
            for k, ch in enumerate(w_seg):
                if ch in (",", "-", "/"):
                    out.append(ch)
                if (j1 + k) in space_after:
                    out.append(" ")

    fused = re.sub(r"\s+", " ", "".join(out)).strip()
    fused = re.sub(r"\s+,", ",", fused)
    fused = re.sub(r",(?!\s)", ", ", fused)
    return _heuristic_space_fix(fused)


def _heuristic_space_fix(text: str) -> str:
    """Clean up missing spaces around common patterns like Ward5, Tole,1, Marg,19."""
    s = text
    s = re.sub(r",(?!\s)", ", ", s)
    s = re.sub(r"\b(Ward)(\d+)\b", r"\1 \2", s, flags=re.IGNORECASE)
    # CamelCase join like Hospitalentrance -> leave lowercase, split PascalCase like KrishnaDhara -> Krishna Dhara
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def parse_clock_text(text: str) -> Optional[str]:
    """Extract HH:MM phone clock from status bar OCR text."""
    # Fix common o/O -> 0 in clock
    clean = text.replace("O", "0").replace("o", "0")
    m = re.search(r"\b([0-2]?\d):([0-5]\d)\b", clean)
    if m:
        hh, mm = int(m.group(1)), int(m.group(2))
        if 0 <= hh <= 23:
            return f"{hh:02d}:{mm:02d}"
    # Sometimes location arrow '1' sticks on the right: '10:181' -> '10:18'
    m2 = re.search(r"\b([0-2]?\d):([0-5]\d)\d\b", clean)
    if m2:
        hh, mm = int(m2.group(1)), int(m2.group(2))
        if 0 <= hh <= 23:
            return f"{hh:02d}:{mm:02d}"
    return None


def parse_card_ocr(
    rapid_items: list[tuple],
    win_lines: list[str],
    crop_w: int,
    crop_h: int,
    is_new: bool,
    is_surge: bool,
) -> ParsedCard:
    """
    Parse structured ride fields from RapidOCR bounding-box items + optional WinOCR lines.
    rapid_items format: [(box, text, score), ...] where box = [[x1,y1],[x2,y1],[x2,y2],[x1,y2]].
    """
    parsed = ParsedCard(is_new=is_new, is_surge=is_surge)

    # Sort items top-to-bottom, left-to-right
    items = []
    for item in rapid_items or []:
        box, txt, conf = item[0], str(item[1]).strip(), float(item[2])
        if not txt:
            continue
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        cx = sum(xs) / 4.0
        cy = sum(ys) / 4.0
        minx, maxx = min(xs), max(xs)
        miny, maxy = min(ys), max(ys)
        items.append(
            {
                "text": txt,
                "conf": conf,
                "cx": cx,
                "cy": cy,
                "minx": minx,
                "maxx": maxx,
                "miny": miny,
                "maxy": maxy,
            }
        )

    items.sort(key=lambda d: (d["cy"], d["minx"]))
    parsed.raw_rapid = " | ".join(d["text"] for d in items)
    parsed.raw_winocr = " | ".join(win_lines or [])
    if items:
        parsed.confidence = round(sum(d["conf"] for d in items) / len(items), 3)

    # Separate into Header zone vs Route zone.
    # Crop includes top badge margin (~15% of crop_h), so route lines only start below ~36% crop_h.
    route_start_y = crop_h * 0.48
    for it in items:
        if it["cy"] >= crop_h * 0.36 and re.search(r"\d+(?:\.\d+)?\s*km", it["text"], re.IGNORECASE):
            route_start_y = min(route_start_y, it["miny"] - 4)
            break

    header_items = [it for it in items if crop_h * 0.12 <= it["cy"] < route_start_y]
    route_items = [it for it in items if it["cy"] >= route_start_y]

    # 1. Fare (Rs. XXX) in left half of header
    for it in header_items:
        t = it["text"]
        m = re.search(r"Rs\.?\s*(\d+)", t, re.IGNORECASE)
        if m:
            parsed.fare_rs = int(m.group(1))
            break
    if parsed.fare_rs is None and win_lines:
        for wl in win_lines:
            m = re.search(r"Rs\.?\s*(\d+)", wl, re.IGNORECASE)
            if m:
                parsed.fare_rs = int(m.group(1))
                break

    # 2. Rating & Passenger Trips in right half of header (excluding avatar at x >= 0.87*w)
    right_header = sorted(
        [it for it in header_items if crop_w * 0.38 < it["cx"] < crop_w * 0.87],
        key=lambda d: d["cy"],
    )
    for it in right_header:
        t = it["text"]
        # Ignore pure badge noise
        if re.fullmatch(r"new[!|1il]?", t.strip().lower()):
            continue
        # Rating line check: contains star or X.XX decimal or 'few trips'
        t_fix = re.sub(r"(?<=\d\.)[oO]{2}", "00", t)
        t_fix = re.sub(r"(?<=\d\.)([oO])(\d)", r"0\2", t_fix)
        t_fix = re.sub(r"(?<=\d\.)(\d)([oO])", r"\g<1>0", t_fix)
        m_rate = re.search(r"(\d\.[0-9]{2})\D*?(few\s*t[a-z]*|\d+)", t_fix, re.IGNORECASE)
        if not m_rate:
            m_rate = re.search(r"(\d\.[0-9]{2})()", t_fix, re.IGNORECASE)
        if m_rate:
            try:
                val = float(m_rate.group(1))
                if 1.0 <= val <= 5.0:
                    parsed.rating = val
            except ValueError:
                pass
            tail = (m_rate.group(2) or "").strip()
            if not tail:
                # Check if merged without non-digit separator like '5.0027'
                m_merged = re.search(r"(\d\.[0-9]{2})(\d+)", t_fix)
                if m_merged:
                    tail = m_merged.group(2)
            if tail:
                if "few" in tail.lower():
                    parsed.passenger_trips = "Few trips"
                else:
                    parsed.passenger_trips = tail
        elif not parsed.passenger_name and not re.search(r"Rs\.?\s*\d+", t, re.IGNORECASE):
            # Clean Passenger name (filter out stray top-badge noise at very top edge)
            if it["cy"] > crop_h * 0.14 and len(t) >= 2:
                # Check WinOCR for proper spacing on passenger name
                fused_name = fuse_text_with_winocr(t, win_lines)
                parsed.passenger_name = fused_name

    if not parsed.passenger_name:
        # Check WinOCR fallback
        for wl in win_lines or []:
            if wl.lower() == "passenger" or (
                not re.search(r"(Rs\.|km|min|\d\.\d{2}|new)", wl, re.I) and len(wl) > 2
            ):
                parsed.passenger_name = wl
                break
        if not parsed.passenger_name:
            parsed.passenger_name = "Passenger"

    # Fallback rating/trips from WinOCR if RapidOCR missed
    if parsed.rating is None and win_lines:
        for wl in win_lines:
            wl_fix = re.sub(r"(?<=\d\.)[oO]{2}", "00", wl)
            m_rate = re.search(r"(\d\.[0-9]{2})\D*?(few\s*t[a-z]*|\d+)", wl_fix, re.I)
            if not m_rate:
                m_rate = re.search(r"(\d\.[0-9]{2})()", wl_fix, re.I)
            if m_rate:
                val = float(m_rate.group(1))
                if 1.0 <= val <= 5.0:
                    parsed.rating = val
                if m_rate.group(2) and not parsed.passenger_trips:
                    parsed.passenger_trips = (
                        "Few trips" if "few" in m_rate.group(2).lower() else m_rate.group(2)
                    )
                break

    # 3. Route lines: group route_items by line (y proximity)
    grouped_lines: list[tuple[float, float, str]] = []  # (cy, avg_box_h, text)
    current_group: list[dict] = []
    line_tol = max(8.0, crop_w * 0.022)
    for it in sorted(route_items, key=lambda d: (d["cy"], d["minx"])):
        if not current_group or abs(it["cy"] - current_group[-1]["cy"]) <= line_tol:
            current_group.append(it)
        else:
            current_group.sort(key=lambda d: d["minx"])
            avg_cy = sum(x["cy"] for x in current_group) / len(current_group)
            avg_h = sum(max(1.0, x["maxy"] - x["miny"]) for x in current_group) / len(current_group)
            grouped_lines.append((avg_cy, avg_h, " ".join(x["text"] for x in current_group)))
            current_group = [it]
    if current_group:
        current_group.sort(key=lambda d: d["minx"])
        avg_cy = sum(x["cy"] for x in current_group) / len(current_group)
        avg_h = sum(max(1.0, x["maxy"] - x["miny"]) for x in current_group) / len(current_group)
        grouped_lines.append((avg_cy, avg_h, " ".join(x["text"] for x in current_group)))

    # Identify segments starting with "<dist>km · <dur> min ..."
    route_entries: list[tuple[Optional[float], Optional[int], str]] = []
    km_re = re.compile(
        r"^\s*(\d+(?:\.\d+)?)\s*km\s*[·•.\-]*\s*(\d+)\s*min\s*(.*)$",
        re.IGNORECASE,
    )
    km_re_loose = re.compile(
        r"(\d+(?:\.\d+)?)\s*km\D*(\d+)\s*min\s*(.*)$",
        re.IGNORECASE,
    )

    def _winocr_addr_empty_for_prefix(dist_km: float, dur_min: int) -> bool:
        if not win_lines:
            return False
        for wl in win_lines:
            mw = km_re.match(wl) or km_re_loose.search(wl)
            if mw:
                try:
                    if abs(float(mw.group(1)) - dist_km) < 0.15 and int(mw.group(2)) == dur_min:
                        return len(re.sub(r"[^A-Za-z]", "", mw.group(3))) == 0
                except ValueError:
                    pass
        return False

    prev_line_cy: Optional[float] = None
    prev_line_h: float = max(10.0, crop_w * 0.032)

    for line_cy, line_h, raw_line in grouped_lines:
        fused = fuse_text_with_winocr(raw_line, win_lines)
        m = km_re.match(fused) or km_re_loose.search(fused)
        if m:
            dist_km = float(m.group(1))
            dur_min = int(m.group(2))
            addr = m.group(3).strip()
            # Guard against non-Latin/Devanagari addresses misread as digits by RapidOCR
            if addr and re.fullmatch(r"[\d\s.,/-]+", addr) and _winocr_addr_empty_for_prefix(dist_km, dur_min):
                addr = "[Nepali / Non-English Script]"
            elif not addr and _winocr_addr_empty_for_prefix(dist_km, dur_min):
                addr = "[Nepali / Non-English Script]"
            route_entries.append((dist_km, dur_min, addr))
        else:
            # Check for paragraph gap (dropoff without km/min prefix, e.g. same-location trip)
            # Wrapped lines sit ~0.045*crop_w apart; Pickup->Dropoff gap is ~0.063*crop_w.
            is_new_paragraph = (
                prev_line_cy is not None
                and len(route_entries) == 1
                and (line_cy - prev_line_cy) > crop_w * 0.055
            )
            if is_new_paragraph:
                route_entries.append((None, None, fused))
            elif route_entries:
                prev_d, prev_m, prev_addr = route_entries[-1]
                if prev_addr == "[Nepali / Non-English Script]":
                    joined = prev_addr
                else:
                    joined = f"{prev_addr} {fused}".strip()
                    joined = re.sub(r"\s+", " ", joined)
                route_entries[-1] = (prev_d, prev_m, joined)

        prev_line_cy = line_cy
        prev_line_h = line_h

    if len(route_entries) >= 1:
        parsed.pickup_km, parsed.pickup_min, parsed.pickup_location = route_entries[0]
    if len(route_entries) >= 2:
        parsed.dropoff_km, parsed.dropoff_min, parsed.dropoff_location = route_entries[1]

    return parsed


# ---------------------------------------------------------------------------
# Trip matching / deduplication
# ---------------------------------------------------------------------------


def _loc_similarity(a: str, b: str) -> float:
    na = re.sub(r"[^a-z0-9]", "", a.lower())
    nb = re.sub(r"[^a-z0-9]", "", b.lower())
    if not na or not nb:
        return 0.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def is_same_parsed_trip(a: ParsedCard, b: ParsedCard) -> bool:
    """
    Determine whether two parsed cards represent the SAME ride request.
    Handles GPS updates (e.g., pickup 2.4km -> 2.3km while dropoff, fare,
    passenger rating/trips, and addresses stay identical).
    """
    if a.fare_rs is not None and b.fare_rs is not None and a.fare_rs != b.fare_rs:
        return False

    drop_sim = _loc_similarity(a.dropoff_location, b.dropoff_location)
    pick_sim = _loc_similarity(a.pickup_location, b.pickup_location)

    if (a.pickup_location or b.pickup_location) and pick_sim < 0.75:
        return False
    if a.dropoff_location or b.dropoff_location:
        if drop_sim < 0.78:
            return False
    elif pick_sim < 0.85:
        return False

    # Check passenger trip count if both numeric
    if a.passenger_trips and b.passenger_trips:
        if a.passenger_trips.isdigit() and b.passenger_trips.isdigit():
            if a.passenger_trips != b.passenger_trips:
                return False

    # Dropoff distance should match closely (pickup distance may shift +/- 0.4 km if driver moves)
    if a.dropoff_km is not None and b.dropoff_km is not None:
        if abs(a.dropoff_km - b.dropoff_km) > 0.35:
            return False

    return True


# ---------------------------------------------------------------------------
# Clock calibration
# ---------------------------------------------------------------------------


def calibrate_clock_start(
    clock_events: list[tuple[float, str]]
) -> Optional[datetime]:
    """
    Given raw (video_sec, 'HH:MM') readings, find the exact second-level video
    start time whenever at least one minute rollover (e.g. 10:18 -> 10:19) occurs.
    """
    if not clock_events:
        return None
    clean: list[tuple[float, int]] = []
    for t_sec, hhmm in clock_events:
        m = re.match(r"^(\d{2}):(\d{2})$", hhmm or "")
        if not m:
            continue
        total_min = int(m.group(1)) * 60 + int(m.group(2))
        clean.append((t_sec, total_min))
    if not clean:
        return None

    estimates: list[float] = []
    for i in range(1, len(clean)):
        t_prev, m_prev = clean[i - 1]
        t_curr, m_curr = clean[i]
        diff_m = (m_curr - m_prev) % (24 * 60)
        if diff_m == 1:
            # First moment m_curr appeared; if consecutive samples were close, use midpoint
            tick_sec = (t_prev + t_curr) / 2.0 if (t_curr - t_prev) <= 2.0 else t_curr
            start_wall_sec = m_curr * 60.0 - tick_sec
            estimates.append(start_wall_sec)

    if not estimates:
        return None

    median_start = float(np.median(estimates))
    base = datetime(2000, 1, 1, 0, 0, 0)
    return base + timedelta(seconds=median_start)


def format_mm_ss(sec: float) -> str:
    sec = max(0.0, sec)
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


# ---------------------------------------------------------------------------
# Main extraction pipeline
# ---------------------------------------------------------------------------


@dataclass
class ExtractionResult:
    video_name: str
    video_path: str
    duration_sec: float
    fps: float
    resolution: str
    clock_start_calibrated: Optional[str]
    trips: list[TrackedTrip]
    clock_timeline: list[tuple[float, str]]
    processing_sec: float
    stats: dict


def extract_trips_from_video(
    video_path: str,
    video_name: Optional[str] = None,
    sample_fps: float = 5.0,
    ocr_mode: str = "hybrid",  # "hybrid" (RapidOCR + WinOCR), "rapid_only", "winocr_fast"
    manual_start_hhmmss: Optional[str] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    ocr_engine: Optional[RapidOCR] = None,
) -> ExtractionResult:
    """
    Scan a Trip Pool recording video and return all unique trips with timestamps.

    Two-pass design for maximum speed and accuracy:
      Pass 1 (fast OpenCV pass at `sample_fps`):
        - Reads status-bar clock crops at minute/pixel changes.
        - Segments every visible card, detects orange "New" and purple "Surge" badges.
        - Tracks visual card instances across frames (even as they slide slots or
          lose the "New" badge), keeping the sharpest/settled frame crop per instance.
      Pass 2 (OCR + smart trip deduplication):
        - OCRs unique visual card snapshots (in batch for WinOCR + RapidOCR).
        - Merges any visual snapshots belonging to the same ride (e.g. pickup km
          updated 2.4km -> 2.3km, or "New" badge expired) into one continuous Trip record.
    """
    t_start = time.time()
    vname = video_name or os.path.basename(video_path)

    if ocr_engine is None:
        cores = os.cpu_count() or 4
        ocr_engine = RapidOCR(
            use_cls=False,
            intra_op_num_threads=min(6, cores),
            inter_op_num_threads=1,
        )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration_sec = total_frames / fps if fps > 0 and total_frames > 0 else 0.0
    step = max(1, int(round(fps / max(1.0, sample_fps))))

    if progress_cb:
        progress_cb(0.02, f"Scanning video frames ({width}x{height}, {duration_sec:.1f}s)...")

    # Visual clusters tracked during Pass 1
    # Each visual cluster represents one stable card appearance
    clusters: list[dict] = []
    clock_crops_to_ocr: list[tuple[float, np.ndarray]] = []
    prev_clock_sig: Optional[np.ndarray] = None

    idx = 0
    sample_idx = 0
    last_sample_t = 0.0
    prev_frame_cards: list[CardDetection] = []

    while True:
        if total_frames > 0 and idx >= total_frames:
            break
        ok = cap.grab()
        if not ok:
            break

        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                break
            t_sec = idx / fps if fps > 0 else float(sample_idx)
            last_sample_t = t_sec

            if progress_cb and total_frames > 0 and sample_idx % 20 == 0:
                frac = 0.02 + 0.43 * min(1.0, idx / total_frames)
                progress_cb(frac, f"Scanning frames: {t_sec:.1f}s / {duration_sec:.1f}s")

            # Clock crop check
            ch1, ch2 = int(height * 0.008), int(height * 0.048)
            cw1, cw2 = int(width * 0.03), int(width * 0.22)
            clk_crop = frame[ch1:ch2, cw1:cw2]
            if clk_crop.size > 0:
                clk_g = cv2.cvtColor(clk_crop, cv2.COLOR_BGR2GRAY)
                clk_sig = cv2.resize(clk_g, (48, 20), interpolation=cv2.INTER_AREA)
                if prev_clock_sig is None or visual_diff_pct(clk_sig, prev_clock_sig, 22) > 2.5:
                    clock_crops_to_ocr.append((t_sec, clk_crop.copy()))
                    prev_clock_sig = clk_sig

            if is_trip_pool_screen(frame):
                cards = detect_cards_in_frame(frame)
                for c in cards:
                    # Determine whether this card is settled (position & height stable vs prev sample)
                    is_settled = False
                    for pc in prev_frame_cards:
                        if (
                            abs(c.y1 - pc.y1) <= max(3, int(height * 0.004))
                            and abs(c.height - pc.height) <= max(3, int(height * 0.004))
                            and visual_diff_pct(c.body_sig, pc.body_sig) < 1.5
                        ):
                            is_settled = True
                            break

                    # Match against existing visual clusters using body_sig (ignores top badge changes)
                    best_cl = None
                    best_diff = 999.0
                    # Check all clusters (preferring recently seen ones)
                    for cl in reversed(clusters):
                        diff = visual_diff_pct(c.body_sig, cl["body_sig"])
                        if diff < 1.8 and diff < best_diff:
                            best_diff = diff
                            best_cl = cl
                            if diff < 0.4:
                                break

                    if best_cl is not None:
                        best_cl["last_t"] = t_sec
                        best_cl["last_sample_idx"] = sample_idx
                        best_cl["count"] += 1
                        if is_settled:
                            # Badge reading is reliable only on settled frames
                            if c.is_new:
                                best_cl["is_new"] = True
                            if c.is_surge:
                                best_cl["is_surge"] = True
                            # Upgrade snapshot if previous snapshot was mid-animation
                            if not best_cl["settled"]:
                                best_cl["settled"] = True
                                best_cl["crop_bgr"] = c.crop_bgr
                                best_cl["body_sig"] = c.body_sig
                                best_cl["height"] = c.height
                    else:
                        clusters.append(
                            {
                                "first_t": t_sec,
                                "last_t": t_sec,
                                "first_sample_idx": sample_idx,
                                "last_sample_idx": sample_idx,
                                "count": 1,
                                "settled": is_settled,
                                "is_new": c.is_new if is_settled else False,
                                "is_surge": c.is_surge if is_settled else False,
                                "raw_is_new": c.is_new,
                                "raw_is_surge": c.is_surge,
                                "body_sig": c.body_sig,
                                "crop_bgr": c.crop_bgr,
                                "height": c.height,
                                "is_light": c.is_light,
                            }
                        )
                prev_frame_cards = cards
            else:
                prev_frame_cards = []
            sample_idx += 1
        idx += 1

    cap.release()
    if duration_sec <= 0:
        duration_sec = last_sample_t

    # Filter transient mid-slide animation artifacts (unsettled and <= 2 samples)
    # when settled cards exist in the same +/- 0.8s window
    filtered_clusters = []
    for cl in clusters:
        if cl["settled"] or cl["count"] >= 3:
            if not cl["settled"]:
                cl["is_new"] = cl["raw_is_new"]
                cl["is_surge"] = cl["raw_is_surge"]
            filtered_clusters.append(cl)
        else:
            t0_c = cl["first_t"]
            has_nearby_settled = any(
                other is not cl
                and other["settled"]
                and (other["first_t"] - 0.8 <= t0_c <= other["last_t"] + 0.8)
                for other in clusters
            )
            if not has_nearby_settled:
                cl["is_new"] = cl["raw_is_new"]
                cl["is_surge"] = cl["raw_is_surge"]
                filtered_clusters.append(cl)

    # Pass 2A: OCR clock timeline
    if progress_cb:
        progress_cb(0.47, f"Reading phone clock ({len(clock_crops_to_ocr)} transitions)...")

    clock_timeline: list[tuple[float, str]] = []
    for t_c, clk_img in clock_crops_to_ocr:
        ch, cw = clk_img.shape[:2]
        scale = max(2.0, 240.0 / max(1, cw))
        clk_up = cv2.resize(clk_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        res_c, _ = ocr_engine(clk_up)
        raw_c = " ".join(r[1] for r in (res_c or []))
        parsed_c = parse_clock_text(raw_c)
        if parsed_c:
            if not clock_timeline or clock_timeline[-1][1] != parsed_c:
                clock_timeline.append((t_c, parsed_c))

    def clock_at(t_sec: float) -> str:
        cur = clock_timeline[0][1] if clock_timeline else ""
        for tc, val in clock_timeline:
            if tc <= t_sec + 0.05:
                cur = val
            else:
                break
        return cur

    # Pass 2B: OCR unique card snapshots
    winocr_ok = is_winocr_available() if ocr_mode in ("hybrid", "winocr_fast") else False
    win_results: list[list[str]] = [[] for _ in filtered_clusters]
    if winocr_ok and filtered_clusters:
        if progress_cb:
            progress_cb(0.52, f"Running Windows OCR on {len(filtered_clusters)} unique card views...")
        win_results = run_winocr_batch(
            [cl["crop_bgr"] for cl in filtered_clusters],
            is_light_flags=[cl.get("is_light", False) for cl in filtered_clusters],
        )

    parsed_clusters: list[tuple[dict, ParsedCard]] = []
    total_cl = max(1, len(filtered_clusters))

    for ci, cl in enumerate(filtered_clusters):
        if progress_cb:
            frac = 0.58 + 0.37 * ((ci + 1) / total_cl)
            progress_cb(frac, f"Extracting card {ci + 1} / {len(filtered_clusters)}...")

        crop = cl["crop_bgr"]
        ch, cw = crop.shape[:2]
        rapid_items = []

        if ocr_mode != "winocr_fast" or not winocr_ok:
            scale = max(1.0, min(2.2, 768.0 / max(1, cw)))
            inp = (
                cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                if scale > 1.05
                else crop
            )
            res_r, _ = ocr_engine(inp)
            # Normalize box coordinates back to original crop dimensions
            for item in res_r or []:
                box = [[p[0] / scale, p[1] / scale] for p in item[0]]
                rapid_items.append((box, item[1], item[2]))

        w_lines = win_results[ci] if ci < len(win_results) else []
        parsed = parse_card_ocr(
            rapid_items=rapid_items,
            win_lines=w_lines,
            crop_w=cw,
            crop_h=ch,
            is_new=cl["is_new"],
            is_surge=cl["is_surge"],
        )
        # In winocr_fast mode, if fare/rating/route missing, fallback to RapidOCR automatically
        if ocr_mode == "winocr_fast" and (
            parsed.fare_rs is None or parsed.rating is None or not parsed.pickup_location
        ):
            scale = max(1.0, min(2.2, 768.0 / max(1, cw)))
            inp = (
                cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                if scale > 1.05
                else crop
            )
            res_r, _ = ocr_engine(inp)
            for item in res_r or []:
                box = [[p[0] / scale, p[1] / scale] for p in item[0]]
                rapid_items.append((box, item[1], item[2]))
            parsed = parse_card_ocr(
                rapid_items=rapid_items,
                win_lines=w_lines,
                crop_w=cw,
                crop_h=ch,
                is_new=cl["is_new"],
                is_surge=cl["is_surge"],
            )

        # Skip non-card OCR garbage if fare AND route both failed completely
        if parsed.fare_rs is None and not parsed.pickup_location and not parsed.dropoff_location:
            continue
        parsed_clusters.append((cl, parsed))

    # Pass 2C: Merge visual clusters that belong to the same logical trip
    # (e.g., pickup distance changed 2.4km -> 2.3km, or transient crop merged with settled crop)
    trips: list[TrackedTrip] = []
    max_sample_idx = max(0, sample_idx - 1)

    for cl, parsed in parsed_clusters:
        matched_trip: Optional[TrackedTrip] = None
        for tr in reversed(trips):
            # Merge if same trip and overlapping or immediate GPS update (gap <= 3.5s)
            if is_same_parsed_trip(tr.parsed, parsed) and (
                cl["first_t"] - tr.last_seen_sec <= 3.5
            ):
                matched_trip = tr
                break

        if matched_trip is not None:
            matched_trip.first_seen_sec = min(matched_trip.first_seen_sec, cl["first_t"])
            matched_trip.last_seen_sec = max(matched_trip.last_seen_sec, cl["last_t"])
            matched_trip.clock_first = clock_at(matched_trip.first_seen_sec)
            matched_trip.clock_last = clock_at(matched_trip.last_seen_sec)
            matched_trip.sample_count += cl["count"]
            matched_trip.had_new_badge = matched_trip.had_new_badge or parsed.is_new
            matched_trip.had_surge_badge = matched_trip.had_surge_badge or parsed.is_surge
            if cl["first_sample_idx"] == 0:
                matched_trip.seen_at_video_start = True
            if cl["last_sample_idx"] >= max_sample_idx - 1:
                matched_trip.seen_at_video_end = True
            if parsed.pickup_km is not None and (
                not matched_trip.pickup_km_history
                or matched_trip.pickup_km_history[-1] != parsed.pickup_km
            ):
                matched_trip.pickup_km_history.append(parsed.pickup_km)
            if parsed.pickup_min is not None and (
                not matched_trip.pickup_min_history
                or matched_trip.pickup_min_history[-1] != parsed.pickup_min
            ):
                matched_trip.pickup_min_history.append(parsed.pickup_min)
            # Keep higher-confidence/settled parsed snapshot as primary
            score_new = (1.0 if cl["settled"] else 0.0) + parsed.confidence
            if score_new > matched_trip.settled_score:
                matched_trip.settled_score = score_new
                # Preserve initial pickup_km if we want, or latest; keep clean fields
                matched_trip.parsed = parsed
                matched_trip.crop_bgr = cl["crop_bgr"]
        else:
            tid = len(trips) + 1
            t_first = cl["first_t"]
            t_last = cl["last_t"]
            tr = TrackedTrip(
                trip_id=tid,
                video_name=vname,
                first_seen_sec=t_first,
                last_seen_sec=t_last,
                clock_first=clock_at(t_first),
                clock_last=clock_at(t_last),
                settled_score=(1.0 if cl["settled"] else 0.0) + parsed.confidence,
                parsed=parsed,
                crop_bgr=cl["crop_bgr"],
                seen_at_video_start=(cl["first_sample_idx"] == 0),
                seen_at_video_end=(cl["last_sample_idx"] >= max_sample_idx - 1),
                had_new_badge=parsed.is_new,
                had_surge_badge=parsed.is_surge,
                pickup_km_history=[parsed.pickup_km] if parsed.pickup_km is not None else [],
                pickup_min_history=[parsed.pickup_min] if parsed.pickup_min is not None else [],
                sample_count=cl["count"],
                last_seen_idx=cl["last_sample_idx"],
            )
            trips.append(tr)

    # Sort trips chronologically by first_seen_sec and re-number
    trips.sort(key=lambda t: (t.first_seen_sec, t.trip_id))
    for i, tr in enumerate(trips, start=1):
        tr.trip_id = i

    # Calibrate wall-clock times per continuous monotonic clock segment
    # (handles stitched/edited videos where clock jumps backwards or skips minutes)
    def _to_min(hhmm: str) -> Optional[int]:
        m = re.match(r"^(\d{2}):(\d{2})$", hhmm or "")
        return int(m.group(1)) * 60 + int(m.group(2)) if m else None

    clock_segments: list[tuple[float, float, Optional[datetime]]] = []
    if clock_timeline:
        seg_events: list[list[tuple[float, str]]] = [[clock_timeline[0]]]
        for tc, hc in clock_timeline[1:]:
            tp, hp = seg_events[-1][-1]
            mp, mc = _to_min(hp), _to_min(hc)
            # Continuous if minute stepped +1 (or +0) cleanly
            if mp is not None and mc is not None and 0 <= (mc - mp) <= 2 and (tc - tp) <= 180.0:
                seg_events[-1].append((tc, hc))
            else:
                seg_events.append([(tc, hc)])

        for s_idx, evs in enumerate(seg_events):
            t_start_seg = evs[0][0]
            t_end_seg = seg_events[s_idx + 1][0][0] if s_idx + 1 < len(seg_events) else duration_sec + 1.0
            cal_seg = calibrate_clock_start(evs)
            clock_segments.append((t_start_seg, t_end_seg, cal_seg))

    cal_dt: Optional[datetime] = None
    if manual_start_hhmmss:
        try:
            parts = [int(x) for x in manual_start_hhmmss.strip().split(":")]
            if len(parts) == 2:
                cal_dt = datetime(2000, 1, 1, parts[0], parts[1], 0)
            elif len(parts) == 3:
                cal_dt = datetime(2000, 1, 1, parts[0], parts[1], parts[2])
        except Exception:
            cal_dt = None
    if cal_dt is None:
        # Primary calibrated start (from longest/main segment)
        cal_dt = next((seg[2] for seg in clock_segments if seg[2] is not None), None)
        if cal_dt is None:
            cal_dt = calibrate_clock_start(clock_timeline)

    def _est_wall(t_sec: float, fallback_hhmm: str) -> str:
        if manual_start_hhmmss and cal_dt is not None:
            return (cal_dt + timedelta(seconds=t_sec)).strftime("%H:%M:%S")
        for t0_s, t1_s, seg_cal in clock_segments:
            if t0_s - 0.5 <= t_sec < t1_s and seg_cal is not None:
                cand = seg_cal + timedelta(seconds=t_sec)
                # Sanity check against observed HH:MM (within 1 min)
                m_cand = cand.hour * 60 + cand.minute
                m_obs = _to_min(fallback_hhmm)
                if m_obs is None or abs(m_cand - m_obs) <= 1:
                    return cand.strftime("%H:%M:%S")
        return fallback_hhmm or ""

    for tr in trips:
        tr.est_wall_first = _est_wall(tr.first_seen_sec, tr.clock_first)
        tr.est_wall_last = _est_wall(tr.last_seen_sec, tr.clock_last)

    cal_str = cal_dt.strftime("%H:%M:%S") if cal_dt else None

    if progress_cb:
        progress_cb(1.0, f"Done! Extracted {len(trips)} unique trips.")

    elapsed = time.time() - t_start
    stats = {
        "total_trips": len(trips),
        "surge_trips": sum(1 for t in trips if t.had_surge_badge),
        "new_badge_trips": sum(1 for t in trips if t.had_new_badge),
        "avg_fare_rs": round(
            float(np.mean([t.parsed.fare_rs for t in trips if t.parsed.fare_rs is not None]))
            if any(t.parsed.fare_rs is not None for t in trips)
            else 0.0,
            1,
        ),
        "visual_snapshots_ocrd": len(filtered_clusters),
        "winocr_used": winocr_ok,
    }

    return ExtractionResult(
        video_name=vname,
        video_path=video_path,
        duration_sec=duration_sec,
        fps=fps,
        resolution=f"{width}x{height}",
        clock_start_calibrated=cal_str,
        trips=trips,
        clock_timeline=clock_timeline,
        processing_sec=elapsed,
        stats=stats,
    )
