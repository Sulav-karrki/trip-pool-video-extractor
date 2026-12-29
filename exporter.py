"""
Spreadsheet exporter (Excel .xlsx and .csv) for extracted Trip Pool data.
"""

from __future__ import annotations

import io
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from extractor import ExtractionResult, TrackedTrip, format_mm_ss


def _wall_clock_str(cal_start_hhmmss: Optional[str], offset_sec: float, fallback_hhmm: str) -> str:
    if not cal_start_hhmmss:
        return fallback_hhmm or ""
    try:
        dt = datetime.strptime(cal_start_hhmmss, "%H:%M:%S") + timedelta(seconds=offset_sec)
        return dt.strftime("%H:%M:%S")
    except Exception:
        return fallback_hhmm or ""


def _visibility_flag(tr: TrackedTrip) -> str:
    if tr.seen_at_video_start and tr.seen_at_video_end:
        return "Spanned Entire Video"
    if tr.seen_at_video_start:
        return "Already at Start"
    if tr.seen_at_video_end:
        return "Still at End"
    return "Complete Window"


def results_to_dataframe(
    results: list[ExtractionResult],
    recording_date: Optional[str] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convert ExtractionResult list into:
      - main_df: structured trips table ready for spreadsheet & UI
      - audit_df: raw OCR audit metadata table
    """
    rows = []
    audit_rows = []
    global_idx = 1

    for res in results:
        for tr in res.trips:
            p = tr.parsed
            dur_s = round(max(0.0, tr.last_seen_sec - tr.first_seen_sec), 2)
            # If a single-sample trip lasted 1 step (0.0s difference), mark min step or 0.2s? Keep exact diff, plus note 0.0 -> <0.2s
            wall_first = tr.est_wall_first or _wall_clock_str(
                res.clock_start_calibrated, tr.first_seen_sec, tr.clock_first
            )
            wall_last = tr.est_wall_last or _wall_clock_str(
                res.clock_start_calibrated, tr.last_seen_sec, tr.clock_last
            )

            fare_per_km = (
                round(p.fare_rs / p.dropoff_km, 2)
                if (p.fare_rs is not None and p.dropoff_km and p.dropoff_km > 0)
                else None
            )
            fare_per_min = (
                round(p.fare_rs / p.dropoff_min, 2)
                if (p.fare_rs is not None and p.dropoff_min and p.dropoff_min > 0)
                else None
            )

            dist_hist = ""
            if len(tr.pickup_km_history) > 1:
                dist_hist = " -> ".join(f"{d:.1f}" for d in tr.pickup_km_history)

            # Parse numeric passenger trips when possible
            trips_val: object = p.passenger_trips
            if isinstance(p.passenger_trips, str) and p.passenger_trips.isdigit():
                trips_val = int(p.passenger_trips)

            rows.append(
                {
                    "Trip #": global_idx,
                    "Video File": res.video_name,
                    "Recording Date": recording_date or "",
                    "Clock First Seen": tr.clock_first,
                    "Clock Last Seen": tr.clock_last,
                    "Est. Time Appeared": wall_first,
                    "Est. Time Disappeared": wall_last,
                    "Video Appeared": format_mm_ss(tr.first_seen_sec),
                    "Video Disappeared": format_mm_ss(tr.last_seen_sec),
                    "First Seen (s)": round(tr.first_seen_sec, 2),
                    "Last Seen (s)": round(tr.last_seen_sec, 2),
                    "Visible Duration (s)": dur_s,
                    "Visibility Window": _visibility_flag(tr),
                    "Fare (Rs.)": p.fare_rs,
                    "Surge (3 Bolts)": "Yes" if tr.had_surge_badge else "No",
                    "New Badge Seen": "Yes" if tr.had_new_badge else "No",
                    "Passenger Name": p.passenger_name or "Passenger",
                    "Passenger Rating": p.rating,
                    "Passenger Trips": trips_val,
                    "Pickup Distance (km)": p.pickup_km,
                    "Pickup ETA (min)": p.pickup_min,
                    "Pickup Distance History": dist_hist,
                    "Pickup Location": p.pickup_location,
                    "Dropoff Distance (km)": p.dropoff_km,
                    "Dropoff ETA (min)": p.dropoff_min,
                    "Dropoff Location": p.dropoff_location,
                    "Fare / Trip km (Rs.)": fare_per_km,
                    "Fare / Trip min (Rs.)": fare_per_min,
                }
            )
            audit_rows.append(
                {
                    "Trip #": global_idx,
                    "Video File": res.video_name,
                    "Samples Observed": tr.sample_count,
                    "OCR Confidence": p.confidence,
                    "Raw RapidOCR": p.raw_rapid,
                    "Raw WinOCR": p.raw_winocr,
                }
            )
            global_idx += 1

    main_df = pd.DataFrame(rows)
    audit_df = pd.DataFrame(audit_rows)
    return main_df, audit_df


def _style_header_row(ws, row_idx: int, num_cols: int, fill_hex: str = "1E293B") -> None:
    fill = PatternFill(start_color=fill_hex, end_color=fill_hex, fill_type="solid")
    font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    align = Alignment(horizontal="center", vertical="center", wrap_text=True)
    thin = Side(border_style="thin", color="CBD5E1")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    ws.row_dimensions[row_idx].height = 28
    for c in range(1, num_cols + 1):
        cell = ws.cell(row=row_idx, column=c)
        cell.fill = fill
        cell.font = font
        cell.alignment = align
        cell.border = border


def _autofit_columns(ws, min_w: int = 10, max_w: int = 46) -> None:
    for col in ws.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = 0
        for cell in col:
            val = "" if cell.value is None else str(cell.value)
            # Take longest line if multi-line
            longest = max((len(line) for line in val.splitlines()), default=0)
            if longest > max_len:
                max_len = longest
        ws.column_dimensions[col_letter].width = max(min_w, min(max_w, max_len + 4))


def build_excel_bytes(
    main_df: pd.DataFrame,
    audit_df: pd.DataFrame,
    results: Optional[list[ExtractionResult]] = None,
) -> bytes:
    """Create a styled multi-sheet Excel (.xlsx) workbook and return as bytes."""
    wb = Workbook()

    # ------------------------------------------------------------------
    # Sheet 1: Trips (main ride table)
    # ------------------------------------------------------------------
    ws_trips = wb.active
    ws_trips.title = "Trips"
    ws_trips.views.sheetView[0].showGridLines = True

    if main_df.empty:
        ws_trips.append(["No trips extracted"])
    else:
        headers = list(main_df.columns)
        ws_trips.append(headers)
        _style_header_row(ws_trips, 1, len(headers), "0F172A")

        zebra_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
        surge_fill = PatternFill(start_color="F3E8FF", end_color="F3E8FF", fill_type="solid")
        surge_font = Font(name="Calibri", size=10, bold=True, color="6B21A8")
        normal_font = Font(name="Calibri", size=10, color="0F172A")
        thin = Side(border_style="thin", color="E2E8F0")
        cell_border = Border(left=thin, right=thin, top=thin, bottom=thin)

        col_idx_map = {name: i + 1 for i, name in enumerate(headers)}

        for r_idx, row in enumerate(main_df.itertuples(index=False), start=2):
            row_vals = [None if pd.isna(v) else v for v in row]
            ws_trips.append(row_vals)
            ws_trips.row_dimensions[r_idx].height = 22
            is_even = r_idx % 2 == 0
            for c_idx in range(1, len(headers) + 1):
                cell = ws_trips.cell(row=r_idx, column=c_idx)
                cell.font = normal_font
                cell.border = cell_border
                cell.alignment = Alignment(vertical="center")
                if is_even:
                    cell.fill = zebra_fill

            # Highlight Surge = Yes
            if "Surge (3 Bolts)" in col_idx_map:
                sc = ws_trips.cell(row=r_idx, column=col_idx_map["Surge (3 Bolts)"])
                if str(sc.value) == "Yes":
                    sc.fill = surge_fill
                    sc.font = surge_font
                    sc.alignment = Alignment(horizontal="center", vertical="center")

            # Format numeric columns
            for cname, fmt in [
                ("Fare (Rs.)", "#,##0"),
                ("Passenger Rating", "0.00"),
                ("Pickup Distance (km)", "0.0"),
                ("Dropoff Distance (km)", "0.0"),
                ("First Seen (s)", "0.00"),
                ("Last Seen (s)", "0.00"),
                ("Visible Duration (s)", "0.00"),
                ("Fare / Trip km (Rs.)", "0.00"),
                ("Fare / Trip min (Rs.)", "0.00"),
            ]:
                if cname in col_idx_map:
                    c = ws_trips.cell(row=r_idx, column=col_idx_map[cname])
                    if isinstance(c.value, (int, float)):
                        c.number_format = fmt

        ws_trips.freeze_panes = "A2"
        ws_trips.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{len(main_df) + 1}"
        _autofit_columns(ws_trips)

    # ------------------------------------------------------------------
    # Sheet 2: Summary & Demand Analytics
    # ------------------------------------------------------------------
    ws_sum = wb.create_sheet("Summary & Analytics")
    ws_sum.append(["Metric", "Value"])
    _style_header_row(ws_sum, 1, 2, "1E3A8A")

    if not main_df.empty:
        fares = pd.to_numeric(main_df["Fare (Rs.)"], errors="coerce").dropna()
        durs = pd.to_numeric(main_df["Visible Duration (s)"], errors="coerce").dropna()
        pk_km = pd.to_numeric(main_df["Pickup Distance (km)"], errors="coerce").dropna()
        dr_km = pd.to_numeric(main_df["Dropoff Distance (km)"], errors="coerce").dropna()
        surge_cnt = int((main_df["Surge (3 Bolts)"] == "Yes").sum())
        new_cnt = int((main_df["New Badge Seen"] == "Yes").sum())

        kpis = [
            ("Total Unique Trips Extracted", int(len(main_df))),
            ("Surge Trips (3 Lightning Bolts)", surge_cnt),
            ("Surge Share (%)", round(100.0 * surge_cnt / len(main_df), 1)),
            ("Trips Seen with 'New' Badge", new_cnt),
            ("Average Fare (Rs.)", round(float(fares.mean()), 2) if len(fares) else 0),
            ("Median Fare (Rs.)", round(float(fares.median()), 2) if len(fares) else 0),
            ("Min / Max Fare (Rs.)", f"{int(fares.min())} / {int(fares.max())}" if len(fares) else "-"),
            ("Average On-Screen Duration (s)", round(float(durs.mean()), 2) if len(durs) else 0),
            ("Median On-Screen Duration (s)", round(float(durs.median()), 2) if len(durs) else 0),
            ("Average Pickup Distance (km)", round(float(pk_km.mean()), 2) if len(pk_km) else 0),
            ("Average Trip Distance (km)", round(float(dr_km.mean()), 2) if len(dr_km) else 0),
        ]
        for k, v in kpis:
            ws_sum.append([k, v])

        # Minute-by-minute breakdown
        ws_sum.append([])
        start_min_row = ws_sum.max_row + 1
        ws_sum.append(
            ["Clock Minute", "Trips Appeared", "Surge Trips", "Avg Fare (Rs.)", "Avg On-Screen Duration (s)"]
        )
        _style_header_row(ws_sum, start_min_row, 5, "0F766E")

        df_m = main_df.copy()
        df_m["_min"] = df_m["Clock First Seen"].replace("", "Unknown")
        df_m["_fare"] = pd.to_numeric(df_m["Fare (Rs.)"], errors="coerce")
        df_m["_dur"] = pd.to_numeric(df_m["Visible Duration (s)"], errors="coerce")
        df_m["_surge"] = (df_m["Surge (3 Bolts)"] == "Yes").astype(int)

        for m_val, grp in df_m.groupby("_min", sort=True):
            ws_sum.append(
                [
                    m_val,
                    int(len(grp)),
                    int(grp["_surge"].sum()),
                    round(float(grp["_fare"].mean()), 1) if grp["_fare"].notna().any() else None,
                    round(float(grp["_dur"].mean()), 1) if grp["_dur"].notna().any() else None,
                ]
            )

    if results:
        ws_sum.append([])
        v_hdr_row = ws_sum.max_row + 1
        ws_sum.append(
            [
                "Video File",
                "Resolution",
                "Duration (s)",
                "Video FPS",
                "Calibrated Start Time",
                "Trips Extracted",
                "Processing Time (s)",
            ]
        )
        _style_header_row(ws_sum, v_hdr_row, 7, "334155")
        for r in results:
            ws_sum.append(
                [
                    r.video_name,
                    r.resolution,
                    round(r.duration_sec, 2),
                    round(r.fps, 2),
                    r.clock_start_calibrated or "Not calibrated (no minute change)",
                    len(r.trips),
                    round(r.processing_sec, 2),
                ]
            )

    _autofit_columns(ws_sum)

    # ------------------------------------------------------------------
    # Sheet 3: Raw OCR Audit
    # ------------------------------------------------------------------
    if not audit_df.empty:
        ws_aud = wb.create_sheet("Raw OCR Audit")
        a_headers = list(audit_df.columns)
        ws_aud.append(a_headers)
        _style_header_row(ws_aud, 1, len(a_headers), "475569")
        for row in audit_df.itertuples(index=False):
            ws_aud.append([None if pd.isna(v) else v for v in row])
        ws_aud.freeze_panes = "A2"
        _autofit_columns(ws_aud, max_w=60)

    bio = io.BytesIO()
    wb.save(bio)
    return bio.getvalue()


def save_excel(
    output_path: str,
    main_df: pd.DataFrame,
    audit_df: pd.DataFrame,
    results: Optional[list[ExtractionResult]] = None,
) -> str:
    data = build_excel_bytes(main_df, audit_df, results=results)
    with open(output_path, "wb") as f:
        f.write(data)
    return output_path
