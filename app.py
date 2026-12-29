"""
Streamlit Web App: Trip Pool Video Data Extractor & Demand Analytics.
"""

from __future__ import annotations

import os
import tempfile
from datetime import date

import cv2
import pandas as pd
import streamlit as st
from rapidocr_onnxruntime import RapidOCR

from exporter import build_excel_bytes, results_to_dataframe
from extractor import ExtractionResult, extract_trips_from_video, format_mm_ss

VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v")

st.set_page_config(
    page_title="Trip Pool Video Extractor",
    page_icon="🚕",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_ocr_engine() -> RapidOCR:
    cores = os.cpu_count() or 4
    return RapidOCR(
        use_cls=False,
        intra_op_num_threads=min(6, cores),
        inter_op_num_threads=1,
    )


def _bgr_to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


st.title("🚕 Trip Pool Video Data Extractor")
st.caption(
    "Automatically extract ride fares, surge indicators, passenger ratings, pickup/dropoff routes, "
    "phone clock times, and on-screen durations into a structured Excel spreadsheet."
)

# ---------------------------------------------------------------------------
# Sidebar settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Extraction Settings")
    sample_fps = st.slider(
        "Scan Rate (FPS)",
        min_value=2.0,
        max_value=10.0,
        value=5.0,
        step=0.5,
        help="5 FPS checks every 0.20s so even trips visible for <1 second are captured accurately.",
    )
    ocr_mode = st.selectbox(
        "OCR Engine Mode",
        options=["hybrid", "winocr_fast", "rapid_only"],
        index=0,
        format_func={
            "hybrid": "Hybrid: RapidOCR + Windows OCR (Recommended)",
            "winocr_fast": "Fast: Windows OCR + Smart Fallback",
            "rapid_only": "RapidOCR Only (Cross-Platform)",
        }.get,
        help="Hybrid combines RapidOCR digit accuracy with Windows OCR word spacing.",
    )

    st.divider()
    st.subheader("Time Metadata (Optional)")
    use_date = st.checkbox("Include Recording Date column", value=True)
    rec_date = st.date_input("Recording Date", value=date.today()) if use_date else None
    manual_start = st.text_input(
        "Override Start Time (HH:MM:SS)",
        value="",
        placeholder="Auto-calibrated from phone clock",
        help="Leave blank to automatically calibrate exact seconds from phone clock minute changes (e.g. 10:18 -> 10:19).",
    )

    st.divider()
    st.markdown(
        "**Tips:**\n"
        "- Supports both **Light Mode** and **Dark Mode** recordings automatically.\n"
        "- Works with single or multiple videos in one batch.\n"
        "- Handles trips that stay for minutes or flash for ~1 second.\n"
        "- Skips skeleton loading animations and empty screens automatically."
    )

# ---------------------------------------------------------------------------
# Video Input: Upload OR Local Path
# ---------------------------------------------------------------------------
tab_upload, tab_local = st.tabs(["📤 Upload Video(s)", "📁 Load from Local Path / Folder"])

uploaded_files = []
local_paths: list[str] = []

with tab_upload:
    uploaded_files = st.file_uploader(
        "Drop one or more Trip Pool screen-recording videos",
        type=["mp4", "mov", "mkv", "avi", "webm", "m4v"],
        accept_multiple_files=True,
    )

with tab_local:
    local_input = st.text_input(
        "Enter a local video file path or folder containing videos",
        placeholder=r"e.g. C:\Users\mudit\Downloads\recordings",
    )
    if local_input.strip():
        p = local_input.strip().strip('"')
        if os.path.isdir(p):
            local_paths = [
                os.path.join(p, f)
                for f in sorted(os.listdir(p))
                if f.lower().endswith(VIDEO_EXTS)
            ]
            st.info(f"Found {len(local_paths)} video(s) in folder.")
        elif os.path.isfile(p):
            local_paths = [p]
            st.info(f"Selected video: `{os.path.basename(p)}`")
        else:
            st.warning("Path not found. Please check the file or folder path.")

has_inputs = bool(uploaded_files or local_paths)

if st.button("🚀 Extract Ride Data", type="primary", disabled=not has_inputs, use_container_width=True):
    ocr_engine = get_ocr_engine()
    results: list[ExtractionResult] = []
    temp_paths_to_clean: list[str] = []

    try:
        items_to_process: list[tuple[str, str]] = []
        for uf in uploaded_files or []:
            suffix = os.path.splitext(uf.name)[1] or ".mp4"
            tf = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            tf.write(uf.getbuffer())
            tf.close()
            temp_paths_to_clean.append(tf.name)
            items_to_process.append((tf.name, uf.name))

        for lp in local_paths:
            items_to_process.append((lp, os.path.basename(lp)))

        overall_bar = st.progress(0.0, text="Initializing extraction...")
        status_box = st.empty()

        n_videos = len(items_to_process)
        for v_idx, (v_path, v_name) in enumerate(items_to_process):
            def _progress(frac: float, msg: str, idx=v_idx, name=v_name) -> None:
                total_frac = (idx + frac) / max(1, n_videos)
                overall_bar.progress(min(1.0, total_frac), text=f"[{idx + 1}/{n_videos}] {name}: {msg}")

            status_box.info(f"Processing **{v_name}** ({v_idx + 1}/{n_videos})...")
            res = extract_trips_from_video(
                video_path=v_path,
                video_name=v_name,
                sample_fps=sample_fps,
                ocr_mode=ocr_mode,
                manual_start_hhmmss=manual_start.strip() or None,
                progress_cb=_progress,
                ocr_engine=ocr_engine,
            )
            results.append(res)

        overall_bar.progress(1.0, text="Extraction complete!")
        status_box.success(
            f"Finished processing {n_videos} video(s) — extracted "
            f"**{sum(len(r.trips) for r in results)}** unique trips."
        )

        rec_date_str = rec_date.strftime("%Y-%m-%d") if rec_date else None
        main_df, audit_df = results_to_dataframe(results, recording_date=rec_date_str)
        st.session_state["extraction_results"] = results
        st.session_state["main_df"] = main_df
        st.session_state["audit_df"] = audit_df
    finally:
        for tp in temp_paths_to_clean:
            try:
                os.remove(tp)
            except OSError:
                pass

# ---------------------------------------------------------------------------
# Display results
# ---------------------------------------------------------------------------
if "main_df" in st.session_state:
    results: list[ExtractionResult] = st.session_state["extraction_results"]
    main_df: pd.DataFrame = st.session_state["main_df"]
    audit_df: pd.DataFrame = st.session_state["audit_df"]

    st.divider()

    # KPI metrics row
    total_trips = len(main_df)
    if total_trips > 0:
        fares = pd.to_numeric(main_df["Fare (Rs.)"], errors="coerce").dropna()
        durs = pd.to_numeric(main_df["Visible Duration (s)"], errors="coerce").dropna()
        surge_cnt = int((main_df["Surge (3 Bolts)"] == "Yes").sum())

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Unique Trips", total_trips)
        c2.metric("Surge Trips (⚡)", f"{surge_cnt} ({round(100*surge_cnt/total_trips)}%)")
        c3.metric("Avg Fare", f"Rs. {fares.mean():.0f}" if len(fares) else "-")
        c4.metric("Avg Visible Duration", f"{durs.mean():.1f}s" if len(durs) else "-")
        c5.metric(
            "Video Processing",
            f"{sum(r.processing_sec for r in results):.1f}s",
            help="Total compute time across uploaded videos.",
        )

        # Video metadata banner
        with st.expander("📹 Video & Clock Calibration Details", expanded=False):
            meta_rows = [
                {
                    "Video": r.video_name,
                    "Resolution": r.resolution,
                    "Duration (s)": round(r.duration_sec, 2),
                    "FPS": round(r.fps, 2),
                    "Clock Readings": ", ".join(f"{c}@{t:.1f}s" for t, c in r.clock_timeline) or "None",
                    "Calibrated Start": r.clock_start_calibrated or "Not calibrated (no minute change)",
                    "Trips": len(r.trips),
                    "Compute (s)": round(r.processing_sec, 2),
                }
                for r in results
            ]
            st.dataframe(pd.DataFrame(meta_rows), use_container_width=True, hide_index=True)

        tab_table, tab_verify, tab_charts, tab_audit = st.tabs(
            ["📊 Spreadsheet Data (Editable)", "🖼️ Visual Card Verification", "📈 Demand Charts", "🔍 Raw OCR Audit"]
        )

        with tab_table:
            st.caption("You can edit any cell directly below before downloading your Excel/CSV spreadsheet.")
            edited_df = st.data_editor(
                main_df,
                use_container_width=True,
                num_rows="dynamic",
                hide_index=True,
                key="trips_editor",
            )

            col_dl1, col_dl2 = st.columns(2)
            excel_bytes = build_excel_bytes(edited_df, audit_df, results=results)
            col_dl1.download_button(
                label="⬇️ Download Excel Spreadsheet (.xlsx)",
                data=excel_bytes,
                file_name="trip_pool_extracted_data.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                type="primary",
            )
            csv_bytes = edited_df.to_csv(index=False).encode("utf-8-sig")
            col_dl2.download_button(
                label="⬇️ Download CSV (.csv)",
                data=csv_bytes,
                file_name="trip_pool_extracted_data.csv",
                mime="text/csv",
                use_container_width=True,
            )

        with tab_verify:
            st.caption("Verify each extracted trip side-by-side against the original video card frame.")
            flat_trips = [(r.video_name, tr) for r in results for tr in r.trips]
            for idx_item, (vname, tr) in enumerate(flat_trips, start=1):
                p = tr.parsed
                dur_s = round(max(0.0, tr.last_seen_sec - tr.first_seen_sec), 2)
                badges = []
                if tr.had_surge_badge:
                    badges.append("⚡ Surge")
                if tr.had_new_badge:
                    badges.append("🆕 New")
                badge_str = " | ".join(badges) if badges else "Standard"
                with st.container(border=True):
                    col_img, col_info = st.columns([1.2, 2.2])
                    with col_img:
                        st.image(_bgr_to_rgb(tr.crop_bgr), use_container_width=True)
                    with col_info:
                        st.markdown(
                            f"**Trip #{idx_item}** ({vname}) — **Rs. {p.fare_rs}** · `{badge_str}`"
                        )
                        st.markdown(
                            f"🕒 **Phone Clock:** `{tr.clock_first}` → `{tr.clock_last}` &nbsp;|&nbsp; "
                            f"🎬 **Video:** `{format_mm_ss(tr.first_seen_sec)}` → `{format_mm_ss(tr.last_seen_sec)}` "
                            f"(`{dur_s:.1f}s` visible)"
                        )
                        st.markdown(
                            f"👤 **{p.passenger_name}** · ⭐ `{p.rating}` · 🚕 `{p.passenger_trips}`"
                        )
                        st.markdown(
                            f"📍 **Pickup:** `{p.pickup_km} km · {p.pickup_min} min` — {p.pickup_location}"
                        )
                        st.markdown(
                            f"🏁 **Dropoff:** `{p.dropoff_km} km · {p.dropoff_min} min` — {p.dropoff_location}"
                        )

        with tab_charts:
            ch1, ch2 = st.columns(2)
            with ch1:
                st.subheader("Trips Appeared per Clock Minute")
                m_counts = (
                    main_df.assign(_min=main_df["Clock First Seen"].replace("", "Unknown"))
                    .groupby("_min")
                    .size()
                    .rename("Trip Count")
                )
                st.bar_chart(m_counts)
            with ch2:
                st.subheader("Fare (Rs.) by Trip")
                fare_series = pd.to_numeric(main_df["Fare (Rs.)"], errors="coerce").dropna()
                if not fare_series.empty:
                    st.bar_chart(fare_series.rename("Fare (Rs.)"))

            ch3, ch4 = st.columns(2)
            with ch3:
                st.subheader("On-Screen Duration (seconds)")
                dur_series = pd.to_numeric(main_df["Visible Duration (s)"], errors="coerce").dropna()
                if not dur_series.empty:
                    st.bar_chart(dur_series.rename("Visible Duration (s)"))
            with ch4:
                st.subheader("Top Dropoff Locations")
                top_drop = main_df["Dropoff Location"].value_counts().head(10).rename("Count")
                st.bar_chart(top_drop)

        with tab_audit:
            st.dataframe(audit_df, use_container_width=True, hide_index=True)
    else:
        st.warning("No ride cards were detected in the uploaded video(s).")
