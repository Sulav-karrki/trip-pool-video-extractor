"""
Unit tests for Trip Pool parser, text fusion, clock calibration, deduplication, and Excel export.
"""

from __future__ import annotations

import io
from openpyxl import load_workbook

from exporter import build_excel_bytes, results_to_dataframe
from extractor import (
    ExtractionResult,
    ParsedCard,
    TrackedTrip,
    calibrate_clock_start,
    detect_cards_in_frame,
    detect_is_light_theme,
    fuse_text_with_winocr,
    is_same_parsed_trip,
    is_trip_pool_screen,
    parse_card_ocr,
    parse_clock_text,
)
import numpy as np


def test_parse_clock_text_handles_arrow_and_zero():
    assert parse_clock_text("10:181") == "10:18"
    assert parse_clock_text("10:19") == "10:19"
    assert parse_clock_text("09:O5") == "09:05"
    assert parse_clock_text("no clock here") is None


def test_calibrate_clock_start():
    # Minute ticked from 10:18 -> 10:19 at t=34.78s, and 10:19 -> 10:20 at t=94.58s
    events = [(0.0, "10:18"), (34.58, "10:18"), (34.78, "10:19"), (94.38, "10:19"), (94.58, "10:20")]
    dt = calibrate_clock_start(events)
    assert dt is not None
    # 10:19:00 - 34.68s = 10:18:25
    assert dt.strftime("%H:%M:%S") in ("10:18:25", "10:18:26")


def test_fuse_text_with_winocr_restores_spaces_and_commas():
    r1 = "5.3km·16minCivilServiceHospitalofNepal,"
    w1 = ["5.3km • 16 min Civil Service Hospital of Nepal,", "Hospital entrance"]
    assert fuse_text_with_winocr(r1, w1) == "5.3km · 16 min Civil Service Hospital of Nepal,"

    # WinOCR reads '1' as 'I', RapidOCR reads '1' accurately while WinOCR has proper spaces
    r2 = "10.4km·33minSunauloTole,1"
    w2 = ["10.4km • 33 min Sunaulo Tole, I"]
    fused2 = fuse_text_with_winocr(r2, w2)
    assert "Sunaulo Tole, 1" in fused2

    # Comma vs period
    r3 = "0.4km · 1 min Rachana Marg. 19"
    w3 = ["0.4km • 1 min Rachana Marg, 19"]
    fused3 = fuse_text_with_winocr(r3, w3)
    assert "Rachana Marg, 19" in fused3


def test_parse_card_ocr_few_trips_and_merged_digits():
    # Simulated crop (384x130)
    items = [
        ([[20, 30], [100, 30], [100, 55], [20, 55]], "Rs. 56", 0.99),
        ([[250, 28], [330, 28], [330, 44], [250, 44]], "Passenger", 0.99),
        ([[240, 46], [335, 46], [335, 62], [240, 62]], "★5.OO·Fewtrips", 0.88),
        ([[20, 72], [280, 72], [280, 90], [20, 90]], "1.8km·5minChandraVinayakMarg,1", 0.97),
        ([[20, 94], [340, 94], [340, 112], [20, 112]], "2.3km·7minKathmandu,Ward4,Banshidhar", 0.96),
        ([[20, 114], [100, 114], [100, 128], [20, 128]], "Marg,760", 0.95),
    ]
    win_lines = [
        "Rs. 56",
        "Passenger",
        "*5.00 • AFew trips",
        "1.8km • 5 min Chandra Vinayak Marg, 1",
        "2.3km • 7 min Kathmandu, Ward 4, Banshidhar",
        "Marg, 760",
    ]
    parsed = parse_card_ocr(items, win_lines, crop_w=384, crop_h=130, is_new=True, is_surge=False)
    assert parsed.fare_rs == 56
    assert parsed.passenger_name == "Passenger"
    assert parsed.rating == 5.0
    assert parsed.passenger_trips == "Few trips"
    assert parsed.pickup_km == 1.8
    assert parsed.pickup_min == 5
    assert parsed.pickup_location == "Chandra Vinayak Marg, 1"
    assert parsed.dropoff_km == 2.3
    assert parsed.dropoff_min == 7
    assert parsed.dropoff_location == "Kathmandu, Ward 4, Banshidhar Marg, 760"


def test_parse_card_ocr_ignores_top_bleed_and_merges_numeric_trips():
    # Simulate stray top text above cy < 0.14*crop_h
    items = [
        ([[20, 2], [200, 2], [200, 14], [20, 14]], "1.2km·4minKathmandu", 0.8),
        ([[20, 32], [110, 32], [110, 56], [20, 56]], "Rs. 194", 0.99),
        ([[250, 28], [330, 28], [330, 44], [250, 44]], "Passenger", 0.99),
        ([[245, 46], [330, 46], [330, 62], [245, 62]], "★5.0027", 0.91),
        ([[20, 74], [260, 74], [260, 92], [20, 92]], "1.9km · 6 min Hospital Marg 1, 117", 0.98),
        ([[20, 96], [340, 96], [340, 114], [20, 114]], "10.0km · 29 min Bagmati, Lalitpur District, Patan,", 0.98),
        ([[20, 116], [90, 116], [90, 128], [20, 128]], "Ward5", 0.99),
    ]
    win_lines = [
        "Rs. 194",
        "Passenger",
        "1.9km • 6 min Hospital Marg 1, 117",
        "10.0km • 29 min Bagmati, Lalitpur District, Patan,",
        "Ward 5",
    ]
    parsed = parse_card_ocr(items, win_lines, crop_w=384, crop_h=130, is_new=False, is_surge=False)
    assert parsed.fare_rs == 194
    assert parsed.rating == 5.0
    assert parsed.passenger_trips == "27"
    assert parsed.pickup_location == "Hospital Marg 1, 117"
    assert parsed.dropoff_location == "Bagmati, Lalitpur District, Patan, Ward 5"


def test_is_same_parsed_trip_handles_gps_update():
    a = ParsedCard(
        fare_rs=118, passenger_name="Passenger", rating=5.0, passenger_trips="364",
        pickup_km=2.4, pickup_min=7, pickup_location="Annapurna Marg, 70",
        dropoff_km=5.3, dropoff_min=16, dropoff_location="Kathmandu, Ward 27, 35",
    )
    b = ParsedCard(
        fare_rs=118, passenger_name="Passenger", rating=5.0, passenger_trips="364",
        pickup_km=2.3, pickup_min=7, pickup_location="Annapurna Marg, 70",
        dropoff_km=5.3, dropoff_min=16, dropoff_location="Kathmandu, Ward 27, 35",
    )
    assert is_same_parsed_trip(a, b) is True


def test_excel_export_creates_all_sheets():
    p = ParsedCard(
        fare_rs=112, passenger_name="Passenger", rating=5.0, passenger_trips="234",
        pickup_km=1.5, pickup_min=5, pickup_location="Kathmandu, Ward 7",
        dropoff_km=5.3, dropoff_min=16, dropoff_location="Civil Service Hospital",
        is_new=True, is_surge=True, raw_rapid="Rs.112", raw_winocr="Rs. 112", confidence=0.98,
    )
    tr = TrackedTrip(
        trip_id=1, video_name="sample.mp4", first_seen_sec=0.0, last_seen_sec=10.0,
        clock_first="10:18", clock_last="10:18", settled_score=1.9, parsed=p,
        crop_bgr=np.zeros((60, 200, 3), dtype=np.uint8), had_new_badge=True, had_surge_badge=True,
    )
    res = ExtractionResult(
        video_name="sample.mp4", video_path="sample.mp4", duration_sec=60.0, fps=30.0,
        resolution="384x848", clock_start_calibrated="10:18:25", trips=[tr],
        clock_timeline=[(0.0, "10:18")], processing_sec=2.5, stats={},
    )
    main_df, audit_df = results_to_dataframe([res], recording_date="2026-12-17")
    xlsx = build_excel_bytes(main_df, audit_df, results=[res])
    wb = load_workbook(io.BytesIO(xlsx))
    assert set(wb.sheetnames) == {"Trips", "Summary & Analytics", "Raw OCR Audit"}
    assert wb["Trips"].max_row == 2


def test_light_theme_detection_and_card_segmentation():
    # Synthetic Light Mode frame (384x848): white bg (~254), light-gray card (~236), dark text (~20)
    frame = np.full((848, 384, 3), 254, dtype=np.uint8)
    frame[198:325, 16:368] = 236
    # Simulated dark text lines inside upper & lower halves of card
    frame[220:236, 30:120] = 20
    frame[265:278, 30:280] = 20
    frame[295:308, 30:300] = 20

    assert detect_is_light_theme(frame) is True
    assert is_trip_pool_screen(frame) is True
    cards = detect_cards_in_frame(frame)
    assert len(cards) == 1
    assert cards[0].is_light is True
    assert 195 <= cards[0].y1 <= 200
    assert 322 <= cards[0].y2 <= 327


def test_parse_card_ocr_no_km_dropoff_and_devanagari_guard():
    # Same-street dropoff without km/min prefix separated by paragraph gap
    items_same = [
        ([[20, 30], [100, 30], [100, 52], [20, 52]], "Rs. 44", 0.99),
        ([[240, 28], [320, 28], [320, 44], [240, 44]], "Passenger", 0.99),
        ([[240, 46], [320, 46], [320, 62], [240, 62]], "★5.00·6", 0.93),
        ([[20, 83], [260, 83], [260, 98], [20, 98]], "2.0km·6minMaharajgunjSadak,1", 0.97),
        ([[20, 108], [180, 108], [180, 123], [20, 123]], "MaharajgunjSadak,1", 0.97),
    ]
    win_same = ["Rs. 44", "Passenger", "2.0km • 6 min Maharajgunj Sadak, 1", "Maharajgunj Sadak, 1"]
    p_same = parse_card_ocr(items_same, win_same, crop_w=384, crop_h=135, is_new=True, is_surge=False)
    assert p_same.pickup_location == "Maharajgunj Sadak, 1"
    assert p_same.dropoff_location == "Maharajgunj Sadak, 1"
    assert p_same.dropoff_km is None
    assert is_same_parsed_trip(p_same, p_same) is True

    # Devanagari pickup read as digits '65' by RapidOCR while WinOCR has empty address
    items_dev = [
        ([[20, 30], [100, 30], [100, 52], [20, 52]], "Rs. 176", 0.99),
        ([[240, 28], [320, 28], [320, 44], [240, 44]], "Passenger", 0.99),
        ([[240, 46], [320, 46], [320, 62], [240, 62]], "★4.96·24", 0.93),
        ([[20, 74], [180, 74], [180, 88], [20, 88]], "1.9km·9min65", 0.91),
        ([[20, 100], [320, 100], [320, 114], [20, 114]], "8.6km·28minBagmati,Lalitpur,Ward4", 0.97),
    ]
    win_dev = ["Rs. 176", "Passenger", "1.9km • 9 min", "8.6km • 28 min Bagmati, Lalitpur, Ward 4"]
    p_dev = parse_card_ocr(items_dev, win_dev, crop_w=384, crop_h=130, is_new=True, is_surge=False)
    assert p_dev.pickup_location == "[Nepali / Non-English Script]"
    assert p_dev.dropoff_location == "Bagmati, Lalitpur, Ward 4"
