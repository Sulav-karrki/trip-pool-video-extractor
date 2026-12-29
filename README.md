# Trip Pool Video Data Extractor

Extract ride request details and appearance/disappearance timestamps from Trip Pool screen-recording videos directly into a formatted Excel (`.xlsx`) or CSV spreadsheet.

## What It Extracts

For every unique ride card seen in a video (whether in **Light Mode** or **Dark Mode**, and whether it stays for minutes or flashes for a second):
- **Phone Clock & Wall-Clock Timing:** `Clock First Seen` / `Clock Last Seen` (`HH:MM` read from status bar) + `Est. Time Appeared` / `Est. Time Disappeared` (`HH:MM:SS` auto-calibrated whenever a minute rolls over)
- **Video Timeline & Duration:** `Video Appeared`, `Video Disappeared`, `Visible Duration (s)`, and `Visibility Window` (`Already at Start`, `Complete Window`, `Still at End`)
- **Fare & Badges:** `Fare (Rs.)`, `Surge (3 Bolts)` (purple 3-lightning badge), `New Badge Seen` (orange pill)
- **Passenger:** `Passenger Name`, `Passenger Rating`, `Passenger Trips` (numeric count or `Few trips`)
- **Pickup & Dropoff:** `Pickup Distance (km)`, `Pickup ETA (min)`, `Pickup Distance History` (tracks live updates like `2.4 -> 2.3`), `Pickup Location`, `Dropoff Distance (km)`, `Dropoff ETA (min)`, `Dropoff Location`
- **Derived Demand Metrics:** `Fare / Trip km (Rs.)`, `Fare / Trip min (Rs.)`, plus a `Summary & Analytics` sheet (minute-by-minute counts, surge %, averages) and a `Raw OCR Audit` sheet.

## Quick Start (Web App)

Double-click **`Start_App.bat`**, or run:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Inside the web app you can:
1. Upload one or multiple videos (or point to a local folder of recordings).
2. Adjust scan rate (`5.0 FPS` default captures trips lasting under 1 second) and OCR mode (`Hybrid: RapidOCR + Windows OCR` recommended).
3. Inspect each extracted ride alongside its cropped card image, edit any cell inline if needed, explore demand charts, and download `.xlsx` or `.csv`.

## Command-Line Batch Extraction

```powershell
# Single video
.\.venv\Scripts\python.exe cli_extract.py "path\to\video.mp4" -o extracted_trips.xlsx --date 2026-12-17

# Entire folder of videos combined into one spreadsheet
.\.venv\Scripts\python.exe cli_extract.py "path\to\recordings_folder" -o all_trips.xlsx --csv all_trips.csv
```
