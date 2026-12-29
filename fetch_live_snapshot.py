"""
Fetch real-time 96-hour air quality & meteorology data for all 10 Hanoi stations
and save to live_stations_snapshot.json.
Used by GitHub Actions (hourly schedule) so OnRender Free Tier never falls back
to synthetic data when Open-Meteo rate-limits Render's shared IP (HTTP 429).
"""

import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

VN_TZ = timezone(timedelta(hours=7))
FEATURE_COLS = ["PM2.5", "temperature", "humidity", "wind_speed", "precipitation", "pressure", "PM10"]

HANOI_STATIONS = {
    "Trạm Đống Đa (Láng Hạ)": {"lat": 21.0180, "lon": 105.8190},
    "Trạm Cầu Giấy (Dịch Vọng)": {"lat": 21.0360, "lon": 105.7900},
    "Trạm Hoàn Kiếm (Hồ Gươm)": {"lat": 21.0310, "lon": 105.8520},
    "Trạm Ba Đình (Kim Mã)": {"lat": 21.0340, "lon": 105.8240},
    "Trạm Hai Bà Trưng (Bách Khoa)": {"lat": 21.0060, "lon": 105.8560},
    "Trạm Tây Hồ (Quảng An)": {"lat": 21.0650, "lon": 105.8200},
    "Trạm Hà Đông (Quang Trung)": {"lat": 20.9720, "lon": 105.7760},
    "Trạm Long Biên (Nguyễn Văn Cừ)": {"lat": 21.0420, "lon": 105.8900},
    "Trạm Nam Từ Liêm (Mỹ Đình)": {"lat": 21.0200, "lon": 105.7650},
    "Trạm Bắc Từ Liêm (Cầu Diễn)": {"lat": 21.0580, "lon": 105.7550},
}

OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live_stations_snapshot.json")


def fetch_station(lat: float, lon: float, now_vn: datetime):
    aq_url = (
        f"https://air-quality-api.open-meteo.com/v1/air-quality?"
        f"latitude={lat}&longitude={lon}&hourly=pm2_5,pm10&"
        f"past_days=5&forecast_days=1&timezone=Asia%2FBangkok"
    )
    w_url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={lat}&longitude={lon}&"
        f"hourly=temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,surface_pressure&"
        f"past_days=5&forecast_days=1&timezone=Asia%2FBangkok"
    )
    req_aq = urllib.request.Request(aq_url, headers={"User-Agent": "Mozilla/5.0"})
    req_w = urllib.request.Request(w_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req_aq, timeout=15) as r_aq:
        aq_json = json.loads(r_aq.read().decode("utf-8"))
    with urllib.request.urlopen(req_w, timeout=15) as r_w:
        w_json = json.loads(r_w.read().decode("utf-8"))

    df_aq = pd.DataFrame({
        "date": pd.to_datetime(aq_json["hourly"]["time"]),
        "PM2.5": pd.to_numeric(aq_json["hourly"]["pm2_5"], errors="coerce"),
        "PM10": pd.to_numeric(aq_json["hourly"]["pm10"], errors="coerce"),
    }).drop_duplicates(subset="date").set_index("date")

    df_w = pd.DataFrame({
        "date": pd.to_datetime(w_json["hourly"]["time"]),
        "temperature": pd.to_numeric(w_json["hourly"]["temperature_2m"], errors="coerce"),
        "humidity": pd.to_numeric(w_json["hourly"]["relative_humidity_2m"], errors="coerce"),
        "wind_speed": pd.to_numeric(w_json["hourly"]["wind_speed_10m"], errors="coerce"),
        "precipitation": pd.to_numeric(w_json["hourly"]["precipitation"], errors="coerce"),
        "pressure": pd.to_numeric(w_json["hourly"]["surface_pressure"], errors="coerce"),
    }).drop_duplicates(subset="date").set_index("date")

    df_m = df_aq.join(df_w, how="inner").sort_index()
    df_m = df_m[df_m.index <= now_vn].dropna(subset=["PM2.5"])
    if len(df_m) < 96:
        raise ValueError(f"Only {len(df_m)} valid hours available")

    df_96 = df_m[FEATURE_COLS].interpolate(method="time").bfill().ffill().tail(96).round(2)
    return {
        "last_obs": df_96.index[-1].strftime("%Y-%m-%d %H:00"),
        "labels": [ts.strftime("%H:%M") for ts in df_96.index[-16:]],
        "data": np.round(df_96.values, 2).tolist(),
    }


def main():
    now_vn = datetime.now(VN_TZ).replace(minute=0, second=0, microsecond=0, tzinfo=None)
    existing = {}
    if os.path.exists(OUT_PATH):
        try:
            with open(OUT_PATH, "r", encoding="utf-8") as f:
                existing = json.load(f).get("stations", {})
        except Exception:
            existing = {}

    stations_out = {}
    ok_count = 0
    for name, info in HANOI_STATIONS.items():
        try:
            stations_out[name] = fetch_station(info["lat"], info["lon"], now_vn)
            ok_count += 1
            print(f"[OK] {name}: last_obs={stations_out[name]['last_obs']}, PM2.5={stations_out[name]['data'][-1][0]}")
        except Exception as e:
            print(f"[WARN] {name}: {e}")
            if name in existing:
                stations_out[name] = existing[name]
        time.sleep(0.4)

    if ok_count == 0:
        print("[!] Failed to fetch any station; keeping existing snapshot.")
        sys.exit(1)

    payload = {
        "updated_at_vn": now_vn.strftime("%Y-%m-%d %H:00"),
        "feature_cols": FEATURE_COLS,
        "stations": stations_out,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    print(f"[+] Saved snapshot ({ok_count}/10 live) to {OUT_PATH}")


if __name__ == "__main__":
    main()
