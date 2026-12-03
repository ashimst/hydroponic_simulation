"""Download hourly historical weather for Dhulikhel from Open-Meteo and cache it as CSV.

Run once: ``python scripts/fetch_weather.py``. The simulator then reads
``data/weather/dhulikhel_hourly.csv`` and never touches the network.
Stage-4 test sites: ``python scripts/fetch_weather.py --site pokhara`` (also
biratnagar, jumla) writes ``data/weather/<site>_hourly.csv``.

Source: Open-Meteo historical weather API (ERA5 / ERA5-Land reanalysis), free,
no API key. Times are local (Asia/Kathmandu).
"""
from __future__ import annotations

import argparse
import csv
import json
import urllib.parse
import urllib.request
from pathlib import Path

LATITUDE = 27.62
LONGITUDE = 85.55
SITES = {"dhulikhel": (27.62, 85.55), "pokhara": (28.21, 83.99), "biratnagar": (26.45, 87.27),
         "jumla": (29.27, 82.18)}
TIMEZONE = "Asia/Kathmandu"
VARIABLES = [
    "temperature_2m",         # degC
    "relative_humidity_2m",   # %
    "shortwave_radiation",    # W/m2, mean over the preceding hour
    "wind_speed_10m",         # km/h
    "cloud_cover",            # %
]
OUT = Path(__file__).resolve().parents[1] / "data" / "weather" / "dhulikhel_hourly.csv"


def fetch(start: str, end: str, lat: float = LATITUDE, lon: float = LONGITUDE) -> dict:
    query = urllib.parse.urlencode({
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "hourly": ",".join(VARIABLES),
        "timezone": TIMEZONE,
    })
    url = f"https://archive-api.open-meteo.com/v1/archive?{query}"
    req = urllib.request.Request(url, headers={"User-Agent": "hydroponics-sim/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.load(resp)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", default="2019-01-01")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--site", default="dhulikhel", choices=list(SITES))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out = args.out or OUT.with_name(f"{args.site}_hourly.csv")
    args.out = out

    data = fetch(args.start, args.end, *SITES[args.site])
    hourly = data["hourly"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time"] + VARIABLES)
        for i, t in enumerate(hourly["time"]):
            writer.writerow([t] + [hourly[v][i] for v in VARIABLES])
    print(f"Saved {len(hourly['time'])} hourly rows "
          f"(elevation {data.get('elevation')} m) to {args.out}")


if __name__ == "__main__":
    main()
