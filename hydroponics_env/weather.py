"""Outdoor weather for the Dhulikhel greenhouse.

Real data: ``data/weather/<site>_hourly.csv`` from ``scripts/fetch_weather.py --site <site>``
(Open-Meteo / ERA5, local time): temperature, RH, global radiation, wind (km/h in
the file, m/s here) and cloud cover (% in the file, fraction here). When that file is missing, an approximate
synthetic climatology is generated instead and a warning is issued; it exists so
the simulator runs offline and should not be used for reported results.
"""
from __future__ import annotations

import csv
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LATITUDE_DEG = 27.62
WEATHER_DIR = Path(__file__).resolve().parents[1] / "data" / "weather"
DEFAULT_CSV = WEATHER_DIR / "dhulikhel_hourly.csv"
FIELDS = ("temperature_2m", "relative_humidity_2m", "shortwave_radiation", "wind_speed_10m", "cloud_cover")
DEFAULT_WIND_KMH = 5.0
DEFAULT_CLOUD_PCT = 40.0


def site_csv(site_name: str) -> Path:
    return WEATHER_DIR / f"{site_name}_hourly.csv"


@dataclass
class WeatherRecord:
    """Hourly series. ``doy``/``hour`` are local day-of-year and hour of each row."""
    temp_c: np.ndarray
    rh_pct: np.ndarray
    solar_W_m2: np.ndarray
    wind_m_s: np.ndarray
    cloud_frac: np.ndarray
    doy: np.ndarray
    hour: np.ndarray
    source: str
    year: np.ndarray | None = None

    def __post_init__(self):
        if self.year is None:
            self.year = np.zeros(len(self.temp_c), dtype=int)

    @property
    def years(self) -> list[int]:
        return sorted(int(y) for y in np.unique(self.year))

    def __len__(self):
        return len(self.temp_c)


def load_weather(path: Path | str | None = None) -> WeatherRecord:
    path = Path(path) if path else DEFAULT_CSV
    if not path.exists():
        warnings.warn(
            f"{path} not found; using SYNTHETIC Dhulikhel climatology. "
            "Run `python scripts/fetch_weather.py` for real weather.",
            stacklevel=2,
        )
        return synthetic_weather()
    cols = {k: [] for k in FIELDS}
    doy, hour, year = [], [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            for k in FIELDS:
                v = row.get(k, "")
                if k == "wind_speed_10m" and k not in row:
                    v = DEFAULT_WIND_KMH
                elif k == "cloud_cover" and k not in row:
                    v = DEFAULT_CLOUD_PCT
                cols[k].append(np.nan if v in ("", "None", "nan", None) else float(v))
            t = row["time"]  # e.g. 2021-03-04T13:00
            y, m, d = int(t[:4]), int(t[5:7]), int(t[8:10])
            doy.append(_day_of_year(y, m, d))
            hour.append(int(t[11:13]))
            year.append(y)
    arrs = {k: _fill_gaps(np.array(v)) for k, v in cols.items()}
    # Open-Meteo radiation is the mean of the preceding hour; centre it on the hour
    solar = np.concatenate([(arrs["shortwave_radiation"][1:] + arrs["shortwave_radiation"][:-1]) / 2,
                            arrs["shortwave_radiation"][-1:]])
    return WeatherRecord(arrs["temperature_2m"], np.clip(arrs["relative_humidity_2m"], 1, 100),
                         np.maximum(solar, 0.0), np.maximum(arrs["wind_speed_10m"], 0.0) / 3.6,
                         np.clip(arrs["cloud_cover"], 0, 100) / 100.0, np.array(doy), np.array(hour, dtype=float),
                         source=str(path), year=np.array(year))


def _day_of_year(y, m, d):
    days = [31, 29 if (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)) else 28,
            31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    return sum(days[: m - 1]) + d


def _fill_gaps(a: np.ndarray) -> np.ndarray:
    bad = np.isnan(a)
    if bad.any():
        idx = np.arange(len(a))
        a = a.copy()
        a[bad] = np.interp(idx[bad], idx[~bad], a[~bad])
    return a


def clear_sky_ghi(doy: float, hour: float, latitude_deg: float = LATITUDE_DEG) -> float:
    """Clear-sky global horizontal irradiance (W/m2) at Dhulikhel, local time."""
    decl = math.radians(23.45) * math.sin(2 * math.pi * (284 + doy) / 365)
    lat = math.radians(latitude_deg)
    # Nepal time is UTC+5:45; solar noon at 85.55 E is ~12:03 local
    hour_angle = math.radians(15.0 * (hour - 12.05))
    sin_elev = (math.sin(lat) * math.sin(decl)
                + math.cos(lat) * math.cos(decl) * math.cos(hour_angle))
    if sin_elev <= 0.01:
        return 0.0
    # Meinel model: direct normal from air mass, +10% diffuse
    air_mass = 1.0 / sin_elev
    dni = 1353.0 * 0.7 ** (air_mass ** 0.678)
    return 1.1 * dni * sin_elev


# Approximate monthly climatology for ~1550 m in the Kathmandu valley rim:
# (mean temp C, diurnal range C, mean RH %, cloud fraction)
_MONTHLY = [
    (10, 13, 70, 0.20), (12, 13, 65, 0.25), (16, 13, 55, 0.30), (19, 12, 55, 0.40),
    (21, 10, 65, 0.55), (22, 7, 80, 0.75), (22, 6, 88, 0.85), (22, 6, 88, 0.85),
    (21, 7, 85, 0.70), (18, 10, 75, 0.35), (14, 12, 72, 0.20), (11, 13, 72, 0.20),
]


def synthetic_weather(years: int = 3, seed: int = 0) -> WeatherRecord:
    """Hourly synthetic weather from monthly normals with day-to-day AR(1) noise."""
    rng = np.random.default_rng(seed)
    month_start = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30])
    n = years * 365 * 24
    temp, rh, solar, cloud_out, doys, hours = (np.empty(n) for _ in range(6))
    t_anom = cloud_anom = 0.0
    for i in range(n):
        doy = (i // 24) % 365 + 1
        hour = i % 24
        if hour == 0:  # new day: evolve weather anomalies
            t_anom = 0.7 * t_anom + rng.normal(0, 1.2)
            cloud_anom = 0.6 * cloud_anom + rng.normal(0, 0.15)
        m = int(np.searchsorted(month_start, doy - 1, side="right") - 1)
        t_mean, t_range, rh_mean, cloud = _MONTHLY[m]
        cloud = float(np.clip(cloud + cloud_anom, 0.0, 1.0))
        diurnal = math.cos(2 * math.pi * (hour - 14.5) / 24)  # warmest ~14:30
        temp[i] = t_mean + t_anom + 0.5 * t_range * diurnal * (1 - 0.5 * cloud)
        rh[i] = float(np.clip(rh_mean - 15 * diurnal * (1 - cloud) + 10 * cloud_anom, 15, 100))
        solar[i] = clear_sky_ghi(doy, hour) * (1 - 0.75 * cloud ** 3)
        cloud_out[i] = cloud
        doys[i], hours[i] = doy, hour
    year = 2001 + np.arange(n) // (365 * 24)
    wind = np.full(n, DEFAULT_WIND_KMH / 3.6)
    return WeatherRecord(temp, rh, solar, wind, cloud_out, doys.astype(int), hours, source="synthetic", year=year)


class EpisodeWeather:
    """Weather for one episode, linearly interpolated at any time (hours since start).

    ``at(t)`` returns (T C, RH %, global solar W/m2, wind m/s, cloud fraction).
    ``soil_temp`` is the deep-soil (and mains-water) temperature: the mean outdoor
    temperature of the 30 days before transplant (no look-ahead).
    """

    def __init__(self, record: WeatherRecord, start_index: int, n_hours: int):
        sl = slice(start_index, start_index + n_hours + 2)
        self.temp = record.temp_c[sl].tolist()
        self.rh = record.rh_pct[sl].tolist()
        self.solar = record.solar_W_m2[sl].tolist()
        self.wind = record.wind_m_s[sl].tolist()
        self.cloud = record.cloud_frac[sl].tolist()
        lo = max(0, start_index - 30 * 24)
        self.soil_temp = float(np.mean(record.temp_c[lo:start_index + 1]))
        self.start_index = start_index
        self.start_year = int(record.year[start_index])
        self.start_hour = float(record.hour[start_index])
        self.start_doy = int(record.doy[start_index])

    def at(self, t_h: float) -> tuple:
        """(temp C, RH %, global solar W/m2, wind m/s, cloud fraction) at ``t_h`` hours after the start."""
        i = int(t_h)
        f = t_h - i
        j = min(i + 1, len(self.temp) - 1)
        i = min(i, len(self.temp) - 1)
        return (self.temp[i] + f * (self.temp[j] - self.temp[i]),
                self.rh[i] + f * (self.rh[j] - self.rh[i]),
                self.solar[i] + f * (self.solar[j] - self.solar[i]),
                self.wind[i] + f * (self.wind[j] - self.wind[i]),
                self.cloud[i] + f * (self.cloud[j] - self.cloud[i]))
