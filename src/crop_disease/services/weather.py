"""NASA POWER daily weather integration for crop-health context."""
from __future__ import annotations
from datetime import date, timedelta, datetime, timezone
from typing import Any
import httpx

NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
PARAMETERS = ("T2M", "T2M_MAX", "T2M_MIN", "RH2M", "PRECTOTCORR", "WS2M")
SOURCE = {
    "id": "nasa_power", "name": "NASA POWER Daily API",
    "publisher": "NASA Langley Research Center",
    "url": "https://power.larc.nasa.gov/docs/services/api/temporal/daily/",
    "product": "daily meteorological point data",
    "spatial_note": "Gridded data at source resolution; not a farm weather-station measurement.",
    "typical_meteorology_latency_days": "2-3",
}

class WeatherDataError(RuntimeError):
    pass

def _valid_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number <= -900 or number != number:
        return None
    return number

def fetch_nasa_power_daily(latitude: float, longitude: float, *, start: date | None = None,
                           end: date | None = None, client: httpx.Client | None = None) -> dict[str, Any]:
    if not -90 <= latitude <= 90:
        raise ValueError("Latitude must be between -90 and 90.")
    if not -180 <= longitude <= 180:
        raise ValueError("Longitude must be between -180 and 180.")
    end = end or (date.today() - timedelta(days=1))
    start = start or (end - timedelta(days=13))
    if start > end:
        raise ValueError("Start date must not be after end date.")
    if (end - start).days > 365:
        raise ValueError("A single weather request cannot exceed 366 calendar days.")
    params = {
        "parameters": ",".join(PARAMETERS), "community": "AG",
        "longitude": longitude, "latitude": latitude,
        "start": start.strftime("%Y%m%d"), "end": end.strftime("%Y%m%d"),
        "format": "JSON", "time-standard": "UTC",
    }
    owns_client = client is None
    session = client or httpx.Client(timeout=25.0, follow_redirects=True)
    try:
        response = session.get(NASA_POWER_URL, params=params)
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise WeatherDataError("NASA POWER daily weather data could not be retrieved.") from exc
    finally:
        if owns_client:
            session.close()
    properties = payload.get("properties", {}) if isinstance(payload, dict) else {}
    parameter_data = properties.get("parameter", {})
    if not isinstance(parameter_data, dict) or not parameter_data:
        raise WeatherDataError("NASA POWER returned no daily parameter data.")
    date_keys = sorted({key for values in parameter_data.values()
                        if isinstance(values, dict) for key in values})
    observations = []
    for day_key in date_keys:
        try:
            observed_on = datetime.strptime(day_key, "%Y%m%d").date()
        except ValueError:
            continue
        values = {key: _valid_number(parameter_data.get(key, {}).get(day_key)) for key in PARAMETERS}
        if not any(value is not None for value in values.values()):
            continue
        observations.append({
            "observed_on": observed_on.isoformat(),
            "temperature_mean_c": values["T2M"],
            "temperature_max_c": values["T2M_MAX"],
            "temperature_min_c": values["T2M_MIN"],
            "relative_humidity_percent": values["RH2M"],
            "precipitation_mm_day": values["PRECTOTCORR"],
            "wind_speed_m_s": values["WS2M"],
        })
    return {
        "status": "available" if observations else "no_valid_observations",
        "source": SOURCE, "requested_location": {"latitude": latitude, "longitude": longitude},
        "requested_period": {"start": start.isoformat(), "end": end.isoformat()},
        "latest_observation_date": observations[-1]["observed_on"] if observations else None,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "observation_count": len(observations), "observations": observations,
        "data_semantics": {
            "kind": "historical_gridded_meteorological_observations",
            "not_forecast": True, "not_field_station_measurement": True,
            "latest_date_may_lag_today": True,
        },
    }

def disease_weather_indicators(crop: str | None, disease: str | None) -> dict[str, Any]:
    text = f"{crop or ''} {disease or ''}".casefold()
    candidates = [
        ("wheat", "rust"), ("rice", "blast"), ("potato", "late blight"),
        ("tomato", "early blight"), ("grape", "black rot"),
    ]
    for crop_key, disease_key in candidates:
        if crop_key in text and disease_key in text:
            return {
                "status": "candidate_indicators_only", "crop": crop, "disease": disease,
                "candidate_weather_indicators": [
                    "relative_humidity_percent", "temperature_mean_c", "precipitation_mm_day"
                ],
                "validated_thresholds_available": False, "risk_score_generated": False,
            }
    return {"status": "disease_rule_not_yet_curated", "crop": crop, "disease": disease,
            "candidate_weather_indicators": [], "validated_thresholds_available": False,
            "risk_score_generated": False}
