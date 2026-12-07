"""NASA POWER daily weather client."""
from datetime import date
from typing import Any
import httpx

NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
DEFAULT_PARAMETERS = "T2M,RH2M,PRECTOTCORR,WS2M"


async def fetch_daily_weather(latitude: float, longitude: float, start_date: date, end_date: date) -> dict[str, Any]:
    if not -90 <= latitude <= 90:
        raise ValueError("latitude must be between -90 and 90")
    if not -180 <= longitude <= 180:
        raise ValueError("longitude must be between -180 and 180")
    if start_date > end_date:
        raise ValueError("start_date must be on or before end_date")
    params = {
        "parameters": DEFAULT_PARAMETERS, "community": "AG",
        "longitude": longitude, "latitude": latitude,
        "start": start_date.strftime("%Y%m%d"), "end": end_date.strftime("%Y%m%d"),
        "format": "JSON",
    }
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.get(NASA_POWER_URL, params=params)
        response.raise_for_status()
        payload = response.json()
    properties = payload.get("properties", {})
    parameter_data = properties.get("parameter", {})
    if not parameter_data:
        raise ValueError("NASA POWER returned no daily parameter data")
    return {
        "source": "NASA POWER Daily API", "latitude": latitude, "longitude": longitude,
        "start_date": start_date.isoformat(), "end_date": end_date.isoformat(),
        "data": parameter_data, "metadata": payload.get("header", {}),
    }
