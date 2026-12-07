from datetime import date
import pytest
from crop_disease.services.weather import fetch_daily_weather


@pytest.mark.asyncio
async def test_weather_rejects_invalid_coordinates_before_network_call():
    with pytest.raises(ValueError, match="latitude"):
        await fetch_daily_weather(95, 77, date(2026, 1, 1), date(2026, 1, 2))


@pytest.mark.asyncio
async def test_weather_rejects_reversed_date_range_before_network_call():
    with pytest.raises(ValueError, match="start_date"):
        await fetch_daily_weather(28.5, 77.0, date(2026, 1, 2), date(2026, 1, 1))
