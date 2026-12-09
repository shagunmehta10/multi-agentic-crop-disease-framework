from datetime import date
import pytest
from crop_disease.services.weather import fetch_nasa_power_daily, disease_weather_indicators

class FakeResponse:
    def raise_for_status(self): pass
    def json(self):
        return {"properties":{"parameter":{
            "T2M":{"20261201":18.5,"20261202":19.0},
            "T2M_MAX":{"20261201":24.0,"20261202":25.0},
            "T2M_MIN":{"20261201":12.0,"20261202":13.0},
            "RH2M":{"20261201":82.0,"20261202":85.0},
            "PRECTOTCORR":{"20261201":3.2,"20261202":-999.0},
            "WS2M":{"20261201":2.1,"20261202":2.4}
        }}}
class FakeClient:
    def __init__(self): self.params=None
    def get(self,url,params): self.params=params; return FakeResponse()

def test_nasa_power_returns_dated_values_and_source_metadata():
    client=FakeClient()
    result=fetch_nasa_power_daily(30.7,76.8,start=date(2026,12,1),end=date(2026,12,2),client=client)
    assert result["status"]=="available"
    assert result["latest_observation_date"]=="2026-12-02"
    assert result["observations"][0]["relative_humidity_percent"]==82.0
    assert result["observations"][1]["precipitation_mm_day"] is None
    assert result["data_semantics"]["not_forecast"] is True
    assert client.params["community"]=="AG"

@pytest.mark.parametrize("lat,lon",[(91,0),(0,181),(-91,0)])
def test_weather_rejects_invalid_coordinates(lat,lon):
    with pytest.raises(ValueError): fetch_nasa_power_daily(lat,lon,client=FakeClient())

def test_weather_rejects_invalid_date_ranges():
    with pytest.raises(ValueError):
        fetch_nasa_power_daily(30,76,start=date(2026,12,3),end=date(2026,12,1),client=FakeClient())
    with pytest.raises(ValueError):
        fetch_nasa_power_daily(30,76,start=date(2025,1,1),end=date(2026,12,1),client=FakeClient())

def test_disease_weather_indicators_do_not_invent_thresholds():
    result=disease_weather_indicators("Wheat","Leaf rust")
    assert result["status"]=="candidate_indicators_only"
    assert result["validated_thresholds_available"] is False
    assert result["risk_score_generated"] is False

def test_unknown_disease_has_no_weather_rule():
    result=disease_weather_indicators("Apple","Unknown disease")
    assert result["status"]=="disease_rule_not_yet_curated"
