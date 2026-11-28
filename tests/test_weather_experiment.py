"""Offline weather experiment: join, correlations and the time-ordered model comparison (no network)."""
import pandas as pd
import pytest

import weather_experiment as we


def frames(n=24):
    hours = pd.date_range("2026-11-25T00:00Z", periods=n, freq="h")
    wind = [20 - i * 0.6 for i in range(n)]                   # wind keeps dropping ...
    training = pd.DataFrame({"timestamp": hours.strftime("%Y-%m-%dT%H:%M:%SZ"),
                             "no2_ug_m3": [40 - 1.5 * w for w in wind],      # ... so NO2 keeps rising
                             "total_intensity_veh_per_hr": [3000 + (i % 3) * 100 for i in range(n)],
                             "hour_of_day": [h.hour for h in hours]})
    weather = pd.DataFrame({"timestamp": hours, "wind_speed_10m": wind,
                            "temperature_2m": [0.0] * n, "boundary_layer_height": [400 - 5 * i for i in range(n)]})
    return training, weather


def test_join_keeps_only_hours_present_in_both_and_sorts_by_time():
    training, weather = frames()
    df = we.join(training.iloc[::-1], weather.iloc[2:])
    assert len(df) == 22 and df["timestamp"].is_monotonic_increasing


def test_wind_correlates_negatively_with_no2():
    df = we.join(*frames())
    assert we.correlations(df)["Wind speed"] == pytest.approx(-1.0)


def test_models_use_the_time_ordered_split_and_wind_beats_traffic_here():
    df = we.join(*frames())
    models, _ = we.compare_models(df)
    by = {m["name"]: m for m in models}
    assert by["traffic_only"]["method"].startswith("time-ordered")
    assert by["traffic_wind"]["test_mae"] < by["traffic_only"]["test_mae"]
    assert by["wind_only"]["beats_baseline"] is True
