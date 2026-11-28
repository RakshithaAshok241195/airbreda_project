"""
weather_experiment.py - offline investigation: does weather explain NO2 better than traffic?

The deployed model predicts NO2 from traffic only (the course's interface). On the
time-ordered test it did not beat a simple average, and NO2 doubled on 27 November
while traffic stayed the same. This script tests the obvious suspect: the weather.

Steps (all offline, nothing is deployed):
  1. read data/training_data.csv (NO2 + traffic per hour, built by build_training_data.py)
  2. fetch hourly weather for Breda for exactly those hours from Open-Meteo
     (free, no key): wind speed, temperature, and the 'air ceiling' (boundary-layer height:
     how high the air near the ground can rise and mix; a low ceiling traps exhaust)
     -> saved to data/weather_breda.csv, so the results stay reproducible
  3. per-day summary and hour-by-hour correlations with NO2
  4. compare linear models with the SAME time-ordered split as train_model.py
     (first 75% of hours train, last 25% test) and the same "simple guess" baseline
  5. write model/findings.json (shown on the dashboard's /findings page) and two CSV reports

Run from the repo root:
    python src/weather_experiment.py            # fetch weather, then analyse
    python src/weather_experiment.py --offline  # reuse data/weather_breda.csv

Weather source: Open-Meteo historical forecast API (model data for a grid point at
Breda, ~1-2 km resolution) - not a measurement at the NO2 station. It agrees with
KNMI station Gilze-Rijen for these days.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

import train_model as tm

LAT, LON = 51.585, 4.795            # Breda, near station NL10240 (Tilburgseweg)
WEATHER_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
WEATHER_VARS = ["wind_speed_10m", "temperature_2m", "boundary_layer_height"]
TRAINING = Path("data/training_data.csv")
WEATHER_CSV = Path("data/weather_breda.csv")
FINDINGS = Path("model/findings.json")

FEATURE_SETS = {                    # name -> (inputs, plain-language label)
    "traffic_only": (["total_intensity_veh_per_hr"], "Traffic only (deployed)"),
    "wind_only": (["wind_speed_10m"], "Wind only"),
    "traffic_wind": (["total_intensity_veh_per_hr", "wind_speed_10m"], "Traffic + wind"),
    "traffic_wind_mixing": (["total_intensity_veh_per_hr", "wind_speed_10m", "boundary_layer_height"],
                            "Traffic + wind + air ceiling"),
}
CORRELATE = {"total_intensity_veh_per_hr": "Traffic", "wind_speed_10m": "Wind speed",
             "boundary_layer_height": "Air ceiling", "temperature_2m": "Temperature"}


def fetch_weather(start, end):
    """Hourly weather for Breda between two dates (inclusive), in UTC."""
    import requests  # imported here so the tests need no network
    params = {"latitude": LAT, "longitude": LON, "timezone": "UTC",
              "start_date": start, "end_date": end, "hourly": ",".join(WEATHER_VARS)}
    r = requests.get(WEATHER_URL, params=params, timeout=30)
    r.raise_for_status()
    w = pd.DataFrame(r.json()["hourly"]).rename(columns={"time": "timestamp"})
    w["timestamp"] = pd.to_datetime(w["timestamp"], utc=True)
    return w


def join(training, weather):
    """One row per hour that has NO2, traffic AND weather, sorted by time."""
    t = training.copy()
    t["timestamp"] = pd.to_datetime(t["timestamp"], utc=True)
    w = weather.copy()
    w["timestamp"] = pd.to_datetime(w["timestamp"], utc=True)
    return t.merge(w, on="timestamp", how="inner").sort_values("timestamp").reset_index(drop=True)


def per_day(df):
    """Daily averages (UTC days) - the 'clue' table."""
    g = df.assign(day=df["timestamp"].dt.strftime("%Y-%m-%d")).groupby("day")
    out = pd.DataFrame({
        "hours": g.size(),
        "no2_mean": g["no2_ug_m3"].mean(), "no2_max": g["no2_ug_m3"].max(),
        "traffic_mean": g["total_intensity_veh_per_hr"].mean(),
        "wind_mean_kmh": g["wind_speed_10m"].mean(),
        "mixing_layer_mean_m": g["boundary_layer_height"].mean(),
        "temp_min_c": g["temperature_2m"].min()})
    return out.round(1).reset_index()


def correlations(df):
    """Hour-by-hour correlation of each variable with NO2 (-1..+1)."""
    return {label: round(float(df["no2_ug_m3"].corr(df[col])), 2) for col, label in CORRELATE.items()}


def compare_models(df):
    """Same time-ordered split and baseline as train_model.py, one linear model per feature set."""
    y = df["no2_ug_m3"]
    rows, fitted = [], {}
    for name, (cols, label) in FEATURE_SETS.items():
        scores = tm.held_out_scores(LinearRegression, df[cols], y)
        model = LinearRegression().fit(df[cols], y)
        fitted[name] = (cols, model)
        rows.append({"name": name, "label": label, "inputs": cols,
                     "test_mae": round(float(scores["mae"]), 2), "test_r2": round(float(scores["r2"]), 2),
                     "in_sample_r2": round(float(model.score(df[cols], y)), 2),
                     "baseline_mae": round(float(scores["baseline_mae"]), 2), "method": scores["method"]})
    for r in rows:
        r["beats_baseline"] = r["test_mae"] < r["baseline_mae"]
    return rows, fitted


def worst_hour(df, fitted):
    """The test hour with the highest NO2: what each model predicted for it (trained on the training hours)."""
    cut = int(len(df) * 0.75)
    train, test = df.iloc[:cut], df.iloc[cut:]
    row = test.loc[test["no2_ug_m3"].idxmax()]
    preds = {}
    for name in ("traffic_only", "traffic_wind"):
        cols = fitted[name][0]
        m = LinearRegression().fit(train[cols], train["no2_ug_m3"])
        preds[name] = round(float(m.predict(row[cols].to_frame().T)[0]), 1)
    return {"timestamp": row["timestamp"].strftime("%Y-%m-%dT%H:%M:%SZ"), "measured": round(float(row["no2_ug_m3"]), 1),
            "traffic": round(float(row["total_intensity_veh_per_hr"])), "wind_kmh": round(float(row["wind_speed_10m"]), 1),
            "predicted": preds}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="reuse data/weather_breda.csv instead of fetching")
    args = parser.parse_args(argv)

    training = pd.read_csv(TRAINING).sort_values("timestamp").reset_index(drop=True)
    if args.offline:
        weather = pd.read_csv(WEATHER_CSV)
    else:
        start, end = training["timestamp"].min()[:10], training["timestamp"].max()[:10]
        weather = fetch_weather(start, end)
        weather.to_csv(WEATHER_CSV, index=False)
        print(f"Weather fetched for {start} -> {end} and saved to {WEATHER_CSV}")
    df = join(training, weather)
    print(f"Hours with NO2 + traffic + weather: {len(df)} of {len(training)}\n")
    if len(df) < tm.MIN_ROWS_FOR_SPLIT:
        print("Too few hours for the time-ordered comparison.")
        return 1

    days = per_day(df)
    corr = correlations(df)
    models, fitted = compare_models(df)
    example = worst_hour(df, fitted)
    tw = fitted["traffic_wind"][1]
    effects = {"traffic_per_1000_veh": round(float(tw.coef_[0]) * 1000, 2), "wind_per_kmh": round(float(tw.coef_[1]), 2)}

    print("=== Per day (UTC) ===")
    print(days.to_string(index=False))
    print("\n=== Correlation with NO2 (hour by hour) ===")
    for k, v in corr.items():
        print(f"  {k:22s} {v:+.2f}")
    print(f"\n=== Models, same time-ordered test as train_model.py ({models[0]['method']}) ===")
    print(f"  {'simple guess (average)':32s} test MAE {models[0]['baseline_mae']:6.2f}")
    for m in models:
        print(f"  {m['label']:32s} test MAE {m['test_mae']:6.2f}   explains {m['in_sample_r2']:.0%} of NO2 variation (all hours)"
              f"   {'BEATS the simple guess' if m['beats_baseline'] else 'worse than the simple guess'}")
    print(f"\nWith wind in the model (fitted on all hours): traffic {effects['traffic_per_1000_veh']:+.2f} µg/m³ per 1,000 veh/h, "
          f"wind {effects['wind_per_kmh']:+.2f} µg/m³ per km/h")
    print(f"Worst test hour {example['timestamp']}: measured {example['measured']}, "
          f"traffic-only predicted {example['predicted']['traffic_only']}, traffic + wind {example['predicted']['traffic_wind']}")

    findings = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "period_utc": [df["timestamp"].min().strftime("%Y-%m-%dT%H:%M:%SZ"), df["timestamp"].max().strftime("%Y-%m-%dT%H:%M:%SZ")],
        "hours": len(df),
        "weather_source": "Open-Meteo historical forecast API, grid point at Breda (model data, not a station measurement)",
        "days": days.to_dict(orient="records"),
        "correlations": corr,
        "models": models,
        "effects_with_wind": effects,
        "worst_test_hour": example,
        "limitations": ["Only about three days of data: essentially one weather situation.",
                        "Correlation is not proof of cause, and neighbouring hours are not independent.",
                        "Weather is model data for Breda, not measured at the NO2 station.",
                        "Not deployed: the course defines predict(traffic, hour), and a live weather feed would add a failure point."],
    }
    FINDINGS.write_text(json.dumps(findings, indent=2), encoding="utf-8")
    Path("reports").mkdir(exist_ok=True)
    pd.DataFrame(models).drop(columns=["inputs"]).to_csv("reports/weather_experiment.csv", index=False)
    pd.Series(corr, name="correlation_with_no2").to_csv("reports/weather_correlations.csv")
    print(f"\nSaved {FINDINGS}, reports/weather_experiment.csv, reports/weather_correlations.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
