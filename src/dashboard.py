"""
dashboard.py - AirBreda dashboard + API (Day 4 Lab 2, graded on Day 5).

    uvicorn dashboard:app --host 0.0.0.0 --port 8000

Routes
    GET /site/{site_id}   site_id in hrl, hrr, vwd, vwa
    GET /health           both ingestion sources side by side (Day 5 shape)
    GET /model            the model card of the model that is serving
    GET /history          the last 24 hours: measured NO2, total traffic and the model's
                          prediction for that traffic, plus the live error of the model
    GET /                 the human dashboard - just another client of /site/{id}

WHERE EACH FIELD OF /site/{id} COMES FROM (required comment, Day 4)
    site_id                  the URL
    no2_ug_m3                RDS sensor_readings: newest NO2 for station NL10240 that is
                             not null and not flagged (stale/null rows are kept in the
                             database by ingest_air.py, but never shown as "the" reading).
                             The same real station covers all four sites (Day 3/4).
    intensity_veh_per_hr     S3: that site's file for the newest COMPLETE traffic hour,
                             ndw/YYYY-MM-DD/HH-<site>.csv, summed over valid lanes
                             (features.site_intensity: NDW's -1 never counts).
    no2_ug_m3_predicted      predict.predict(total_intensity_veh_per_hr, hour_of_day)
    no2_exceedance_risk      same call: sigmoid around the threshold in predict.py
    timestamp                when the NO2 value was measured (its Luchtmeetnet label, UTC)
    no2_hour_utc             the hour the NO2 value describes (its label marks the END of
                             that hour, features.no2_window). When it equals traffic_hour_utc,
                             actual and predicted describe the SAME hour and can be compared.
    threshold_ug_m3          the exceedance threshold the risk refers to (predict.py)
    total_intensity_veh_per_hr, traffic_hour_utc
                             the model's INPUT: the sum of all four sites in that hour and
                             the hour itself. The model was trained on the TOTAL, so the
                             total - not this one site - goes in (no training-serving
                             skew). That's why all four sites share one prediction.

IF predict() RAISES (required comment, Day 4)
The request does NOT fail. It degrades: no2_ug_m3 and intensity_veh_per_hr are still
returned (they are real measurements, and independent of the model), while
no2_ug_m3_predicted and no2_exceedance_risk are null and "warnings" says why. A broken
model must not hide real air-quality data from a policy officer; and a null is honest,
where a made-up default (e.g. risk 0) would look like a real, reassuring answer.
The same applies the other way: if S3 or RDS is unreachable, whatever is still
available is returned. Only if NO data at all is available does the route answer 503.

S3 ACCESS WITH ONLY s3:GetObject (Day 4 least privilege)
The latest file is found by BUILDING its key from the clock (this hour, then the hours
before), not by listing the bucket - so the VM role needs no s3:ListBucket. Note: without
ListBucket, S3 answers a missing key with AccessDenied (403) instead of NoSuchKey (404),
so both are treated as "not there (yet)".
"""
import io
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse

import features
import predict as model_api
from airbreda_common import get_connection, log_event, setup_logging, utc_iso

import logging

STATION = "NL10240"
SITES = features.SITES                       # ("hrl", "hrr", "vwd", "vwa")
S3_PREFIX = "ndw/"                            # the live pipeline's files
LOOKBACK_HOURS = int(os.environ.get("TRAFFIC_LOOKBACK_HOURS", "6"))
HEALTH_WINDOW_HOURS = 24                      # bad_data_count covers the last 24 hours
CACHE_SECONDS = int(os.environ.get("DASHBOARD_CACHE_SECONDS", "60"))
STALE_AFTER = {"luchtmeetnet": timedelta(hours=3), "ndw": timedelta(hours=2)}
MODEL_CARD = model_api.MODEL_DIR / "model_card.json"   # next to model.pkl (see predict.py)
FINDINGS = model_api.MODEL_DIR / "findings.json"       # saved results of src/weather_experiment.py (offline)

setup_logging()
# Keep stdout pure JSON (Day 5: structured logging). boto3 would otherwise print
# plain-text lines like "Found credentials in environment variables."
for noisy in ("botocore", "boto3", "urllib3", "s3transfer"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
S3_PARALLEL = 16                              # S3 GETs in flight at once

# Where is this instance running? Shown as a badge on the page and in /model.
RUNTIMES = {"local": "Local (laptop)", "docker-laptop": "Docker (laptop)",
            "aws-ec2": "AWS EC2 (eu-west-1)"}


def runtime():
    env = os.environ.get("DEPLOY_ENV") or ("docker" if Path("/.dockerenv").exists() else "local")
    return {"environment": env, "label": RUNTIMES.get(env, env)}
app = FastAPI(title="AirBreda", version="1.0")


# ---------------------------------------------------------------- small TTL cache

_cache, _cache_lock, _key_locks = {}, threading.Lock(), {}


def cached(key, seconds, compute):
    """Return compute() at most once per `seconds`, and compute it only ONCE at a time.

    One page load fires four /site calls at the same moment. Without the per-key
    lock, all four would miss the empty cache and each do the full RDS + S3 work
    (a "cache stampede"). With it, the first computes and the others wait for it.
    """
    with _cache_lock:
        lock = _key_locks.setdefault(key, threading.Lock())
    with lock:
        hit = _cache.get(key)
        if hit and time.monotonic() - hit[0] < seconds:
            return hit[1]
        value = compute()
        _cache[key] = (time.monotonic(), value)
        return value


def now_utc():
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------- data access: RDS

def latest_no2():
    """(value, measured_at) of the newest usable NO2 reading."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""SELECT timestamp, value FROM sensor_readings
                           WHERE station_id = %s AND component = 'NO2'
                             AND value IS NOT NULL AND NOT COALESCE(is_flagged, FALSE)
                           ORDER BY timestamp DESC LIMIT 1""", (STATION,))
            row = cur.fetchone()
    finally:
        conn.close()
    return (float(row[1]), row[0]) if row else (None, None)


def no2_health(hours=HEALTH_WINDOW_HOURS):
    """Newest NO2 reading time + flagged (null/stale) readings in the window."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""SELECT MAX(timestamp),
                                  COUNT(*) FILTER (WHERE is_flagged AND timestamp > now() - %s * interval '1 hour')
                           FROM sensor_readings WHERE station_id = %s AND component = 'NO2'""",
                        (hours, STATION))
            newest, flagged = cur.fetchone()
    finally:
        conn.close()
    return newest, int(flagged or 0)


# ---------------------------------------------------------------- data access: S3

@lru_cache(maxsize=1)
def s3_client():
    """One client for the whole process: creating one per call repeats the credential lookup."""
    import boto3
    from botocore.config import Config
    return boto3.client("s3", config=Config(max_pool_connections=S3_PARALLEL))


def s3_get(key):
    """(bytes, last_modified) for a key, or None if it isn't there (yet)."""
    from botocore.exceptions import ClientError
    try:
        obj = s3_client().get_object(Bucket=os.environ["S3_BUCKET"], Key=key)
        return obj["Body"].read(), obj["LastModified"]
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in ("NoSuchKey", "AccessDenied", "404", "403"):
            return None
        raise


def site_key(site, window):
    return f"{S3_PREFIX}{window:%Y-%m-%d}/{window:%H}-{site}.csv"


def fetch_many(get, keys):
    """GET many keys IN PARALLEL: 96 files take about as long as a handful, not 96 in a row."""
    keys = list(keys)
    with ThreadPoolExecutor(max_workers=S3_PARALLEL) as pool:
        return dict(zip(keys, pool.map(get, keys)))


def count_invalid(csv_bytes):
    """NDW sentinel values (-1) in one file: the lane format keeps them, by design."""
    df = pd.read_csv(io.BytesIO(csv_bytes))
    if "invalid_values" in df.columns:                      # summary format
        return int(df["invalid_values"].fillna(0).sum())
    return int((pd.to_numeric(df.get("value"), errors="coerce") < 0).sum())


def latest_traffic(get=s3_get, now=None, lookback=LOOKBACK_HOURS):
    """The newest hour for which ALL FOUR sites have a file.

    Returns {"window", "per_site", "total", "uploaded_at"} or None. The newest hour
    can be half-written (the cron job uploads site by site), hence "complete".
    """
    newest = features.traffic_window(now or now_utc())
    windows = [newest - timedelta(hours=back) for back in range(lookback + 1)]
    found = fetch_many(get, (site_key(site, w) for w in windows for site in SITES))
    for window in windows:                                    # newest first
        files = {site: found[site_key(site, window)] for site in SITES}
        if all(files.values()):
            per_site = {site: features.site_intensity(body)[0] for site, (body, _) in files.items()}
            return {"window": window, "per_site": per_site,
                    "total": features.total_intensity(per_site),
                    "uploaded_at": max(modified for _, modified in files.values())}
    return None


def ndw_health(get=s3_get, now=None, hours=HEALTH_WINDOW_HOURS):
    """Newest upload time + NDW sentinel values in the files of the last `hours`."""
    newest_window = features.traffic_window(now or now_utc())
    keys = [site_key(site, newest_window - timedelta(hours=back)) for back in range(hours) for site in SITES]
    last_upload, bad = None, 0
    for found in fetch_many(get, keys).values():
        if found:
            body, modified = found
            bad += count_invalid(body)
            last_upload = modified if last_upload is None else max(last_upload, modified)
    return last_upload, bad


# ---------------------------------------------------------------- history (chart + live error)

HISTORY_HOURS = 24
HISTORY_RANGES = (24, 48, 168)   # the chart's 24 h / 48 h / 7 days buttons; 24 stays the default


def no2_history(hours=HISTORY_HOURS):
    """Usable (not flagged, not null) NO2 per hour WINDOW for the last `hours`."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""SELECT timestamp, value FROM sensor_readings
                           WHERE station_id = %s AND component = 'NO2'
                             AND value IS NOT NULL AND NOT COALESCE(is_flagged, FALSE)
                             AND timestamp > now() - %s * interval '1 hour'""",
                        (STATION, hours + 2))
            rows = cur.fetchall()
    finally:
        conn.close()
    return {features.no2_window(ts): float(v) for ts, v in rows}


def traffic_history(get=s3_get, now=None, hours=HISTORY_HOURS):
    """Total intensity per hour window, only for hours where all four sites have a file."""
    newest = features.traffic_window(now or now_utc())
    windows = [newest - timedelta(hours=back) for back in range(hours)]
    found = fetch_many(get, (site_key(site, w) for w in windows for site in SITES))
    totals = {}
    for w in windows:
        files = [found[site_key(site, w)] for site in SITES]
        if all(files):
            per_site = {site: features.site_intensity(f[0])[0] for site, f in zip(SITES, files)}
            totals[w] = features.total_intensity(per_site)
    return totals


def build_history(no2_by_hour, traffic_by_hour, now=None, hours=HISTORY_HOURS):
    """One row per hour; prediction made from that hour's traffic with the deployed model.

    The live error only uses hours that have BOTH a measured NO2 value and a
    prediction, so measured and predicted always describe the same hour.
    """
    newest = features.traffic_window(now or now_utc())
    rows, errors = [], []
    for back in reversed(range(hours)):
        w = newest - timedelta(hours=back)
        total = traffic_by_hour.get(w)
        predicted = risk = None
        if total is not None:
            try:
                p = model_api.predict(total, features.hour_of_day(w))
                predicted, risk = p["no2_ug_m3_predicted"], p["no2_exceedance_risk"]
            except Exception as exc:
                log_event(logging.ERROR, "predict_failed", error=repr(exc), hour=utc_iso(w))
        actual = no2_by_hour.get(w)
        if actual is not None and predicted is not None:
            errors.append(abs(predicted - actual))
        rows.append({"hour_utc": utc_iso(w), "local_hour": features.hour_of_day(w),
                     "no2_actual": actual, "no2_predicted": predicted,
                     "exceedance_risk": risk, "total_intensity_veh_per_hr": total})
    live = {"hours_compared": len(errors),
            "mae_ug_m3": round(sum(errors) / len(errors), 2) if errors else None}
    # The threshold is the WHO 24-HOUR guideline, so the meaningful comparison is the
    # average of the measured hours over the LAST 24 hours - the guideline used as intended,
    # whichever range (24 h, 48 h, 7 days) the chart shows.
    measured = [r["no2_actual"] for r in rows[-24:] if r["no2_actual"] is not None]
    mean = round(sum(measured) / len(measured), 1) if measured else None
    daily = {"mean_ug_m3": mean, "hours_measured": len(measured),
             "above_guideline": (mean > model_api.THRESHOLD_UG_M3) if mean is not None else None}
    return {"hours": rows, "live_error": live, "no2_24h_mean": daily,
            "threshold_ug_m3": model_api.THRESHOLD_UG_M3}


# ---------------------------------------------------------------- one snapshot for all sites

def snapshot():
    """Everything /site/{id} needs, computed once and shared by the four sites."""
    warnings = []
    try:
        no2, no2_at = latest_no2()
        if no2 is None:
            warnings.append("no_no2_reading_in_database")
    except Exception as exc:
        no2, no2_at = None, None
        warnings.append("no2_unavailable")
        log_event(logging.ERROR, "no2_read_failed", error=str(exc))

    try:
        traffic = latest_traffic()
        if traffic is None:
            warnings.append(f"no_complete_traffic_hour_in_last_{LOOKBACK_HOURS}h")
    except Exception as exc:
        traffic = None
        warnings.append("traffic_unavailable")
        log_event(logging.ERROR, "traffic_read_failed", error=str(exc))

    prediction = {"no2_ug_m3_predicted": None, "no2_exceedance_risk": None}
    if traffic and traffic["total"] is not None:
        try:
            prediction = model_api.predict(traffic["total"], features.hour_of_day(traffic["window"]))
        except Exception as exc:                 # degrade, don't fail (see module docstring)
            warnings.append("prediction_unavailable")
            log_event(logging.ERROR, "predict_failed", error=repr(exc))
    return {"no2": no2, "no2_at": no2_at, "traffic": traffic, "prediction": prediction,
            "warnings": warnings}


# ---------------------------------------------------------------- routes

@app.middleware("http")
async def log_requests(request: Request, call_next):
    started = time.perf_counter()
    response = await call_next(request)
    log_event(logging.INFO, "http_request", method=request.method, path=request.url.path,
              status=response.status_code, duration_ms=round((time.perf_counter() - started) * 1000, 1))
    return response


@app.get("/site/{site_id}")
def site(site_id: str):
    if site_id not in SITES:
        raise HTTPException(status_code=404, detail=f"unknown site '{site_id}', use one of {list(SITES)}")
    s = cached("snapshot", CACHE_SECONDS, snapshot)
    traffic = s["traffic"]
    if s["no2"] is None and traffic is None:
        raise HTTPException(status_code=503, detail={"warnings": s["warnings"]})
    return {
        # --- the Day 5 contract ---
        "site_id": site_id,
        "no2_ug_m3": s["no2"],
        "intensity_veh_per_hr": traffic["per_site"][site_id] if traffic else None,
        "no2_exceedance_risk": s["prediction"]["no2_exceedance_risk"],
        "timestamp": utc_iso(s["no2_at"]) if s["no2_at"] else None,
        # --- extra, for the dashboard and for transparency ---
        "no2_ug_m3_predicted": s["prediction"]["no2_ug_m3_predicted"],
        "total_intensity_veh_per_hr": traffic["total"] if traffic else None,
        "traffic_hour_utc": utc_iso(traffic["window"]) if traffic else None,
        "no2_hour_utc": utc_iso(features.no2_window(s["no2_at"])) if s["no2_at"] else None,
        "threshold_ug_m3": model_api.THRESHOLD_UG_M3,
        "warnings": s["warnings"],
    }


@app.get("/health")
def health():
    def compute():
        status, result = "ok", {}
        for source, read in (("luchtmeetnet", no2_health), ("ndw", ndw_health)):
            try:
                last, bad = read()
                result[source] = {"last_successful_fetch": utc_iso(last) if last else None,
                                  "bad_data_count": bad}
                if last is None or now_utc() - last > STALE_AFTER[source]:
                    status = "degraded"
            except Exception as exc:
                result[source] = {"last_successful_fetch": None, "bad_data_count": None,
                                  "error": str(exc)}
                status = "degraded"
                log_event(logging.ERROR, "health_check_failed", source=source, error=str(exc))
        return {"status": status, **result, "bad_data_window_hours": HEALTH_WINDOW_HOURS}
    return cached("health", 300, compute)


@app.get("/history")
def history(hours: int = HISTORY_HOURS):
    """Hourly measured vs predicted NO2 and traffic. `hours` = 24 (default), 48 or 168 (7 days).

    7 days reads 168 x 4 = 672 small S3 files (in parallel), so each range is cached for 5 minutes.
    """
    if hours not in HISTORY_RANGES:
        raise HTTPException(status_code=400, detail=f"hours must be one of {list(HISTORY_RANGES)}")

    def compute():
        no2, traffic, warnings = {}, {}, []
        try:
            no2 = no2_history(hours=hours)
        except Exception as exc:
            warnings.append("no2_unavailable")
            log_event(logging.ERROR, "history_no2_failed", error=str(exc))
        try:
            traffic = traffic_history(hours=hours)
        except Exception as exc:
            warnings.append("traffic_unavailable")
            log_event(logging.ERROR, "history_traffic_failed", error=str(exc))
        return {**build_history(no2, traffic, hours=hours), "range_hours": hours, "warnings": warnings}
    return cached(f"history_{hours}", 300, compute)


@app.get("/model")
def model():
    try:
        card = json.loads(MODEL_CARD.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="model_card.json not found")
    keep = ("chosen_candidate", "description", "trained_at", "training_rows", "training_period_utc",
            "coefficients", "metrics", "limitations")
    return {**{k: card.get(k) for k in keep}, "threshold_ug_m3": model_api.THRESHOLD_UG_M3,
            "runtime": runtime()}


@app.get("/findings.json")
def findings_data():
    """The saved results of the OFFLINE weather experiment. Nothing is computed or fetched live,
    so this page adds no new failure point to the deployed system."""
    try:
        return json.loads(FINDINGS.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="findings.json not found - run src/weather_experiment.py")


@app.get("/findings", response_class=HTMLResponse)
def findings_page():
    return HTMLResponse(FINDINGS_PAGE)


@app.get("/", response_class=HTMLResponse)
def page():
    return HTMLResponse(PAGE)


PAGE = """<!doctype html>
<html lang="en" data-theme="light"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AirBreda · Traffic and air quality at the A27</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<script>
  // Apply the saved (or system) theme before the page paints, so it never flashes.
  (function(){ try { var t = localStorage.getItem("airbreda-theme") ||
    (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    document.documentElement.setAttribute("data-theme", t); } catch (e) {} })();
</script>
<style>
  :root{--bg:#f3f5f8;--card:#ffffff;--card2:#f6f8fa;--ink:#17222d;--muted:#5f6c79;--line:#e1e6ec;--grid:#eef1f4;
        --accent:#0b5e8e;--accent2:#1a7fb8;--top:rgba(255,255,255,.9);--shadow:0 1px 2px rgba(15,35,55,.05);
        --good:#1f9254;--goodbg:#e5f4eb;--mod:#b97a00;--modbg:#fdf2d6;--high:#c73636;--highbg:#fbe4e4;--none:#8592a0;--nonebg:#edf0f3;
        --c-measured:#0b4f7a;--c-fill:rgba(11,79,122,.10);--c-est:#d98c0b;--c-guide:#c73636;--c-bars:rgba(26,127,184,.28);--c-rush:rgba(185,122,0,.08);
        --aws-compute:#ED7100;--aws-db:#3B48CC;--aws-storage:#3F8624;--aws-sec:#DD344C;--aws-ext:#6b7785}
  [data-theme="dark"]{--bg:#0d141c;--card:#141e29;--card2:#192634;--ink:#e3eaf1;--muted:#93a3b3;--line:#253546;--grid:#1d2b3a;
        --accent:#5bb4e6;--accent2:#5bb4e6;--top:rgba(13,20,28,.9);--shadow:0 1px 2px rgba(0,0,0,.35);
        --good:#4cc283;--goodbg:rgba(76,194,131,.13);--mod:#e9b04a;--modbg:rgba(233,176,74,.13);--high:#ff7b7b;--highbg:rgba(255,123,123,.13);--none:#8e9eae;--nonebg:#1e2c3b;
        --c-measured:#7cc4ee;--c-fill:rgba(124,196,238,.12);--c-est:#e9b04a;--c-guide:#ff7b7b;--c-bars:rgba(91,180,230,.26);--c-rush:rgba(233,176,74,.07);--aws-ext:#7d8a98}
  *{box-sizing:border-box}
  html{scroll-behavior:smooth;scroll-padding-top:64px}
  body{margin:0;font-family:Inter,system-ui,"Segoe UI",Roboto,Arial,sans-serif;font-size:14px;background:var(--bg);color:var(--ink);line-height:1.45;transition:background .2s,color .2s}
  a{color:var(--accent2)}
  .wrap{max-width:1180px;margin:0 auto;padding:0 20px}
  svg.i{width:16px;height:16px;fill:none;stroke:currentColor;stroke-width:1.9;stroke-linecap:round;stroke-linejoin:round;vertical-align:-3px;flex:none}

  /* top bar */
  .topbar{position:sticky;top:0;z-index:20;background:var(--top);backdrop-filter:blur(8px);border-bottom:1px solid var(--line)}
  .topbar .wrap{display:flex;align-items:center;gap:18px;height:54px}
  .logo{display:flex;align-items:center;gap:9px;color:var(--ink);text-decoration:none;white-space:nowrap}
  .mark{width:30px;height:30px;border-radius:8px;display:grid;place-items:center;color:#fff;background:linear-gradient(135deg,#0b5e8e,#1f9254)}
  .mark svg.i{width:18px;height:18px}
  .logo b{font-size:16px;letter-spacing:.01em} .logo small{display:block;font-size:11px;color:var(--muted);font-weight:500;margin-top:-2px}
  nav{display:flex;gap:2px;flex:1;margin-left:6px;overflow-x:auto}
  nav a{color:var(--muted);text-decoration:none;font-size:13px;font-weight:600;padding:6px 10px;border-radius:7px;white-space:nowrap}
  nav a:hover{background:var(--card2);color:var(--ink)}
  .live{display:flex;align-items:center;gap:7px;font-size:12px;color:var(--muted);white-space:nowrap}
  .dot{width:8px;height:8px;border-radius:50%;background:var(--good);box-shadow:0 0 0 3px var(--goodbg)}
  .dot.stale{background:var(--mod);box-shadow:0 0 0 3px var(--modbg)} .dot.down{background:var(--high);box-shadow:0 0 0 3px var(--highbg)}
  .iconbtn{border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:8px;width:34px;height:32px;display:grid;place-items:center;cursor:pointer}

  main{padding:18px 0 32px}
  .grid{display:grid;grid-template-columns:repeat(12,1fr);gap:14px}
  .s3{grid-column:span 3}.s4{grid-column:span 4}.s6{grid-column:span 6}.s8{grid-column:span 8}.s12{grid-column:span 12}
  .card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px;box-shadow:var(--shadow)}
  section{margin-top:22px}
  .h{display:flex;align-items:center;gap:8px;font-size:15px;font-weight:700;margin:0 0 2px}
  .h svg.i{color:var(--accent2)}
  .lead{margin:0 0 12px;color:var(--muted);font-size:13px}
  .label{display:flex;align-items:center;gap:6px;font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.07em;font-weight:700}
  .big{font-size:28px;font-weight:750;margin:6px 0 2px;font-variant-numeric:tabular-nums}
  .unit{font-size:13px;font-weight:500;color:var(--muted)}
  .sub{font-size:12.5px;color:var(--muted)}

  /* info tips */
  .tip{position:relative;display:inline-grid;place-items:center;width:15px;height:15px;border-radius:50%;border:1px solid var(--muted);
       color:var(--muted);font-size:10px;font-weight:700;font-style:normal;text-transform:none;letter-spacing:0;cursor:help}
  .tip:hover::after{content:attr(data-tip);position:absolute;left:50%;bottom:22px;transform:translateX(-50%);width:240px;padding:9px 11px;border-radius:8px;
       background:var(--ink);color:var(--card);font-size:12px;font-weight:500;line-height:1.4;text-align:left;z-index:30;box-shadow:0 4px 14px rgba(0,0,0,.2)}

  /* hero */
  .hero{display:grid;grid-template-columns:auto 1fr minmax(260px,38%);gap:18px;align-items:center;border-left:6px solid var(--none)}
  .hero.good{border-left-color:var(--good)} .hero.mod{border-left-color:var(--mod)} .hero.high{border-left-color:var(--high)}
  .badge{font-weight:750;font-size:13px;padding:5px 12px;border-radius:999px;background:var(--nonebg);color:var(--none);white-space:nowrap}
  .badge.good{background:var(--goodbg);color:var(--good)} .badge.mod{background:var(--modbg);color:var(--mod)} .badge.high{background:var(--highbg);color:var(--high)}
  .hero h1{margin:0 0 3px;font-size:19px} .hero p{margin:0;color:var(--muted);font-size:13.5px}
  .scale{position:relative;padding:20px 0 18px}
  .track{display:flex;height:8px;border-radius:999px;overflow:hidden}
  .z{height:100%} .z.good{background:var(--good);opacity:.7} .z.mod{background:var(--mod);opacity:.7} .z.high{background:var(--high);opacity:.7}
  .pointer{position:absolute;top:13px;width:3px;height:22px;border-radius:2px;background:var(--ink);transform:translateX(-50%);transition:left .5s}
  .pointer::after{content:attr(data-v);position:absolute;top:-17px;left:50%;transform:translateX(-50%);font-size:11px;font-weight:800;white-space:nowrap}
  .tick{position:absolute;bottom:0;transform:translateX(-50%);font-size:10.5px;color:var(--muted);white-space:nowrap}
  .warnbar{display:none;margin-top:12px;background:var(--modbg);color:var(--mod);border:1px solid var(--mod);border-radius:10px;padding:9px 13px;font-size:13px;font-weight:600}

  .ringrow{display:flex;align-items:center;gap:12px;margin-top:6px}
  .ring{--p:0;--c:var(--none);width:52px;height:52px;border-radius:50%;flex:none;display:grid;place-items:center;
        background:conic-gradient(var(--c) calc(var(--p)*1%),var(--line) 0)}
  .ring span{width:40px;height:40px;border-radius:50%;background:var(--card);display:grid;place-items:center;font-weight:800;font-size:13px}
  .word{font-size:18px;font-weight:750}

  /* chart */
  .charthead{display:flex;justify-content:space-between;align-items:flex-start;gap:10px;flex-wrap:wrap}
  .seg{display:inline-flex;background:var(--card2);border:1px solid var(--line);border-radius:8px;padding:2px}
  .seg button{border:0;background:transparent;color:var(--muted);font-weight:650;font-size:12px;padding:5px 11px;border-radius:6px;cursor:pointer}
  .seg button.on{background:var(--card);color:var(--ink);box-shadow:0 1px 2px rgba(0,0,0,.12)}
  .legend{display:flex;flex-wrap:wrap;gap:14px;font-size:12px;color:var(--muted);margin:8px 0}
  .key{display:inline-block;width:20px;height:0;border-top:3px solid;vertical-align:middle;margin-right:5px}
  .keybox{display:inline-block;width:12px;height:9px;vertical-align:middle;margin-right:5px;border-radius:2px}
  .insight{margin-top:10px;font-size:13px;color:var(--ink)}
  .road{padding:9px 0;border-bottom:1px solid var(--line)} .road:last-child{border-bottom:0}
  .road .row{display:flex;justify-content:space-between;align-items:baseline;gap:8px}
  .road .n{font-weight:750;font-variant-numeric:tabular-nums}
  .bar{height:6px;background:var(--line);border-radius:999px;overflow:hidden;margin:6px 0 2px}
  .bar>span{display:block;height:100%;background:var(--accent2);border-radius:999px;transition:width .5s}

  /* uptime strip */
  .strip{display:grid;grid-template-columns:repeat(24,1fr);gap:3px;margin:10px 0 6px}
  .strip i{height:26px;border-radius:3px;background:var(--line)}
  .strip i.ok{background:var(--good)} .strip i.part{background:var(--mod)} .strip i.wait{background:repeating-linear-gradient(45deg,var(--line) 0 4px,var(--card2) 4px 8px)}
  .striplab{display:flex;justify-content:space-between;font-size:11px;color:var(--muted)}
  .keys{display:flex;flex-wrap:wrap;gap:12px;font-size:11.5px;color:var(--muted);margin-top:8px}
  .keys i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
  .stat{font-size:22px;font-weight:750}

  /* data quality */
  .dq{display:flex;gap:12px;padding:10px 0;border-bottom:1px solid var(--line)} .dq:last-of-type{border-bottom:0}
  .dq .ic{width:34px;height:34px;border-radius:8px;display:grid;place-items:center;flex:none;background:var(--card2);color:var(--accent2);border:1px solid var(--line)}
  .dq .n{font-size:20px;font-weight:750;margin-left:auto;font-variant-numeric:tabular-nums}
  .pill{font-size:11px;font-weight:700;padding:3px 9px;border-radius:999px;background:var(--goodbg);color:var(--good)}

  /* architecture */
  .arch{width:100%;height:auto;display:block}
  .arch .tile{fill:var(--card);stroke:var(--line);stroke-width:1.2}
  .arch .ext .tile{stroke-dasharray:4 3}
  .arch .group{fill:none;stroke:var(--muted);stroke-width:1;stroke-dasharray:5 4;opacity:.6}
  .arch .t1{font:700 13px Inter,system-ui,sans-serif;fill:var(--ink)} .arch .t2{font:500 11px Inter,system-ui,sans-serif;fill:var(--muted)}
  .arch .gl{font:700 11px Inter,system-ui,sans-serif;fill:var(--muted);letter-spacing:.06em}
  .arch .glyph{fill:none;stroke:#fff;stroke-width:1.9;stroke-linecap:round;stroke-linejoin:round}
  .arch .wire{fill:none;stroke:var(--accent2);stroke-width:1.8;opacity:.75}
  .arch .wire.sec{stroke:var(--aws-sec);stroke-dasharray:4 4}
  .arch .node{cursor:help} .arch .node:hover .tile{stroke:var(--accent2);stroke-width:2}
  .arch .sd{fill:var(--none)} .arch .sd.ok{fill:var(--good)} .arch .sd.warn{fill:var(--mod)} .arch .sd.bad{fill:var(--high)}
  #archTip{position:fixed;display:none;max-width:260px;padding:9px 11px;border-radius:8px;background:var(--ink);color:var(--card);font-size:12px;line-height:1.4;pointer-events:none;z-index:40;box-shadow:0 4px 14px rgba(0,0,0,.2)}
  .archfoot{display:flex;flex-wrap:wrap;gap:16px;margin-top:8px;font-size:12px;color:var(--muted)}
  .archfoot b{color:var(--ink)}
  .sdk{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:5px}

  /* accuracy */
  .rowb{display:grid;grid-template-columns:110px 1fr 46px;align-items:center;gap:10px;margin:9px 0}
  .boxes{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:12px}
  table.boxed{border:1px solid var(--line);border-radius:10px;border-collapse:separate;border-spacing:0;overflow:hidden;margin-top:12px}
  table.boxed th,table.boxed td{border-bottom:1px solid var(--line);padding:9px 12px;font-size:13px}
  table.boxed th+th,table.boxed td+td{border-left:1px solid var(--line)}
  table.boxed tr:last-child td{border-bottom:0}
  table.boxed th{background:var(--card2);color:var(--ink);font-size:12.5px;text-transform:none;letter-spacing:0;text-align:center}
  table.boxed td.v{font-weight:800;font-variant-numeric:tabular-nums} table.boxed td.v.good{color:var(--good)} table.boxed td.v.bad{color:var(--high)}
  .box{background:var(--card2);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
  .box .l{font-size:10.5px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);font-weight:700}
  .box .v{font-size:22px;font-weight:800;margin-top:3px;font-variant-numeric:tabular-nums}
  .box .v.good{color:var(--good)} .box .v.bad{color:var(--high)}
  .tabs{display:flex;gap:6px;margin-top:12px;flex-wrap:wrap}
  .tab{border:1px solid var(--line);background:var(--card2);color:var(--ink);font-weight:700;font-size:12.5px;padding:6px 16px;border-radius:8px;cursor:pointer}
  .tab:hover{border-color:var(--brand)} .tab.on{background:var(--brand);color:#111418;border-color:var(--brand)}
  .panel{margin-top:8px} .kv td:first-child{color:var(--muted);width:38%}
  @media (max-width:600px){.boxes{grid-template-columns:1fr 1fr}}
  .track2{height:12px;background:var(--line);border-radius:999px;overflow:hidden}
  .fill{height:100%;border-radius:999px;transition:width .5s}
  .verdict{margin-top:10px;padding:9px 12px;border-radius:9px;font-size:13px;font-weight:600}
  .verdict.good{background:var(--goodbg);color:var(--good)} .verdict.mod{background:var(--modbg);color:var(--mod)}

  details summary{cursor:pointer;font-weight:700;font-size:15px;list-style:none;display:flex;align-items:center;gap:8px}
  details summary::-webkit-details-marker{display:none}
  details summary .chev{margin-left:auto;transition:transform .2s} details[open] summary .chev{transform:rotate(90deg)}
  table{width:100%;border-collapse:collapse;margin-top:10px}
  th,td{padding:7px 9px;text-align:left;border-bottom:1px solid var(--line);font-size:12.5px}
  th{color:var(--muted);font-size:10.5px;text-transform:uppercase;letter-spacing:.06em}
  code{background:var(--card2);border:1px solid var(--line);padding:1px 5px;border-radius:4px;font-size:11.5px}
  footer{margin-top:22px;text-align:center;font-size:12px;color:var(--muted)}

  @media (max-width:980px){.s3,.s4,.s6,.s8{grid-column:span 6} .s8{grid-column:span 12}.s4.side{grid-column:span 12} nav{display:none}
    .hero{grid-template-columns:auto 1fr}.hero .scale{grid-column:span 2}}
  @media (max-width:600px){.s3,.s4,.s6{grid-column:span 12}.hero{grid-template-columns:1fr}.hero .scale{grid-column:auto}.live span{display:none}}
</style>
<style>
  /* Brand theme: signal yellow and near-black (road-sign colours). Status colours stay green / amber / red. */
  :root{--bg:#f3f3ef;--card:#ffffff;--card2:#f6f6f2;--ink:#111418;--muted:#5a5f66;--line:#e2e2dc;--grid:#ededE8;
        --accent:#111418;--accent2:#b88700;--shadow:0 1px 2px rgba(17,20,24,.06);
        --c-measured:#111418;--c-fill:rgba(17,20,24,.07);--c-est:#0f9d8f;--c-guide:#d23b3b;--c-bars:rgba(110,114,120,.26);--c-rush:rgba(255,194,14,.16);
        --brand:#FFC20E;--topbg:#111418;--topink:#f2f2ee;--topmuted:#a7aab0}
  [data-theme="dark"]{--bg:#0b0c0e;--card:#15171a;--card2:#1c1f23;--ink:#f2f2ee;--muted:#a3a6ab;--line:#2a2d32;--grid:#202328;
        --accent:#FFC20E;--accent2:#FFC20E;--shadow:0 1px 2px rgba(0,0,0,.4);
        --c-measured:#f2f2ee;--c-fill:rgba(242,242,238,.07);--c-est:#2dd4bf;--c-guide:#ff6b6b;--c-bars:rgba(163,166,171,.26);--c-rush:rgba(255,194,14,.10);
        --brand:#FFC20E;--topbg:#0b0c0e;--topink:#f2f2ee;--topmuted:#a3a6ab}
  .topbar{background:var(--topbg);border-bottom:2px solid var(--brand)}
  .logo,.logo b{color:var(--topink)} .logo small{color:var(--topmuted)}
  .mark{background:var(--brand);color:#111418}
  nav a{color:var(--topmuted)} nav a:hover{background:rgba(255,194,14,.14);color:var(--brand)}
  .live{color:var(--topmuted)} .live b{color:var(--topink)}
  .iconbtn{background:transparent;border-color:rgba(255,255,255,.25);color:var(--brand)}
  .h svg.i, details summary svg.i{color:var(--accent2)}
  .seg button.on{background:var(--brand);color:#111418}
  .bar>span{background:var(--brand)}
  .pill{background:rgba(255,194,14,.18);color:var(--ink)}
  .dq .ic{color:var(--accent2)}
  .arch .wire{stroke:var(--accent2)} #ah path{fill:var(--accent2)}
  .hero{border-left-width:6px}
  a{color:var(--accent2)}
</style>
</head>
<body>
<!-- line icons (inline SVG, stroke = text colour) -->
<svg width="0" height="0" style="position:absolute" aria-hidden="true">
  <symbol id="i-wind" viewBox="0 0 24 24"><path d="M3 8h10a3 3 0 1 0-3-3"/><path d="M3 12h15a3 3 0 1 1-3 3"/><path d="M3 16h6"/></symbol>
  <symbol id="i-sun" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></symbol>
  <symbol id="i-moon" viewBox="0 0 24 24"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></symbol>
  <symbol id="i-chart" viewBox="0 0 24 24"><path d="M3 3v18h18"/><path d="M7 15l4-4 3 3 5-6"/></symbol>
  <symbol id="i-road" viewBox="0 0 24 24"><path d="M5 20L9 4M19 20L15 4M12 5v2M12 11v2M12 17v2"/></symbol>
  <symbol id="i-pulse" viewBox="0 0 24 24"><path d="M3 12h4l3-7 4 14 3-7h4"/></symbol>
  <symbol id="i-shield" viewBox="0 0 24 24"><path d="M12 3l8 3v6c0 4.6-3.4 8.1-8 9-4.6-.9-8-4.4-8-9V6z"/><path d="M9 12l2 2 4-4"/></symbol>
  <symbol id="i-flow" viewBox="0 0 24 24"><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/><path d="M10 6.5h4a3 3 0 0 1 3 3V14"/></symbol>
  <symbol id="i-target" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/></symbol>
  <symbol id="i-code" viewBox="0 0 24 24"><path d="M8 7l-5 5 5 5M16 7l5 5-5 5"/></symbol>
  <symbol id="i-flag" viewBox="0 0 24 24"><path d="M5 21V4M5 4h11l-2 4 2 4H5"/></symbol>
  <symbol id="i-filter" viewBox="0 0 24 24"><path d="M4 5h16l-6 7v6l-4 2v-8z"/></symbol>
  <symbol id="i-chev" viewBox="0 0 24 24"><path d="M9 6l6 6-6 6"/></symbol>
</svg>

<div class="topbar"><div class="wrap">
  <a class="logo" href="#now"><span class="mark"><svg class="i"><use href="#i-wind"/></svg></span>
    <span><b>AirBreda</b><small>Traffic &amp; air quality at the A27</small></span></a>
  <nav><a href="#now">Now</a><a href="#trends">Trends</a><a href="#pipeline">Data</a><a href="#architecture">Architecture</a><a href="#accuracy">Accuracy</a><a href="#engineers">Overview</a><a href="/findings" style="color:var(--brand)">Findings →</a></nav>
  <div class="live"><span class="dot" id="dot"></span><span id="liveText">Connecting…</span></div>
  <button class="iconbtn" id="themeBtn" type="button" aria-label="Switch light or dark theme" title="Switch theme"><svg class="i"><use href="#i-moon"/></svg></button>
</div></div>

<main class="wrap">
  <!-- NOW -->
  <div id="now" class="card hero">
    <span class="badge" id="badge">…</span>
    <div><h1 id="headline">Loading the latest reading…</h1><p id="heroText"></p></div>
    <div class="scale">
      <div class="track"><div class="z good" id="zGood"></div><div class="z mod" id="zMod"></div><div class="z high" id="zHigh"></div></div>
      <div class="pointer" id="pointer" data-v="" style="left:0"></div>
      <div class="tick" style="left:0;transform:none">0</div>
      <div class="tick" id="tickGuide">WHO 25</div>
      <div class="tick" id="tickMax" style="right:0;left:auto;transform:none">50 µg/m³</div>
    </div>
  </div>
  <div class="warnbar" id="warnbar"></div>

  <div class="grid" style="margin-top:14px">
    <div class="card s3"><div class="label">Measured NO₂ <i class="tip" data-tip="Nitrogen dioxide, a gas mostly from car and truck exhaust. Measured every hour by the national air-quality station on Tilburgseweg.">i</i></div>
      <div class="big" id="actual">–</div><div class="sub" id="actualSub"></div></div>
    <div class="card s3"><div class="label">Estimated from traffic <i class="tip" data-tip="What our model expects NO₂ to be, based only on how much traffic passes. The gap with the measurement shows what traffic alone cannot explain.">i</i></div>
      <div class="big" id="pred">–</div><div class="sub" id="predSub"></div></div>
    <div class="card s3"><div class="label">Chance to exceed <i class="tip" data-tip="How likely NO₂ is to go above the WHO guideline of 25 µg/m³ (micrograms per cubic metre of air), based on the traffic estimate.">i</i></div>
      <div class="ringrow"><div class="ring" id="ring"><span id="riskPct">–</span></div>
        <div><div class="word" id="riskWord">–</div><div class="sub" id="riskSub"></div></div></div></div>
    <div class="card s3"><div class="label">Vehicles per hour <i class="tip" data-tip="All vehicles counted by the four road sensors at the interchange: both directions of the A27 plus the on- and off-ramp.">i</i></div>
      <div class="big" id="total">–</div><div class="sub" id="totalSub"></div></div>
  </div>

  <!-- TRENDS -->
  <section id="trends" class="grid">
    <div class="card s8">
      <div class="charthead">
        <div><div class="h"><svg class="i"><use href="#i-chart"/></svg>Does traffic drive pollution?</div>
          <p class="lead" style="margin:0">Bars show vehicles, lines show NO₂. Shaded bands are rush hours.</p></div>
        <div class="seg" id="rangeSeg"><button type="button" data-h="24" class="on">24 h</button><button type="button" data-h="48">48 h</button><button type="button" data-h="168">7 days</button></div>
      </div>
      <div class="legend">
        <span><span class="key" style="border-color:var(--c-measured)"></span>Measured NO₂</span>
        <span><span class="key" style="border-color:var(--c-est);border-top-style:dashed"></span>Estimated from traffic</span>
        <span><span class="key" style="border-color:var(--c-guide);border-top-style:dotted"></span>WHO guideline</span>
        <span><span class="keybox" style="background:var(--c-bars)"></span>Vehicles per hour</span>
        <span><span class="keybox" style="background:var(--c-rush);border:1px solid var(--mod)"></span>Rush hour</span>
      </div>
      <div style="position:relative;height:300px"><canvas id="chart" aria-label="Measured and estimated NO2 with traffic over time"></canvas></div>
      <div class="insight" id="insight">Loading…</div>
    </div>
    <div class="card s4 side">
      <div class="h"><svg class="i"><use href="#i-road"/></svg>The four roads</div>
      <p class="lead">Vehicles per hour at each sensor. One air-quality station covers all four.</p>
      <div id="roads"></div>
    </div>
  </section>

  <!-- DATA PIPELINE: uptime + quality -->
  <section id="pipeline" class="grid">
    <div class="card s6">
      <div class="h"><svg class="i"><use href="#i-pulse"/></svg>Data collection, last 24 hours
        <i class="tip" data-tip="Each block is one hour. Traffic cannot be downloaded later, so a missed hour is lost for good. Target (service level objective): 99.5% of hours.">i</i></div>
      <p class="lead">Did every hour arrive? One block per hour, newest on the right.</p>
      <div style="display:flex;align-items:baseline;gap:10px"><span class="stat" id="upStat">–</span><span class="sub" id="upText"></span></div>
      <div class="strip" id="strip"></div>
      <div class="striplab"><span id="stripFrom"></span><span>now</span></div>
      <div class="keys"><span><i style="background:var(--good)"></i>Complete</span><span><i style="background:var(--mod)"></i>One source only</span>
        <span><i style="background:var(--line)"></i>Missing</span><span><i style="background:repeating-linear-gradient(45deg,var(--line) 0 3px,var(--card2) 3px 6px)"></i>Not published yet</span></div>
    </div>
    <div class="card s6">
      <div style="display:flex;align-items:center;gap:8px"><div class="h"><svg class="i"><use href="#i-shield"/></svg>Data quality checks</div><span class="pill" style="margin-left:auto">Active</span></div>
      <p class="lead">Every reading is checked before it is stored. Last 24 hours:</p>
      <div class="dq"><div class="ic"><svg class="i"><use href="#i-flag"/></svg></div>
        <div><b>Air-quality readings flagged</b><div class="sub">Empty or stuck values are kept but marked, so gaps stay visible.</div></div>
        <div class="n" id="dqNo2">–</div></div>
      <div class="dq"><div class="ic"><svg class="i"><use href="#i-filter"/></svg></div>
        <div><b>Traffic values left out</b><div class="sub">Lanes reporting −1 (no vehicle) are kept out of the totals.</div></div>
        <div class="n" id="dqNdw">–</div></div>
      <div class="sub" id="dqFoot" style="margin-top:6px"></div>
    </div>
  </section>

  <!-- ARCHITECTURE -->
  <section id="architecture">
    <div class="card">
      <div class="h"><svg class="i"><use href="#i-flow"/></svg>System architecture, live</div>
      <p class="lead">How the data travels every hour. Status dots show whether each part is working now; hover a part for a short explanation.</p>
      <svg class="arch" viewBox="0 0 1080 250" role="img" aria-label="AirBreda architecture on AWS">
        <defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill="var(--accent2)"/></marker></defs>
        <rect class="group" x="222" y="8" width="852" height="236" rx="14"/>
        <text class="gl" x="238" y="28">AWS · EU-WEST-1 (IRELAND)</text>

        <path class="wire" d="M190 82 C220 82 220 124 248 124" marker-end="url(#ah)"/>
        <path class="wire" d="M190 182 C220 182 220 140 248 140" marker-end="url(#ah)"/>
        <path class="wire" d="M430 132 L458 132" marker-end="url(#ah)"/>
        <path class="wire" d="M640 124 C655 124 655 77 668 77" marker-end="url(#ah)"/>
        <path class="wire" d="M640 140 C655 140 655 192 668 192" marker-end="url(#ah)"/>
        <path class="wire" d="M850 77 C866 77 866 124 878 124" marker-end="url(#ah)"/>
        <path class="wire" d="M850 192 C866 192 866 140 878 140" marker-end="url(#ah)"/>
        <path class="wire sec" d="M430 210 C560 210 560 214 668 214"/>
        <path class="wire sec" d="M1000 186 L1000 164"/>

        <g class="node ext" transform="translate(10,50)" data-tip="Luchtmeetnet (RIVM): the national air-quality network. Station NL10240 on Tilburgseweg publishes an hourly NO₂ average, about 30 minutes after each hour.">
          <rect class="tile" width="180" height="64" rx="10"/><rect x="10" y="12" width="40" height="40" rx="8" fill="var(--aws-ext)"/>
          <g class="glyph" transform="translate(18,20)"><circle cx="12" cy="12" r="9"/><ellipse cx="12" cy="12" rx="4" ry="9"/><path d="M3 12h18"/></g>
          <text class="t1" x="60" y="30">Luchtmeetnet</text><text class="t2" x="60" y="47">NO₂ · hourly API</text></g>
        <g class="node ext" transform="translate(10,150)" data-tip="NDW: the national road-traffic data portal. A live national feed, refreshed every minute; we pick out the four A27 sensors. Missed hours cannot be downloaded later.">
          <rect class="tile" width="180" height="64" rx="10"/><rect x="10" y="12" width="40" height="40" rx="8" fill="var(--aws-ext)"/>
          <g class="glyph" transform="translate(18,20)"><path d="M5 20L9 4M19 20L15 4M12 5v2M12 11v2M12 17v2"/></g>
          <text class="t1" x="60" y="30">NDW traffic</text><text class="t2" x="60" y="47">4 A27 sensors · live</text></g>

        <g class="node" transform="translate(250,100)" data-tip="Amazon EC2: one small cloud server (t3.micro). A scheduler (cron) starts two Docker jobs every hour: air quality at :00, traffic at :10.">
          <rect class="tile" width="180" height="64" rx="10"/><rect x="10" y="12" width="40" height="40" rx="8" fill="var(--aws-compute)"/>
          <g class="glyph" transform="translate(18,20)"><rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/></g>
          <text class="t1" x="60" y="30">EC2 · cron</text><text class="t2" x="60" y="47">hourly jobs :00 / :10</text>
          <circle class="sd" id="sdEc2" cx="168" cy="12" r="5"/></g>
        <g class="node" transform="translate(250,184)" data-tip="IAM role: the server's cloud identity. No passwords or keys are stored on it. It may only add and read files in our own bucket; everything else is denied.">
          <rect class="tile" width="180" height="52" rx="10"/><rect x="10" y="8" width="36" height="36" rx="8" fill="var(--aws-sec)"/>
          <g class="glyph" transform="translate(16,14)"><path d="M12 3l8 3v6c0 4.6-3.4 8.1-8 9-4.6-.9-8-4.4-8-9V6z"/></g>
          <text class="t1" x="56" y="24">IAM role</text><text class="t2" x="56" y="40">Put / Get own bucket only</text></g>

        <g class="node" transform="translate(460,100)" data-tip="Data-quality checks inside each job: empty or stuck NO₂ values are kept but flagged; traffic lanes reporting −1 are left out of the database.">
          <rect class="tile" width="180" height="64" rx="10"/><rect x="10" y="12" width="40" height="40" rx="8" fill="var(--aws-compute)"/>
          <g class="glyph" transform="translate(18,20)"><path d="M4 5h16l-6 7v6l-4 2v-8z"/></g>
          <text class="t1" x="60" y="30">Quality checks</text><text class="t2" x="60" y="47">flag NO₂ · drop −1</text></g>

        <g class="node" transform="translate(670,45)" data-tip="Amazon RDS (PostgreSQL): the database with clean hourly readings. Writing the same reading twice is harmless. A firewall rule lets in only the server and the developer.">
          <rect class="tile" width="180" height="64" rx="10"/><rect x="10" y="12" width="40" height="40" rx="8" fill="var(--aws-db)"/>
          <g class="glyph" transform="translate(18,20)"><ellipse cx="12" cy="6" rx="7" ry="3"/><path d="M5 6v12c0 1.7 3.1 3 7 3s7-1.3 7-3V6M5 12c0 1.7 3.1 3 7 3s7-1.3 7-3"/></g>
          <text class="t1" x="60" y="30">RDS PostgreSQL</text><text class="t2" x="60" y="47">hourly readings</text>
          <circle class="sd" id="sdRds" cx="168" cy="12" r="5"/></g>
        <g class="node" transform="translate(670,160)" data-tip="Amazon S3: one file per road sensor per hour. Traffic cannot be downloaded again later, so this is the safe copy the model is retrained from.">
          <rect class="tile" width="180" height="64" rx="10"/><rect x="10" y="12" width="40" height="40" rx="8" fill="var(--aws-storage)"/>
          <g class="glyph" transform="translate(18,20)"><path d="M4 7l2 13h12l2-13"/><ellipse cx="12" cy="7" rx="8" ry="2.5"/></g>
          <text class="t1" x="60" y="30">S3 bucket</text><text class="t2" x="60" y="47">raw traffic files</text>
          <circle class="sd" id="sdS3" cx="168" cy="12" r="5"/></g>

        <g class="node" transform="translate(880,100)" data-tip="This dashboard: a FastAPI app in a third container on the same server, restarted automatically. The trained model file is built into it. The page is a client of its own API (/site/hrl …).">
          <rect class="tile" width="180" height="64" rx="10"/><rect x="10" y="12" width="40" height="40" rx="8" fill="var(--aws-compute)"/>
          <g class="glyph" transform="translate(18,20)"><path d="M5 20V11M10 20V5M15 20V13M20 20V8"/></g>
          <text class="t1" x="60" y="30">Dashboard + model</text><text class="t2" x="60" y="47">FastAPI · port 8000</text>
          <circle class="sd ok" id="sdDash" cx="168" cy="12" r="5"/></g>
        <g class="node" transform="translate(910,186)" data-tip="Security groups (firewalls): the dashboard port is public, SSH only from the developer's address, and the database only from the server.">
          <rect class="tile" width="150" height="46" rx="10"/><rect x="8" y="7" width="32" height="32" rx="7" fill="var(--aws-sec)"/>
          <g class="glyph" transform="translate(12,11)"><rect x="4" y="10" width="16" height="11" rx="2"/><path d="M8 10V7a4 4 0 0 1 8 0v3"/></g>
          <text class="t1" x="48" y="21">Firewall</text><text class="t2" x="48" y="36">security groups</text></g>
      </svg>
      <div class="archfoot">
        <span><span class="sdk" style="background:var(--good)"></span>working, data fresh</span>
        <span><span class="sdk" style="background:var(--mod)"></span>delayed</span>
        <span id="archLast"></span>
      </div>
    </div>
  </section>

  <!-- ACCURACY + ENGINEERS -->
  <section class="grid">
    <div class="card s6" id="accuracy">
      <div class="h"><svg class="i"><use href="#i-target"/></svg>Estimate
        <i class="tip" data-tip="Average error in µg/m³ on hours the model did not see during training. The baseline always predicts the average; a useful model must do better.">i</i></div>
      <table class="boxed"><thead><tr><th>Estimate</th><th>Average error (µg/m³)</th></tr></thead><tbody id="scoreBody"></tbody></table>
      <p class="sub" id="scoreLine" style="margin:10px 0 0">Loading…</p>
    </div>
    <div class="card s6" id="engineers">
      <div class="h"><svg class="i"><use href="#i-code"/></svg>System overview</div>
      <div class="tabs" role="tablist">
        <button type="button" class="tab" data-panel="pPipeline" aria-expanded="false">Pipeline</button>
        <button type="button" class="tab" data-panel="pApi" aria-expanded="false">API</button>
        <button type="button" class="tab" data-panel="pModel" aria-expanded="false">Model</button>
      </div>
      <div class="panel" id="pPipeline" hidden>
        <table><thead><tr><th>Source</th><th>Latest data</th><th>Bad values (24 h)</th></tr></thead>
          <tbody id="health"><tr><td colspan="3">Loading…</td></tr></tbody></table>
        <p class="sub">Bad values: NO₂ empty or stuck (kept, flagged) · traffic lanes reporting −1 (left out). Served from <code id="env">…</code>.</p>
      </div>
      <div class="panel" id="pApi" hidden>
        <table><thead><tr><th>Endpoint</th><th>Returns</th></tr></thead><tbody>
          <tr><td><a href="/site/hrl">/site/hrl</a> · <a href="/site/hrr">hrr</a> · <a href="/site/vwd">vwd</a> · <a href="/site/vwa">vwa</a></td><td>NO₂, traffic, risk, timestamp per road</td></tr>
          <tr><td><a href="/health">/health</a></td><td>freshness and bad values per source</td></tr>
          <tr><td><a href="/history">/history</a></td><td>hourly data (24 h, 48 h, 7 days)</td></tr>
          <tr><td><a href="/model">/model</a></td><td>the model card</td></tr>
          <tr><td><a href="/findings.json">/findings.json</a></td><td>weather experiment results</td></tr>
        </tbody></table>
        <table><thead><tr><th>Road</th><th>Site</th><th>Veh/h</th><th>Estimate</th><th>Risk</th></tr></thead>
          <tbody id="siteRows"></tbody></table>
      </div>
      <div class="panel" id="pModel" hidden>
        <table class="kv"><tbody id="modelTech"><tr><td colspan="2">Loading…</td></tr></tbody></table>
      </div>
    </div>
  </section>

  <footer id="footer">Sources: RIVM Luchtmeetnet (station NL10240, Breda-Tilburgseweg) · NDW open traffic data</footer>
</main>
<div id="archTip"></div>

<script>
const ROADS = {
  hrl: {name: "A27 main road", dir: "direction 1"},
  hrr: {name: "A27 main road", dir: "direction 2"},
  vwd: {name: "On-ramp", dir: "leaving Breda"},
  vwa: {name: "Off-ramp", dir: "entering Breda"}};
const RUSH = [7, 8, 16, 17, 18];                  // local hours shaded as rush hour
const STALE_MIN = {no2: 180, traffic: 120};
const $ = id => document.getElementById(id);
const num = (v, d=1) => (v === null || v === undefined) ? "–" : Number(v).toFixed(d);
const int = v => (v === null || v === undefined) ? "–" : Math.round(v).toLocaleString("en-GB");
const UNIT = '<span class="unit">µg/m³</span>';
const minutesAgo = iso => iso ? Math.round((Date.now() - new Date(iso)) / 60000) : null;
const ago = iso => { const m = minutesAgo(iso); if (m === null) return "unknown";
  return m < 60 ? `${m} min ago` : `${Math.floor(m/60)} h ${m%60} min ago`; };
const TZ = {timeZone: "Europe/Amsterdam"};
const clock = d => d.toLocaleTimeString("en-GB", {...TZ, hour:"2-digit", minute:"2-digit"});
const local = iso => iso ? new Date(iso).toLocaleString("en-GB", {...TZ, weekday:"short", hour:"2-digit", minute:"2-digit"}) : "unknown";
const hourRange = iso => { if (!iso) return "unknown"; const a = new Date(iso); return `${clock(a)}–${clock(new Date(a.getTime() + 3600e3))}`; };
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const level = (v, t) => v === null || v === undefined ? {cls:"", word:"No reading"}
  : v <= 0.6 * t ? {cls:"good", word:"Good"} : v <= t ? {cls:"mod", word:"Moderate"} : {cls:"high", word:"Above guideline"};
const riskLevel = r => r < 0.33 ? {word:"Low", v:"--good"} : r < 0.66 ? {word:"Medium", v:"--mod"} : {word:"High", v:"--high"};

async function getJSON(url) { const r = await fetch(url); return r.ok ? r.json() : null; }

let chart = null, lastHist = null, range = 24, lastRisk = null;

// ---------- theme (light / dark), remembered in this browser
function themeIcon() {
  const dark = document.documentElement.getAttribute("data-theme") === "dark";
  $("themeBtn").innerHTML = `<svg class="i"><use href="#i-${dark ? "sun" : "moon"}"/></svg>`;
}
function setTheme(t) {
  document.documentElement.setAttribute("data-theme", t);
  try { localStorage.setItem("airbreda-theme", t); } catch (e) {}
  themeIcon();
  if (chart) { chart.destroy(); chart = null; if (lastHist) drawHistory(lastHist); }
  if (lastRisk !== null) paintRisk(lastRisk);
}

// ---------- chart
const rushBands = {id: "rushBands", beforeDatasetsDraw(c) {
  const hours = c.$localHours || [], x = c.scales.x, a = c.chartArea, ctx = c.ctx;
  if (!hours.length) return;
  const w = (a.right - a.left) / hours.length;
  ctx.save(); ctx.fillStyle = css("--c-rush");
  hours.forEach((h, i) => { if (RUSH.includes(h)) ctx.fillRect(x.getPixelForValue(i) - w / 2, a.top, w, a.bottom - a.top); });
  ctx.restore(); }};

function labelFor(r) {
  const d = new Date(r.hour_utc);
  return range === 24 ? clock(d) : d.toLocaleString("en-GB", {...TZ, weekday:"short", hour:"2-digit", minute:"2-digit"});
}
function drawHistory(hist) {
  lastHist = hist;
  const rows = hist.hours, t = hist.threshold_ug_m3, dense = rows.length > 48;
  const ink = css("--muted"), grid = css("--grid"), font = {size: 11.5, weight: "600"};
  const data = {
    labels: rows.map(labelFor),
    datasets: [
      {type: "line", label: "Measured NO₂", data: rows.map(r => r.no2_actual), borderColor: css("--c-measured"),
       backgroundColor: css("--c-fill"), fill: "origin", borderWidth: 3, pointRadius: dense ? 0 : 2.5, pointHoverRadius: 5,
       tension: 0.35, spanGaps: false, yAxisID: "y", order: 1},
      {type: "line", label: "Estimated from traffic", data: rows.map(r => r.no2_predicted), borderColor: css("--c-est"),
       backgroundColor: css("--c-est"), borderWidth: 2.5, borderDash: [7, 5], pointRadius: dense ? 0 : 2.5, tension: 0.35, yAxisID: "y", order: 2},
      {type: "line", label: "WHO guideline", data: rows.map(() => t), borderColor: css("--c-guide"), borderWidth: 1.6,
       borderDash: [3, 4], pointRadius: 0, yAxisID: "y", order: 3},
      {type: "bar", label: "Vehicles per hour", data: rows.map(r => r.total_intensity_veh_per_hr),
       backgroundColor: css("--c-bars"), borderRadius: 3, borderWidth: 0, yAxisID: "y2", order: 4, maxBarThickness: 26},
    ]};
  const options = {
    responsive: true, maintainAspectRatio: false, interaction: {mode: "index", intersect: false},
    scales: {
      y:  {position: "left", beginAtZero: true, suggestedMax: t * 1.6, grid: {color: grid}, ticks: {color: ink, font},
           title: {display: true, text: "NO₂ (µg/m³)", color: ink, font}},
      y2: {position: "right", beginAtZero: true, grid: {drawOnChartArea: false}, ticks: {color: ink, font},
           title: {display: true, text: "vehicles per hour", color: ink, font}},
      x:  {grid: {display: false}, ticks: {color: ink, font, autoSkip: true, maxTicksLimit: range === 24 ? 12 : 10, maxRotation: 0}}},
    plugins: {legend: {display: false},
      tooltip: {padding: 10, callbacks: {label: c => c.raw === null ? `${c.dataset.label}: no data`
        : c.dataset.yAxisID === "y2" ? `${c.dataset.label}: ${int(c.raw)}` : `${c.dataset.label}: ${num(c.raw)} µg/m³`}}}};
  if (typeof Chart === "undefined") { $("insight").textContent = "The chart library could not be loaded."; return; }
  if (chart) { chart.data = data; chart.options = options; } else { chart = new Chart($("chart"), {data, options, plugins: [rushBands]}); }
  chart.$localHours = rows.map(r => r.local_hour); chart.update();

  const withTraffic = rows.filter(r => r.total_intensity_veh_per_hr !== null);
  const withNo2 = rows.filter(r => r.no2_actual !== null);
  const parts = [];
  if (withTraffic.length) { const b = withTraffic.reduce((m, r) => r.total_intensity_veh_per_hr > m.total_intensity_veh_per_hr ? r : m);
    parts.push(`Busiest hour <b>${labelFor(b)}</b> (${int(b.total_intensity_veh_per_hr)} vehicles)`); }
  if (withNo2.length) { const p = withNo2.reduce((m, r) => r.no2_actual > m.no2_actual ? r : m);
    parts.push(`highest NO₂ <b>${labelFor(p)}</b> (${num(p.no2_actual)} µg/m³)`); }
  const d = hist.no2_24h_mean;
  if (d.mean_ug_m3 !== null) parts.push(`24-hour average <b>${num(d.mean_ug_m3)} µg/m³</b>, ${d.above_guideline ? "<b>above</b>" : "below"} the WHO daily guideline of ${t}`);
  const cover = withTraffic.length < rows.length * 0.8
    ? ` <span class="sub">· Traffic covers ${withTraffic.length} of ${rows.length} hours; collection started recently, so this view fills up over time.</span>` : "";
  $("insight").innerHTML = (parts.length ? parts.join(" · ") + "." : "No complete hours yet.") + cover;
}
async function loadHistory() {
  const hist = await (range === 24 ? getJSON("/history") : getJSON("/history?hours=" + range));
  if (hist) drawHistory(hist);
  return hist;
}

// ---------- feature 2: collection uptime, last 24 hours
function drawUptime(hist) {
  if (!hist) return;
  const rows = hist.hours.slice(-24), now = Date.now();
  let complete = 0, finished = 0;
  $("strip").innerHTML = rows.map(r => {
    const t = r.total_intensity_veh_per_hr !== null, n = r.no2_actual !== null;
    const end = new Date(r.hour_utc).getTime() + 3600e3, recent = now - end < 2 * 3600e3;
    let cls = "", what = "missing";
    if (t && n) { cls = "ok"; what = "complete"; }
    else if (recent && t) { cls = "wait"; what = "traffic in, NO₂ not published yet"; }
    else if (t || n) { cls = "part"; what = t ? "traffic only" : "air quality only"; }
    if (cls !== "wait") { finished++; if (cls === "ok") complete++; }
    return `<i class="${cls}" title="${labelFor(r)}: ${what}"></i>`; }).join("");
  const pct = finished ? Math.round(100 * complete / finished) : 0;
  $("upStat").textContent = `${pct}%`;
  $("upText").innerHTML = `${complete} of ${finished} finished hours complete · target 99.5%`;
  if (rows.length) $("stripFrom").textContent = clock(new Date(rows[0].hour_utc));
}

// ---------- feature 3: data-quality checks
function drawQuality(health) {
  if (!health) return;
  const n = h => h && h.bad_data_count !== null && h.bad_data_count !== undefined ? h.bad_data_count : "–";
  $("dqNo2").textContent = n(health.luchtmeetnet); $("dqNdw").textContent = n(health.ndw);
  $("dqFoot").textContent = `Latest air-quality data ${ago(health.luchtmeetnet && health.luchtmeetnet.last_successful_fetch)} · latest traffic upload ${ago(health.ndw && health.ndw.last_successful_fetch)}`;
}

// ---------- feature 1: live status on the architecture diagram
function setDot(id, state) { $(id).setAttribute("class", `sd ${state}`); }
function drawArchStatus(stale, health) {
  const airOk = !stale.includes("air quality"), trafficOk = !stale.includes("traffic");
  setDot("sdRds", airOk ? "ok" : "warn"); setDot("sdS3", trafficOk ? "ok" : "warn");
  setDot("sdEc2", airOk && trafficOk ? "ok" : "warn"); setDot("sdDash", "ok");
  if (health) $("archLast").innerHTML = `Last air-quality reading <b>${local(health.luchtmeetnet && health.luchtmeetnet.last_successful_fetch)}</b>
    · last traffic upload <b>${local(health.ndw && health.ndw.last_successful_fetch)}</b>`;
}
document.querySelectorAll(".arch .node").forEach(n => {
  n.addEventListener("mousemove", e => { const tip = $("archTip"); tip.textContent = n.dataset.tip; tip.style.display = "block";
    tip.style.left = Math.min(e.clientX + 14, window.innerWidth - 280) + "px"; tip.style.top = (e.clientY + 14) + "px"; });
  n.addEventListener("mouseleave", () => { $("archTip").style.display = "none"; });
});

// ---------- feature: accuracy scorecard
function drawScore(model, hist) {
  if (!model || !model.metrics) { $("scoreLine").textContent = "Model details unavailable."; return; }
  const ho = model.metrics.held_out, beats = model.metrics.beats_baseline, live = hist ? hist.live_error : null;
  const row = (label, value, cls = "") => `<tr><td>${label}</td><td class="v ${cls}">${value}</td></tr>`;
  $("scoreBody").innerHTML =
      row("<b>Our model</b> (traffic)", num(ho.mae), beats ? "good" : "bad")
    + row("<b>Baseline</b> (always the average)", num(ho.baseline_mae))
    + row("<b>Last 24 hours</b> (live)", live && live.hours_compared ? num(live.mae_ug_m3) : "–")
    + row("<b>Learned from</b>", `${model.training_rows} hours of own data`);
  $("scoreLine").innerHTML = (beats ? "Beats the baseline." : "Not better than the baseline yet: weather is the missing piece.")
    + ` Error in µg/m³ on unseen hours. <a href="/findings">See the findings →</a>`;
}

// System overview: one button opens its panel, another switches, the same one closes it.
document.querySelectorAll("#engineers .tab").forEach(btn => btn.addEventListener("click", () => {
  const open = !btn.classList.contains("on");
  document.querySelectorAll("#engineers .tab").forEach(b => { b.classList.remove("on"); b.setAttribute("aria-expanded", "false"); });
  document.querySelectorAll("#engineers .panel").forEach(p => { p.hidden = true; });
  if (open) { btn.classList.add("on"); btn.setAttribute("aria-expanded", "true"); $(btn.dataset.panel).hidden = false; }
}));

function paintRisk(r) {
  const R = riskLevel(r);
  $("riskPct").textContent = `${Math.round(r*100)}%`; $("riskWord").textContent = R.word;
  $("ring").style.setProperty("--p", Math.round(r*100)); $("ring").style.setProperty("--c", css(R.v));
}

// ---------- main refresh
async function refresh() {
  // The page is just another client of the API: one fetch per site, as specified.
  const responses = await Promise.all([
    fetch("/site/hrl"), fetch("/site/hrr"), fetch("/site/vwd"), fetch("/site/vwa")]);
  const sites = (await Promise.all(responses.map(r => r.ok ? r.json() : null))).filter(Boolean);
  const [health, model] = await Promise.all([getJSON("/health"), getJSON("/model")]);
  if (!sites.length) { $("dot").className = "dot down"; $("liveText").textContent = "Data service unreachable"; return; }

  const s = sites[0];                                   // NO2 and the estimate are shared by all four roads
  const t = s.threshold_ug_m3;
  const total = sites.reduce((sum, r) => sum + (r.intensity_veh_per_hr || 0), 0);

  // freshness
  const no2Age = minutesAgo(s.timestamp);
  const trafficAge = s.traffic_hour_utc ? minutesAgo(new Date(new Date(s.traffic_hour_utc).getTime() + 3600e3).toISOString()) : null;
  const stale = [];
  if (no2Age === null || no2Age > STALE_MIN.no2) stale.push("air quality");
  if (trafficAge === null || trafficAge > STALE_MIN.traffic) stale.push("traffic");
  $("dot").className = stale.length ? "dot stale" : "dot";
  $("liveText").innerHTML = `<b>${stale.length ? "Delayed" : "Live"}</b><span> · ${clock(new Date())}</span>`;
  const notes = [];
  if (stale.length) notes.push(`The latest ${stale.join(" and ")} data is older than expected; the hourly collection may have paused.`);
  if (s.warnings && s.warnings.length) notes.push(`Note: ${s.warnings.join(", ").replaceAll("_", " ")}.`);
  $("warnbar").style.display = notes.length ? "block" : "none"; $("warnbar").textContent = notes.join(" ");

  // hero
  const L = level(s.no2_ug_m3, t), max = Math.max(50, Math.ceil((s.no2_ug_m3 || 0) * 1.2 / 10) * 10);
  $("now").className = `card hero ${L.cls}`; $("badge").className = `badge ${L.cls}`; $("badge").textContent = L.word;
  $("headline").textContent = s.no2_ug_m3 === null ? "No air-quality reading right now" : `Air near the A27 is ${L.word.toLowerCase()}`;
  $("heroText").innerHTML = s.no2_ug_m3 === null ? "Traffic and the estimate are still shown."
    : `<b>${num(s.no2_ug_m3)} µg/m³</b> NO₂ between ${hourRange(s.no2_hour_utc)}, ${s.no2_ug_m3 > t ? "<b>above</b>" : "below"} the WHO guideline of ${t}.`;
  $("zGood").style.width = `${100 * 0.6 * t / max}%`; $("zMod").style.width = `${100 * 0.4 * t / max}%`; $("zHigh").style.width = `${100 * (max - t) / max}%`;
  $("tickGuide").style.left = `${100 * t / max}%`; $("tickGuide").textContent = `WHO ${t}`; $("tickMax").textContent = `${max} µg/m³`;
  $("pointer").style.left = `${100 * (s.no2_ug_m3 === null ? 0 : Math.min(s.no2_ug_m3, max)) / max}%`;
  $("pointer").setAttribute("data-v", s.no2_ug_m3 === null ? "" : num(s.no2_ug_m3));

  // tiles
  $("actual").innerHTML = `${num(s.no2_ug_m3)} ${UNIT}`;
  $("actualSub").textContent = s.no2_ug_m3 === null ? "No usable reading" : `Sensor · ${hourRange(s.no2_hour_utc)} · ${ago(s.timestamp)}`;
  $("pred").innerHTML = `${num(s.no2_ug_m3_predicted)} ${UNIT}`;
  if (s.no2_ug_m3_predicted === null) $("predSub").textContent = "Unavailable; measured values still shown";
  else if (s.no2_hour_utc && s.no2_hour_utc === s.traffic_hour_utc && s.no2_ug_m3 !== null) {
    const diff = s.no2_ug_m3_predicted - s.no2_ug_m3;
    $("predSub").textContent = `Same hour · ${Math.abs(diff).toFixed(1)} ${diff >= 0 ? "above" : "below"} measured`;
  } else $("predSub").textContent = `From traffic at ${hourRange(s.traffic_hour_utc)}`;
  const r = s.no2_exceedance_risk;
  lastRisk = r;
  if (r === null) { $("riskPct").textContent = "–"; $("riskWord").textContent = "Unavailable"; $("ring").style.setProperty("--p", 0); }
  else paintRisk(r);
  $("riskSub").textContent = `of going over ${t} µg/m³`;
  $("total").innerHTML = `${int(total)} <span class="unit">vehicles</span>`;
  $("totalSub").textContent = `All 4 roads · ${hourRange(s.traffic_hour_utc)}`;

  // roads
  $("roads").innerHTML = sites.map(x => {
    const share = total ? (x.intensity_veh_per_hr || 0) / total : 0, R = ROADS[x.site_id];
    return `<div class="road"><div class="row"><span><b>${R.name}</b> <span class="sub">· ${R.dir}</span></span>
      <span class="n">${int(x.intensity_veh_per_hr)}</span></div>
      <div class="bar"><span style="width:${Math.round(share*100)}%"></span></div>
      <div class="sub">${Math.round(share*100)}% of all traffic · sensor ${x.site_id.toUpperCase()}</div></div>`; }).join("");

  // engineers
  $("siteRows").innerHTML = sites.map(x => `<tr><td>${ROADS[x.site_id].name} · ${ROADS[x.site_id].dir}</td><td><code>${x.site_id}</code></td>
    <td>${int(x.intensity_veh_per_hr)}</td><td>${num(x.no2_ug_m3_predicted)} µg/m³</td>
    <td>${x.no2_exceedance_risk === null ? "–" : Math.round(x.no2_exceedance_risk*100) + "%"}</td></tr>`).join("");
  if (health) {
    const row = (name, h) => `<tr><td>${name}</td><td>${h && h.last_successful_fetch ? `${local(h.last_successful_fetch)} (${ago(h.last_successful_fetch)})` : "unknown"}</td>
      <td>${h && h.bad_data_count !== null ? h.bad_data_count : "–"}</td></tr>`;
    $("health").innerHTML = row("Luchtmeetnet (NO₂)", health.luchtmeetnet) + row("NDW (traffic)", health.ndw);
  }
  if (model) {
    if (model.runtime) $("env").textContent = model.runtime.label;
    const ho = model.metrics ? model.metrics.held_out : null;
    const coef = Object.entries(model.coefficients || {}).map(([k, v]) => `${k} = ${Number(v).toPrecision(3)}`).join("<br>");
    const kv = [["Model", `<code>${model.chosen_candidate}</code> · ${model.description}`],
                ["Trained", `${local(model.trained_at)} · ${model.training_rows} hours of own data`],
                ["Test", ho ? ho.method : "–"],
                ["Error vs baseline", ho ? `${num(ho.mae)} vs ${num(ho.baseline_mae)} µg/m³ · R² ${num(ho.r2, 2)}` : "–"],
                ["Coefficients", coef || "–"],
                ["Risk", `sigmoid around ${t} µg/m³ (WHO 24-hour guideline, used hourly as an indicator)`]];
    $("modelTech").innerHTML = kv.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");
  }

  drawQuality(health);
  drawArchStatus(stale, health);

  // chart (selected range) + the 24-hour views (uptime, live error)
  const shown = await loadHistory();
  const day = range === 24 ? shown : await getJSON("/history");
  drawUptime(day);
  drawScore(model, day);
  $("footer").innerHTML = `Sources: RIVM Luchtmeetnet (station NL10240, Breda-Tilburgseweg) · NDW open traffic data ·
    refreshes every minute · all times are Dutch time · last refresh ${clock(new Date())}`;
}

$("themeBtn").addEventListener("click", () =>
  setTheme(document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark"));
themeIcon();
document.querySelectorAll("#rangeSeg button").forEach(b => b.addEventListener("click", () => {
  document.querySelectorAll("#rangeSeg button").forEach(x => x.classList.toggle("on", x === b));
  range = Number(b.dataset.h); $("insight").textContent = "Loading…"; loadHistory().catch(() => {});
}));
refresh().catch(e => { $("dot").className = "dot down"; $("liveText").textContent = `Error: ${e}`; });
setInterval(() => refresh().catch(() => {}), 60000);
</script>
</body></html>
"""


# The /findings page: the story of the offline weather investigation (reads /findings.json only).
FINDINGS_PAGE = """<!doctype html>
<html lang="en" data-theme="light"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AirBreda · Findings: traffic, weather and NO₂</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<script>
  (function(){ try { var t = localStorage.getItem("airbreda-theme") ||
    (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    document.documentElement.setAttribute("data-theme", t); } catch (e) {} })();
</script>
<style>
  :root{--bg:#f3f3ef;--card:#ffffff;--card2:#f6f6f2;--ink:#111418;--muted:#5a5f66;--line:#e2e2dc;--grid:#ededE8;
        --accent2:#b88700;--brand:#FFC20E;--topbg:#111418;--topink:#f2f2ee;--topmuted:#a7aab0;--shadow:0 1px 2px rgba(17,20,24,.06);
        --good:#1f9254;--goodbg:#e5f4eb;--mod:#b97a00;--modbg:#fdf2d6;--high:#c73636;--highbg:#fbe4e4;--none:#8592a0;
        --c-no2:#111418;--c-traffic:rgba(110,114,120,.45);--c-wind:#0f9d8f;--c-mix:#b88700}
  [data-theme="dark"]{--bg:#0b0c0e;--card:#15171a;--card2:#1c1f23;--ink:#f2f2ee;--muted:#a3a6ab;--line:#2a2d32;--grid:#202328;
        --accent2:#FFC20E;--topbg:#0b0c0e;--topmuted:#a3a6ab;--shadow:0 1px 2px rgba(0,0,0,.4);
        --good:#4cc283;--goodbg:rgba(76,194,131,.13);--mod:#e9b04a;--modbg:rgba(233,176,74,.13);--high:#ff7b7b;--highbg:rgba(255,123,123,.13);--none:#8e9eae;
        --c-no2:#f2f2ee;--c-traffic:rgba(163,166,171,.40);--c-wind:#2dd4bf;--c-mix:#FFC20E}
  *{box-sizing:border-box}
  body{margin:0;font-family:Inter,system-ui,"Segoe UI",Roboto,Arial,sans-serif;font-size:14px;background:var(--bg);color:var(--ink);line-height:1.5}
  a{color:var(--accent2)}
  .wrap{max-width:1000px;margin:0 auto;padding:0 20px}
  svg.i{width:16px;height:16px;fill:none;stroke:currentColor;stroke-width:1.9;stroke-linecap:round;stroke-linejoin:round;vertical-align:-3px}
  .topbar{position:sticky;top:0;z-index:20;background:var(--topbg);border-bottom:2px solid var(--brand)}
  .topbar .wrap{display:flex;align-items:center;gap:16px;height:54px}
  .logo{display:flex;align-items:center;gap:9px;color:var(--topink);text-decoration:none}
  .mark{width:30px;height:30px;border-radius:8px;display:grid;place-items:center;background:var(--brand);color:#111418}
  .logo b{font-size:16px} .logo small{display:block;font-size:11px;color:var(--topmuted);margin-top:-2px}
  .back{margin-left:auto;color:var(--topmuted);text-decoration:none;font-size:13px;font-weight:600}
  .back:hover{color:var(--brand)}
  .iconbtn{border:1px solid rgba(255,255,255,.25);background:transparent;color:var(--brand);border-radius:8px;width:34px;height:32px;display:grid;place-items:center;cursor:pointer}
  header.intro{padding:28px 0 6px}
  header.intro .eyebrow{font-size:11px;letter-spacing:.1em;text-transform:uppercase;font-weight:700;color:var(--accent2)}
  header.intro h1{font-size:26px;margin:6px 0 8px;line-height:1.25}
  header.intro p{color:var(--muted);margin:0;max-width:760px}
  .step{display:grid;grid-template-columns:44px 1fr;gap:16px;margin-top:22px}
  .num{width:36px;height:36px;border-radius:50%;background:var(--brand);color:#111418;font-weight:800;display:grid;place-items:center;position:relative}
  .card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 20px;box-shadow:var(--shadow)}
  .card h2{font-size:17px;margin:0 0 4px} .lead{color:var(--muted);margin:0 0 12px}
  .big{font-size:22px;font-weight:800}
  .kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-top:10px}
  .kpi{background:var(--card2);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
  .kpi .l{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);font-weight:700}
  .kpi .v{font-size:22px;font-weight:800;margin-top:4px}
  .chart{position:relative;height:260px;margin-top:6px}
  .two{display:grid;grid-template-columns:1fr 1fr;gap:16px}
  .callout{margin-top:12px;padding:10px 13px;border-radius:9px;font-weight:600;font-size:13.5px}
  .callout.mod{background:var(--modbg);color:var(--mod)} .callout.good{background:var(--goodbg);color:var(--good)} .callout.plain{background:var(--card2);color:var(--ink);font-weight:500}
  .rowb{display:grid;grid-template-columns:210px 1fr 56px;align-items:center;gap:10px;margin:9px 0}
  .track{height:14px;background:var(--line);border-radius:999px;overflow:hidden;position:relative}
  .fill{height:100%;border-radius:999px}
  .baseline{position:absolute;top:-3px;bottom:-3px;width:2px;background:var(--ink)}
  .corr{display:grid;grid-template-columns:150px 1fr 50px;align-items:center;gap:10px;margin:8px 0}
  .ctrack{height:12px;background:var(--line);border-radius:999px;position:relative}
  .ctrack .mid{position:absolute;left:50%;top:-3px;bottom:-3px;width:1px;background:var(--muted)}
  .ctrack .bar{position:absolute;top:0;bottom:0;border-radius:999px}
  .chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}
  .chip{font-size:12.5px;font-weight:700;padding:5px 11px;border-radius:999px;background:var(--card2);border:1px solid var(--line)}
  .tag{font-size:11.5px;font-weight:700;padding:2px 9px;border-radius:999px;white-space:nowrap}
  .tag.good{background:var(--goodbg);color:var(--good)} .tag.bad{background:var(--highbg);color:var(--high)} .tag.ref{background:var(--card2);color:var(--muted)}
  tr.best td{font-weight:800} td.n{font-variant-numeric:tabular-nums}
  ol.next{list-style:none;margin:6px 0 0;padding:0}
  ol.next li{display:grid;grid-template-columns:30px 1fr;gap:12px;padding:12px 0;border-bottom:1px solid var(--line)}
  ol.next li:last-child{border-bottom:0}
  ol.next .n{width:26px;height:26px;border-radius:7px;background:var(--brand);color:#111418;font-weight:800;display:grid;place-items:center;font-size:13px}
  ol.next b{font-size:14.5px} ol.next p{margin:2px 0 0;color:var(--muted);font-size:13px}
  ul.clean{margin:8px 0 0;padding-left:18px} ul.clean li{margin:4px 0}
  .sub{font-size:12.5px;color:var(--muted)}
  table{width:100%;border-collapse:collapse;margin-top:8px}
  th,td{padding:7px 9px;text-align:left;border-bottom:1px solid var(--line);font-size:13px}
  th{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.05em}
  code{background:var(--card2);border:1px solid var(--line);padding:1px 5px;border-radius:4px;font-size:12px}
  footer{margin:30px 0;text-align:center;font-size:12px;color:var(--muted)}
  @media (max-width:760px){.two{grid-template-columns:1fr}.rowb{grid-template-columns:130px 1fr 48px}.step{grid-template-columns:1fr}.num{display:none}}
</style></head>
<body>
<svg width="0" height="0" style="position:absolute" aria-hidden="true">
  <symbol id="i-wind" viewBox="0 0 24 24"><path d="M3 8h10a3 3 0 1 0-3-3"/><path d="M3 12h15a3 3 0 1 1-3 3"/><path d="M3 16h6"/></symbol>
  <symbol id="i-sun" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></symbol>
  <symbol id="i-moon" viewBox="0 0 24 24"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></symbol>
</svg>
<div class="topbar"><div class="wrap">
  <a class="logo" href="/"><span class="mark"><svg class="i"><use href="#i-wind"/></svg></span>
    <span><b>AirBreda</b><small>Findings</small></span></a>
  <a class="back" href="/">← Live dashboard</a>
  <button class="iconbtn" id="themeBtn" type="button" aria-label="Switch theme"><svg class="i"><use href="#i-moon"/></svg></button>
</div></div>

<main class="wrap">
  <header class="intro">
    <div class="eyebrow">Investigation · offline analysis</div>
    <h1>Traffic adds a little NO₂. Weather decides whether it becomes a problem.</h1>
    <p id="introText">How a model that "failed" led to the most useful finding of the project.</p>
  </header>

  <div class="step"><div class="num">1</div><div class="card">
    <h2>The question</h2>
    <p class="lead" style="margin:0">Does traffic at the A27 interchange near Breda cause nearby NO₂ exceedances? We collected NO₂ (RIVM, station NL10240)
      and traffic (NDW, four road sensors) every hour, automatically, on a cloud server.</p>
    <div class="kpis" id="k1"></div>
  </div></div>

  <div class="step"><div class="num">2</div><div class="card">
    <h2>First answer: a traffic-only model</h2>
    <p class="lead">Trained on earlier hours, tested on later hours it never saw, compared with a baseline that always predicts the average.</p>
    <div class="kpis" id="k2"></div>
    <div class="callout mod" id="c2"></div>
  </div></div>

  <div class="step"><div class="num">3</div><div class="card">
    <h2>The clue: same traffic, double the pollution</h2>
    <p class="lead">Daily averages. If traffic drove NO₂, the two would move together.</p>
    <div class="chart"><canvas id="dayChart" aria-label="NO2 and traffic per day"></canvas></div>
    <div class="callout plain" id="c3"></div>
  </div></div>

  <div class="step"><div class="num">4</div><div class="card">
    <h2>Checking the weather</h2>
    <p class="lead">Wind blows exhaust away. The <b>air ceiling</b> is how high the air near the ground can rise and mix: a low ceiling traps exhaust like a lid.</p>
    <div class="chart"><canvas id="wxChart" aria-label="Wind and air ceiling per day"></canvas></div>
    <div class="chips" id="corr"></div>
    <div class="callout plain" id="c4"></div>
  </div></div>

  <div class="step"><div class="num">5</div><div class="card">
    <h2>The experiment: add the weather</h2>
    <p class="lead">Same hours, same test, same linear model. Only the inputs change. Error = average miss on the 18 unseen hours (µg/m³, lower is better).</p>
    <table><thead><tr><th>Model</th><th>Inputs</th><th>Error</th><th>Explains</th><th>Result</th></tr></thead><tbody id="models"></tbody></table>
    <div class="callout good" id="c5"></div>
    <div class="sub" id="worst" style="margin-top:10px"></div>
  </div></div>

  <div class="step"><div class="num">6</div><div class="card">
    <h2>Next steps for this project</h2>
    <ol class="next">
      <li><span class="n">1</span><div><b>Add weather to the live model</b><p>A third hourly job stores wind and the air ceiling in the database; the model reads them from there, with no live API call per request.</p></div></li>
      <li><span class="n">2</span><div><b>Collect weeks to months of data and retrain on a schedule</b><p>Cover other seasons, weekends and storms, and retrain regularly with the same time-ordered test.</p></div></li>
      <li><span class="n">3</span><div><b>Measure traffic over the whole hour</b><p>Sample every 10&ndash;15 minutes and stream the NDW file instead of loading it into memory at once.</p></div></li>
      <li><span class="n">4</span><div><b>Monitoring and alerts</b><p>An alarm when /health reports stale data, and the service-level objective tracked automatically.</p></div></li>
      <li><span class="n">5</span><div><b>Infrastructure as Code and CI/CD</b><p>Terraform for the cloud setup and automatic test-and-deploy, plus S3 versioning, HTTPS and a private database.</p></div></li>
    </ol>
  </div></div>

  <footer id="footer">Results from <code>src/weather_experiment.py</code> · data: RIVM Luchtmeetnet, NDW, Open-Meteo</footer>
</main>

<script>
const $ = id => document.getElementById(id);
const num = (v, d=1) => (v === null || v === undefined) ? "–" : Number(v).toFixed(d);
const int = v => Math.round(v).toLocaleString("en-GB");
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const dayLabel = d => new Date(d + "T12:00:00Z").toLocaleDateString("en-GB", {weekday:"short", day:"numeric", month:"short"});
let F = null, charts = [];

function themeIcon() { const dark = document.documentElement.getAttribute("data-theme") === "dark";
  $("themeBtn").innerHTML = `<svg class="i"><use href="#i-${dark ? "sun" : "moon"}"/></svg>`; }
$("themeBtn").addEventListener("click", () => {
  const t = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", t); try { localStorage.setItem("airbreda-theme", t); } catch (e) {}
  themeIcon(); if (F) draw(F); });
themeIcon();

function axis(title) { return {beginAtZero: true, grid: {color: css("--grid")}, ticks: {color: css("--muted")},
  title: {display: true, text: title, color: css("--muted")}}; }

function draw(f) {
  charts.forEach(c => c.destroy()); charts = [];
  const days = f.days, label = d => dayLabel(d.day) + (d.hours < 20 ? ` (${d.hours} h)` : "");
  const m = Object.fromEntries(f.models.map(x => [x.name, x])), tr = m.traffic_only, tw = m.traffic_wind;
  const first = days[0], peak = days.reduce((a, b) => b.no2_mean > a.no2_mean ? b : a);

  $("introText").textContent = `${f.hours} hours of our own data, ${dayLabel(f.period_utc[0].slice(0,10))} to ${dayLabel(f.period_utc[1].slice(0,10))}. How a model that "failed" led to the most useful finding of the project.`;
  $("k1").innerHTML = `<div class="kpi"><div class="l">Hours analysed</div><div class="v">${f.hours}</div></div>
    <div class="kpi"><div class="l">Days</div><div class="v">${days.length}</div></div>
    <div class="kpi"><div class="l">Highest hourly NO₂</div><div class="v">${num(Math.max(...days.map(d => d.no2_max)))} <span class="sub">µg/m³</span></div></div>`;

  $("k2").innerHTML = `<div class="kpi"><div class="l">Traffic-only model error</div><div class="v">${num(tr.test_mae)}</div></div>
    <div class="kpi"><div class="l">Baseline error</div><div class="v">${num(tr.baseline_mae)}</div></div>
    <div class="kpi"><div class="l">Explained by traffic</div><div class="v">${Math.round(tr.in_sample_r2 * 100)}%</div></div>`;
  $("c2").textContent = `It did not beat the baseline (${num(tr.test_mae)} vs ${num(tr.baseline_mae)} µg/m³), and traffic explains only ${Math.round(tr.in_sample_r2 * 100)}% of NO₂ variation. Why?`;

  charts.push(new Chart($("dayChart"), {data: {labels: days.map(label), datasets: [
      {type: "bar", label: "NO₂ (µg/m³)", data: days.map(d => d.no2_mean), backgroundColor: css("--brand"), borderRadius: 6, yAxisID: "y", order: 2},
      {type: "line", label: "Traffic (vehicles/hour)", data: days.map(d => d.traffic_mean), borderColor: css("--c-no2"),
       backgroundColor: css("--c-no2"), borderWidth: 3, pointRadius: 5, yAxisID: "y2", order: 1}]},
    options: {responsive: true, maintainAspectRatio: false, plugins: {legend: {labels: {color: css("--muted")}}},
      scales: {y: axis("NO₂ (µg/m³)"), y2: {...axis("vehicles / hour"), position: "right", grid: {drawOnChartArea: false}},
               x: {grid: {display: false}, ticks: {color: css("--muted")}}}}}));
  $("c3").innerHTML = `<b>${dayLabel(peak.day)}:</b> NO₂ <b>${num(peak.no2_mean)}</b> µg/m³ (peak ${num(peak.no2_max)}) vs ${num(first.no2_mean)} on ${dayLabel(first.day)}, with similar traffic. Something other than traffic changed.`;

  charts.push(new Chart($("wxChart"), {data: {labels: days.map(label), datasets: [
      {type: "bar", label: "Wind (km/h)", data: days.map(d => d.wind_mean_kmh), backgroundColor: css("--c-wind"), borderRadius: 6, yAxisID: "y", order: 2},
      {type: "line", label: "Air ceiling (m)", data: days.map(d => d.mixing_layer_mean_m), borderColor: css("--c-mix"),
       backgroundColor: css("--c-mix"), borderWidth: 3, pointRadius: 5, yAxisID: "y2", order: 1}]},
    options: {responsive: true, maintainAspectRatio: false, plugins: {legend: {labels: {color: css("--muted")}}},
      scales: {y: axis("wind (km/h)"), y2: {...axis("air ceiling (m)"), position: "right", grid: {drawOnChartArea: false}},
               x: {grid: {display: false}, ticks: {color: css("--muted")}}}}}));
  $("corr").innerHTML = Object.entries(f.correlations).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).map(([k, v]) =>
    `<span class="chip">NO₂ vs ${k.toLowerCase()}: ${v > 0 ? "+" : ""}${num(v, 2)}</span>`).join("");
  const wind = f.correlations["Wind speed"], traffic = f.correlations["Traffic"];
  $("c4").innerHTML = `Wind fell from <b>${num(first.wind_mean_kmh)}</b> to <b>${num(peak.wind_mean_kmh)} km/h</b> and the air ceiling from <b>${int(first.mixing_layer_mean_m)}</b> to <b>${int(peak.mixing_layer_mean_m)} m</b>. NO₂ follows wind (<b>${num(wind, 2)}</b>) far more than traffic (<b>${traffic > 0 ? "+" : ""}${num(traffic, 2)}</b>).`;

  const INPUTS = {traffic_only: "traffic", wind_only: "wind", traffic_wind: "traffic, wind", traffic_wind_mixing: "traffic, wind, air ceiling"};
  const best = f.models.reduce((a, b) => b.test_mae < a.test_mae ? b : a);
  $("models").innerHTML = `<tr><td>Baseline</td><td class="sub">always the average</td><td class="n">${num(tr.baseline_mae)}</td><td class="n">–</td><td><span class="tag ref">reference</span></td></tr>`
    + f.models.map(x => `<tr class="${x.name === best.name ? "best" : ""}"><td>${x.label}</td><td class="sub">${INPUTS[x.name] || x.inputs.join(", ")}</td>
      <td class="n">${num(x.test_mae)}</td><td class="n">${Math.round(x.in_sample_r2 * 100)}%</td>
      <td><span class="tag ${x.beats_baseline ? "good" : "bad"}">${x.beats_baseline ? "beats baseline" : "worse than baseline"}</span></td></tr>`).join("");
  $("c5").textContent = `Adding wind: error ${num(tr.test_mae)} → ${num(tw.test_mae)} (${Math.round(100 * (1 - tw.test_mae / tr.test_mae))}% lower), beats the baseline, explains ${Math.round(tw.in_sample_r2 * 100)}% instead of ${Math.round(tr.in_sample_r2 * 100)}%.`;
  const w = f.worst_test_hour;
  $("worst").innerHTML = `Hardest hour (${new Date(w.timestamp).toLocaleString("en-GB", {timeZone:"Europe/Amsterdam", weekday:"short", hour:"2-digit", minute:"2-digit"})}): measured <b>${num(w.measured)}</b>; traffic only ${num(w.predicted.traffic_only)}, traffic + wind ${num(w.predicted.traffic_wind)}. More extreme than any training hour.`;

  $("footer").innerHTML = `Results from <code>src/weather_experiment.py</code>, generated ${new Date(f.generated_at).toLocaleString("en-GB", {timeZone:"Europe/Amsterdam"})} · ${f.weather_source} · NO₂: RIVM Luchtmeetnet · traffic: NDW`;
}

fetch("/findings.json").then(r => r.ok ? r.json() : Promise.reject(r.status)).then(f => { F = f; draw(f); })
  .catch(() => { $("introText").textContent = "Findings are not available yet: run src/weather_experiment.py and rebuild the dashboard."; });
</script>
</body></html>
"""
