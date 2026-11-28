# AirBreda

**Does traffic at the A27 interchange near Breda cause nearby NO₂ exceedances?**
AirBreda is a cloud data platform on AWS that collects live air-quality and traffic data every hour, stores it, trains a model on it, and serves the results on a live dashboard and JSON API.

| | Link |
|---|---|
| **Live dashboard** | <http://63.35.123.34:8000> |
| **Findings (investigation)** | <http://63.35.123.34:8000/findings> |
| **Architecture Design Document** | [docs/Architecture_Design_doc.md](docs/Architecture_Design_doc.md) |
| **Lab notebook** | [docs/lab-notebook.md](docs/lab-notebook.md) |

*Built for the elective System Design & Cloud Platforms (Breda University of Applied Sciences, retake November 2026). The dashboard uses plain HTTP, so browsers may show "Not secure".*

---

## In short

- **Two live open-data sources:** RIVM Luchtmeetnet (hourly NO₂ at station NL10240, Breda-Tilburgseweg) and NDW (vehicles per hour and speed at four A27 sensors: `hrl`, `hrr`, `vwd`, `vwa`).
- **Collected every hour on AWS** by two Docker jobs on an EC2 VM, stored in **RDS PostgreSQL** (parsed readings) and **S3** (raw traffic files).
- **Bad data is handled explicitly:** null or stuck NO₂ values are kept and flagged; NDW lanes reporting −1 are logged and left out of the database.
- **A regression model trained on our own data** predicts NO₂ from traffic, shown next to the real measurement with an exceedance risk.
- **Result:** traffic adds a little NO₂, but weather decides whether it becomes an exceedance (see [Results](#results)).

## Architecture

```mermaid
flowchart LR
    LMN["Luchtmeetnet API<br/>NO₂ · hourly"] --> AIR["air-ingest<br/>cron :00"]
    NDW["NDW open data<br/>4 A27 sites"] --> TRF["traffic-ingest<br/>cron :10"]
    AIR --> RDS[("RDS PostgreSQL")]
    TRF --> RDS
    TRF --> S3[("S3 bucket<br/>raw CSV per site-hour")]
    RDS --> DASH["dashboard :8000<br/>FastAPI + model.pkl"]
    S3 --> DASH
    DASH --> USER["Browser / API client"]
```

| Part | AWS service | Detail |
|---|---|---|
| Compute | EC2 `t3.micro` (Amazon Linux 2023, eu-west-1) | Docker, cron, 2 GB swap, Elastic IP |
| Database | RDS PostgreSQL `db.t4g.micro` | table `sensor_readings`, primary key `(station_id, timestamp, component)` |
| Object storage | S3 | one CSV per site per hour: `ndw/YYYY-MM-DD/HH-site.csv` |
| Identity | IAM role on the VM | only `s3:PutObject` + `s3:GetObject` on the bucket; no keys on the server |
| Network | security groups | dashboard port public; SSH and database restricted |

The reasoning behind every choice is in the six ADRs of the [Architecture Design Document](docs/Architecture_Design_doc.md).

## How it works

1. **Every hour at :00**, cron starts the **air-quality job** (`src/ingest_air.py`). It fetches ~50 hours of NO₂ (so missed hours fill themselves in), flags null or stale values, and writes to RDS. Writes are idempotent: re-running never creates duplicates.
2. **Every hour at :10**, cron starts the **traffic job** (`src/ingest_traffic.py`). It downloads the national NDW feed, extracts the four A27 sites, drops −1 values, writes to RDS and uploads one CSV per site to S3. NDW is live only, so a missed hour is lost: that is why traffic also gets a copy in S3.
3. **The dashboard** (`src/dashboard.py`) runs all the time. For each site it reads the latest NO₂ from RDS and the latest traffic from S3, calls `predict()` and returns JSON. The web page is a client of that same API.
4. **The model** is trained offline (`src/build_training_data.py` → `src/train_model.py`) and baked into the dashboard's Docker image as `model/model.pkl`.

Every service logs structured JSON, and `/health` shows how fresh each source's data is and how many bad values were caught.

## Results

- **Collection:** 67 of 67 hours collected by the VM (25–28 November 2026); 71 hours have both NO₂ and traffic.
- **Model:** trained on the first 53 hours, tested on the last 18 hours it never saw (time-ordered). The deployed traffic-only model has an average error of **13.1 µg/m³** against **12.1** for a baseline that always predicts the average, so it does not beat the baseline yet.
- **Why:** on 27 November NO₂ doubled while traffic stayed the same. NO₂ correlates **−0.66 with wind speed** but only **+0.24 with traffic**. Adding wind cuts the error on the same unseen hours to **9.6** and beats the baseline (offline experiment, not deployed).
- **Answer to the question:** traffic contributes (about +1.5 µg/m³ per 1,000 vehicles per hour), but weather decides whether NO₂ builds up into an exceedance.

The full story is on the [Findings page](http://63.35.123.34:8000/findings) and in section 4 of the design document.

## Repository structure

```
airbreda_project/
├── src/                    all Python code
│   ├── ingest_air.py         hourly NO₂ ingestion (Luchtmeetnet)
│   ├── ingest_traffic.py     hourly traffic ingestion (NDW)
│   ├── airbreda_common.py    shared logging, health and database code
│   ├── helpers/              course helper scripts (NDW parsing, NO₂ API)
│   ├── dashboard.py          FastAPI dashboard, API and Findings page
│   ├── predict.py            loads model.pkl, returns NO₂ estimate + risk
│   ├── features.py           features shared by training and prediction
│   ├── build_training_data.py  joins NO₂ (RDS) and traffic (S3) per hour
│   ├── train_model.py        compares linear models on a time-ordered test
│   ├── weather_experiment.py offline experiment: traffic vs weather
│   └── explore_training_data.py, compare_risk.py   exploration scripts
├── docker/                 Dockerfiles: air, traffic, dashboard
├── model/                  model.pkl, model_card.json, findings.json
├── data/                   training_data.csv, weather_breda.csv
├── reports/                model comparison, plots, weather results
├── scripts/                setup_db.py (creates the table), db_check.py
├── tests/                  97 automated tests (pytest)
├── docs/                   design document, lab notebook, screenshots
├── docker-compose.yml        local stack with Redis (Day 2)
├── docker-compose.day4.yml   local dashboard test against the real cloud data
└── .env.example            the settings the code needs (copy to .env)
```

## API

| Endpoint | Returns |
|---|---|
| `GET /` | the dashboard |
| `GET /site/{id}` (`hrl`, `hrr`, `vwd`, `vwa`) | `no2_ug_m3`, `intensity_veh_per_hr`, `no2_exceedance_risk`, `timestamp`, and the predicted NO₂ |
| `GET /health` | per source: latest data and bad-value count |
| `GET /history?hours=24\|48\|168` | hourly measured and predicted NO₂ with traffic |
| `GET /model` | the model card |
| `GET /findings`, `/findings.json` | the weather investigation |

## Run it yourself

Requirements: Python 3.12, Docker, an AWS account with an RDS PostgreSQL database and an S3 bucket.

```powershell
# 1. Environment
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dashboard.txt
copy .env.example .env          # fill in DB_HOST, DB_PASSWORD, S3_BUCKET

# 2. Database table and tests
python scripts\setup_db.py
pytest                          # 97 tests, no cloud access needed

# 3. Ingestion in Docker (run once)
docker build -t airbreda-air -f docker/air.Dockerfile .
docker run --rm --env-file .env -e RUN_ONCE=1 airbreda-air

# 4. Training data, model and the weather experiment
python src\build_training_data.py
python src\train_model.py
python src\weather_experiment.py --offline

# 5. Dashboard locally against the real data -> http://localhost:8010
docker compose -f docker-compose.day4.yml up --build -d
```

Without `RUN_ONCE=1` the ingestion services poll every hour in a loop (used with `docker-compose.yml`). On AWS, credentials come from the VM's IAM role; locally, from your own AWS login.

## Deployment on AWS (summary)

On the EC2 VM (Docker, cron and 2 GB swap installed), the code is copied with `scp`, the images are built there, and:

```bash
# crontab -e
0 * * * *  /usr/bin/docker run --rm --env-file /home/ec2-user/airbreda/.env airbreda-air     >> /home/ec2-user/logs/air.log 2>&1
10 * * * * /usr/bin/docker run --rm --env-file /home/ec2-user/airbreda/.env airbreda-traffic >> /home/ec2-user/logs/traffic.log 2>&1

# the dashboard, restarted automatically after a crash or reboot
docker run -d --name dashboard --restart unless-stopped --env-file .env -e DEPLOY_ENV=aws-ec2 -p 8000:8000 airbreda-dashboard
```

The `.env` on the VM contains `RUN_ONCE=1`, so each cron run does one cycle and exits. Secrets live only in `.env` (`chmod 600`), never in Git or in images.

## Next steps

1. Add weather (wind, air ceiling) to the live model through a third hourly job.
2. Collect weeks to months of data and retrain on a schedule with the same time-ordered test.
3. Measure traffic over the whole hour and stream the NDW file instead of loading it at once.
4. Monitoring and alerts on stale data.
5. Infrastructure as Code and CI/CD, plus HTTPS and a private database.

## License

MIT, see [LICENSE](LICENSE).
