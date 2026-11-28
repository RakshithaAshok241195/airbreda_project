# AirBreda Architecture Design Document

System Design & Cloud Platforms (Elective) · Breda University of Applied Sciences · retake, November 2026
**Live system:** <http://63.35.123.34:8000> · **Findings:** <http://63.35.123.34:8000/findings> · **Repository:** <https://github.com/RakshithaAshok241195/airbreda_project>

## 1. Introduction

### 1.1 The problem and the data

AirBreda is a proof of concept for the Municipality of Breda. It investigates whether traffic congestion at the A27 interchange contributes to nearby nitrogen dioxide (NO₂) exceedances. NO₂ is produced mainly by road traffic, it harms respiratory health, and it is regulated by EU limit values and WHO guidelines. The system combines two Dutch open-data sources:

#### **RIVM Luchtmeetnet**
- Measures NO₂ as an hourly average at station NL10240 (Breda-Tilburgseweg), the station next to the interchange, so one real station covers all four traffic sites.
- If an hour is missed it is recoverable, because every request returns the last ~50 hours.
- Invalid data is a null value, or a value unchanged for three or more hours, which signals a station problem.

#### **NDW open data**
- Vehicles per hour and speed, per lane, at four sites: `hrl`, `hrr` (A27 mainline, both directions) · `vwd` (entry slip road) · `vwa` (exit slip road).
- A live national feed: if an hour is missed it is not recoverable.
- −1 on a lane means that no vehicle passed in that minute; it is not a real speed.

### 1.2 Why this is an architectural problem

Although the research question is analytical, the main challenge is architectural, and the model is the smallest part of it. Before a single prediction can be made, the system has to collect two sources continuously and without supervision, store them so that retries do not create duplicates, handle invalid values that mean something different in each source, align the sources in time, and present the result securely and affordably. A model is only as good as the pipeline that feeds it.

The most important property of the sources is their difference in recoverability. If ingestion stops, Luchtmeetnet fills the gap itself on the next run, but NDW traffic is gone. This asymmetry shaped my decisions on storage, resilience and even the size of the training set.

---

## 2. Architecture as deployed

The system runs on a single EC2 virtual machine (`t3.micro`, Amazon Linux 2023, eu-west-1, Elastic IP 63.35.123.34). Two one-shot ingestion containers are started by cron every hour, and one long-running dashboard container serves the web page and the API. Parsed readings are stored in RDS PostgreSQL (`db.t4g.micro`), and raw traffic files in the S3 bucket `airbreda-rakshitha-raw-2026`. The containers never call each other: they share data only through the database and the bucket, so any of them can fail, restart or be rebuilt without losing data.

**Components and data flows**

```mermaid
flowchart LR
    LMN["Luchtmeetnet API<br/>NO₂ · hourly"] --> AIR["air-ingest<br/>cron :00 · one-shot"]
    NDW["NDW open data<br/>4 A27 sites"] --> TRF["traffic-ingest<br/>cron :10 · one-shot"]
    AIR --> RDS[("RDS PostgreSQL<br/>NO₂ + traffic rows")]
    TRF --> RDS
    TRF --> S3[("S3 bucket<br/>raw CSV per site-hour")]
    RDS --> DASH["dashboard :8000<br/>FastAPI · model.pkl inside"]
    S3 --> DASH
    DASH --> USER["Browser<br/>/ · /site/id · /health · /findings"]
```

**Hourly ingestion and the two data-quality rules**

```mermaid
flowchart LR
    A["cron :00"] --> B["fetch ~50 h NO₂"] --> C{"null or<br/>stale 3+ h?"}
    C -->|no| D["write to RDS"]
    C -->|yes| E["write with is_flagged = TRUE<br/>+ log warning"]
    F["cron :10"] --> G["parse NDW, 4 sites"] --> H{"speed = -1?"}
    H -->|no| I["write to RDS<br/>+ CSV to S3"]
    H -->|yes| J["log warning, skip DB<br/>keep in CSV"]
```

**Model lifecycle from stored data to served prediction**

```mermaid
flowchart LR
    A[("RDS + S3")] --> B["build_training_data.py<br/>join per hour"] --> C["training_data.csv<br/>71 rows"] --> D["train_model.py<br/>4 linear models<br/>time-ordered test"] --> E["model.pkl<br/>+ model_card.json"] --> F["docker build<br/>baked into image"] --> G["predict()<br/>per request"] --> H["/site/id"]
```

**Trust boundaries: who can reach what**

```mermaid
flowchart LR
    NET["Anyone"] -->|"HTTP 8000 · public, read-only"| VM["EC2 VM<br/>airbreda-vm-sg<br/>Elastic IP"]
    DEV["My laptop"] -->|"SSH 22 · key + my IPs only"| VM
    VM -->|"TCP 5432 · security-group reference"| RDS[("RDS<br/>airbreda-rds-sg")]
    DEV -->|"TCP 5432 · my /32 IPs only"| RDS
    VM -->|"IAM role ec2-airbreda<br/>s3:PutObject + s3:GetObject<br/>own bucket only"| S3[("S3")]
```

### 2.1 Data-quality handling

- A null or stale NO₂ value is kept, stored with `is_flagged = TRUE` and logged as a structured `DATA_QUALITY_ERROR`. It is not used for training.
- An NDW lane reporting −1 is logged and kept out of the database. The raw S3 file still contains it.
- A missing NO₂ hour is filled by the next run (≈50 hours per call). A missing traffic hour is lost, because NDW is live only; training only uses hours where all four sites are present.
- More than ten bad values in an hour produce one `BAD_DATA_THRESHOLD_EXCEEDED` error, and `/health` reports the latest data and the bad-value count per source.

Flagging keeps the record honest, because a gap would hide that something went wrong; excluding flagged values from training stops the model from learning from data that is known to be wrong.

### 2.2 Compute: understanding EC2 instance types

Choosing a virtual machine on AWS means choosing an instance type. `t3.micro` is a burstable instance (2 vCPU, 1 GiB): it is optimised for low average CPU with occasional bursts. For AirBreda this fits well, because the machine is idle for most of the hour and only works for about a minute when the ingestion jobs run, while the dashboard serves very little traffic.

Operating the system showed that memory, not CPU, is the binding constraint: the NDW parse needs about 630 MB and was killed by the out-of-memory killer (exit code 137), which I resolved with 2 GB of swap. At around ten corridors I would move to a `t3.small` or `t3.medium` in the same family rather than a compute-optimised instance, because the bottleneck is memory. A `t4g.micro` would be about 20% cheaper, but the images would then be built for ARM instead of the x86 processor I test on.

---

## 3. Architecture Decision Records

### ADR-001 · Initial data storage strategy (Day 1)

The readings are small and structured (about 96,000 rows per corridor per year), and they need time-range queries, an hourly join of NO₂ with traffic, and safe re-runs. NDW traffic cannot be downloaded again later.

I store parsed readings in RDS PostgreSQL, because the queries are SQL ranges and joins, and raw traffic files in S3, because it is a cheap, durable copy of the one source I cannot recover. I rejected DynamoDB and S3 alone.

Re-runs are harmless and joins are plain SQL. In exchange I need migrations, the database is a single point of failure, and S3 holds CSV rather than the original XML.

Based on the article in timescale time-series data in relational databases (structured readings with ranges and joins suit SQL), IBM's object vs block storage video (raw files belong in object storage), and the Confluent reading on delivery semantics (at-least-once plus idempotent writes instead of exactly-once).   
In AirBreda: the primary key `(station_id, timestamp, component)` with `INSERT … ON CONFLICT`, and files `ndw/YYYY-MM-DD/HH-site.csv` named after the measurement hour. A second identical import inserted 0 of 50 rows.  

### ADR-002 · Messaging architecture (Day 2)

There are two producers, and in future several consumers (database, prediction, alerting). Each NO₂ call overlaps the previous one, and each source has its own kind of bad data.

I used a Redis list as a local broker and write to the database first, then the queue, so a broker failure loses nothing. In production I would use an SNS topic fanning out to SQS, because every consumer needs every reading. NO₂ nulls and stale values are flagged and kept, because a gap hides a problem; NDW −1 values are left out, because they are not measurements.

Delivery is at-least-once, so consumers must be idempotent. Next time I would store −1 as NULL with a flag instead of dropping it.

based on the Shopify modular-monolith case read through (keep services small and few), the AWS and Azure event-driven architecture articles (producer to brokers to consumers; a queue gives each message to one consumer, a topic to all), and Jay Kreps' *Questioning the Lambda Architecture* (Kappa keeps one code path). *In AirBreda:* two small services in one repo, Docker Compose with Redis and JSON messages through `RPUSH`. The queue received 57 messages, and after a six-hour pause the air job inserted the 6 missed hours and skipped 44.

### ADR-003 · Resilience strategy (Day 2)

AirBreda is advisory; nobody's safety depends on it. NO₂ backfills itself, NDW hours are lost forever, and a whole region can fail, as us-east-1 did in 2021.

My SLO is 99.5 % of `/site/{id}` requests per month succeeding with data under 2 hours old, which gives 216 minutes of error budget. My DR target is Warm Standby (RTO ~15 min, RPO ~1 h, about €23 per month); Active-Active would cost €25–30 per month more for availability nobody needs.

A 5-hour outage would use 139 % of one month's budget but 11.4 % of the year's. Today the system is effectively Backup & Restore, with one day of RDS backups; the standby is the target, not built.

In AirBreda a self-healing 50-hour window, restart policies, and freshness checks in `/health`. The VM collected 67 of 67 hours, and a reboot test brought everything back.

### ADR-004 · Compute strategy (Day 3)

Two jobs of about one minute per hour must run unattended, reach RDS and S3, stay cheap, and use the images I tested locally.

the decision I made is to use one EC2 `t3.micro` runs the jobs as one-shot containers through cron, at :00 and :10 so they never share the 1 GiB of memory. It costs about $8.32 per month plus $3.65 for the IPv4 address. I rejected Fargate and Lambda for two small jobs. Redis is dropped because nothing consumes the queue; it returns as SNS → SQS once there is a second consumer. At 50 corridors with 5-minute ingestion I would use scheduled Fargate tasks, a streaming NDW parser and a load-balanced dashboard.  

It is the cheapest fit, but a single point of failure with manual deployment. What I did not anticipate: the NDW parse was killed silently by the out-of-memory killer (exit code 137, about 630 MB).

I applied IBM's IaaS / PaaS / SaaS video (on a VM I own the operating system, runtime and memory), the FinOps Foundation principle "profile first, right-size, then commit", the Zalando migration case (moving to the cloud is an architectural decision), and the Day 3 DataLab (an IAM role instead of copied credentials, cron with absolute paths). *In AirBreda:* an IAM role, `.env` with `chmod 600`, `RUN_ONCE=1`, log files and 2 GB of swap. `dmesg` showed the kill; with swap the job runs in about 60 seconds.

### ADR-005 · Compute and deployment strategy (Day 4, extends ADR-004)

The dashboard must always answer on port 8000, next to the hourly jobs, with almost no load.

Created a third container on the same VM with `--restart unless-stopped`, built from the same Dockerfile I test locally. This extends ADR-004: I only added the long-running service, a narrowed IAM role (Put and Get on my bucket only) and an Elastic IP. Ten corridors, an SLO above 99.5 % or several people deploying would change my mind.

There is no extra cost and it survives reboots, but it is still one VM with manual deploys, and every retrain is a rebuild.

On the Day 4 lab (test with Compose locally so a broken container costs a laptop rebuild, not a failed deploy; tighten the VM's permissions once you know what the code needs) and AWS Well-Architected security guidance on least privilege. *In AirBreda:* local tests caught a 10.3 s `/health` (0.67 s after parallel reads), a cache stampede and mixed log formats; the VM caught memory and the IAM role. Listing the bucket from the VM returns AccessDenied.

### ADR-006 · ML serving architecture (Day 4)

**Context.** The API needs a 0–1 risk from a model trained on our own data: 71 joined hours (25–28 November). A random split would test on hours next to training hours.

| Model (trained on the first 53 hours, tested on the last 18) | Error (MAE, µg/m³) |
|---|---|
| Baseline (always the average) | **12.10** |
| Ridge, traffic + hour | 12.63 |
| Traffic + rush-hour flag | 12.70 |
| **Traffic only (deployed)** | **13.12** |
| Traffic + hour (course model) | 13.15 |

**Decision.** The simplest linear model on a time-ordered test: **NO₂ = 20.3 + 0.00121 × traffic** (+1.2 µg/m³ per 1,000 vehicles per hour). The risk is a sigmoid around 25 µg/m³ (the WHO 24-hour guideline, used hourly as an indicator). One station is enough because all four sites sit at the interchange it measures; a second interchange would need its own station. If `predict()` fails, the real values are returned with risk `null`.

**Consequences.** The model does not beat the baseline (13.1 against 12.1), and I report that. Section 4 explains why.

**What I applied.** *Course material:* Google's *Rules of Machine Learning* (start simple and get the pipeline working before adding complexity; always compare with a baseline), Chip Huyen's *Designing Machine Learning Systems* (training-serving skew), and the Day 4 guidance on turning a prediction into a risk with a threshold and a sigmoid. *In AirBreda:* `model.pkl` baked into the image with pinned library versions, and one shared `features.py` for training and prediction.

---

## 4. Investigation: why the model did not beat the baseline

The test hours fell in an unusual period. On 27 November NO₂ doubled while traffic stayed the same, so I checked the weather for Breda (Open-Meteo, consistent with KNMI station Gilze-Rijen).

| Day | NO₂ average (max) | Traffic (veh/h) | Wind (km/h) | Air ceiling (m) |
|---|---|---|---|---|
| 25 Nov | 15.5 (22.4) | 3,244 | 19.0 | 454 |
| 26 Nov | 20.2 (31.7) | 2,815 | 13.3 | 403 |
| **27 Nov** | **32.1 (50.7)** | **2,798** | **8.8** | **265** |

The air ceiling (boundary-layer height) is how high the air near the ground can mix; a low ceiling traps exhaust. Hour by hour, NO₂ correlates **−0.66 with wind** and −0.38 with the air ceiling, but only **+0.24 with traffic**.

An offline experiment (`src/weather_experiment.py`) uses the same 71 hours and the same time-ordered test:

| Inputs | Error (MAE) | Explains | Against the baseline (12.1) |
|---|---|---|---|
| Traffic only (deployed) | 13.1 | 6 % | worse |
| Wind only | 10.3 | 44 % | better |
| **Traffic + wind** | **9.6** | **53 %** | **better** |
| Traffic + wind + air ceiling | 9.3 | 59 % | better |

**Conclusion.** Traffic adds a little NO₂ (about +1.5 µg/m³ per 1,000 vehicles per hour), but weather decides whether it builds up into an exceedance: each extra km/h of wind lowers NO₂ by about 1.4 µg/m³. **Limits:** only three days (one weather situation), correlation is not proof of cause, and the weather is model data rather than a measurement at the station. The deployed model stays traffic-only because the course defines `predict(traffic, hour)` and a live weather feed would add a failure point. The results are on the dashboard's Findings page.

---

## 5. Trade-offs

- **Storage:** I considered DynamoDB, object storage alone and a relational database. AirBreda produces about 96,000 rows per corridor per year, and its workloads are an indexed lookup (the latest reading) and a join (NO₂ with traffic per hour), so I chose RDS PostgreSQL for parsed readings and S3 for raw traffic files. The primary key made every write idempotent, which I verified when a repeated import created no duplicates. I gave up schemaless flexibility and effortless horizontal scaling, which I do not need even at ten stations over five years: an estimated 4.8 million rows, or about 0.5 GB.

- **Compute:** I considered a VM with cron, long-running Compose services on a VM, ECS on Fargate and Lambda. Because the ingestion jobs run for about one minute per hour, I chose one burstable `t3.micro` (about €7 per month for the instance) with one-shot containers, and added the dashboard as a third container rather than as a managed service, which would have cost an estimated €15–30 per month more. I gave up managed health-based replacement and scaling: the VM is a single point of failure that I operate myself, a cost that became visible when the NDW parse was killed for memory.

- **Messaging:** I considered direct database writes, a Redis list, Redis Streams and a managed topic. I implemented a Redis list with the database written first, so that a broker failure cannot lose data, and left it out of the deployed system because no component consumes the messages; in production, an SNS topic fanning out to SQS queues would serve several consumers. I gave up the decoupling a broker provides for future consumers, and accepted at-least-once rather than exactly-once delivery, so consumers must be idempotent.

- **Recovery:** I considered Backup & Restore, Pilot Light, Warm Standby and Active-Active. Because NO₂ backfills about 50 hours while NDW traffic cannot be recovered, the recovery point for traffic was the deciding factor, so I set a 99.5 % SLO (216 minutes per month) and chose Warm Standby as the target, with an RPO of about one hour at roughly €23 per month; Active-Active would add about €25–30 per month for availability the use case does not need. I gave up immediate protection: the standby has not been built, so the deployed system is effectively Backup & Restore.

---

## 6. Cloud provider rationale for the Municipality of Breda

- **What it gives us.** Every hour, the system collects air-quality measurements from the national monitoring network and traffic counts from the national road authority, stores them safely, and shows them on a web page anyone can open. AWS keeps the hardware running, makes automatic backups of the database, and allows us to start small and grow from one road junction to many without rebuilding everything. At normal prices the whole system costs less than about thirty euros a month, and during the trial it has cost nothing.

- **Why it suits a Dutch public organisation.** All data is stored in AWS's data centres in Ireland, inside the European Union, so it falls under European privacy law (the GDPR). The data itself is not personal: it consists of public measurements of air and traffic, not information about people. Access is strictly limited: only our own system and named developers can reach the database, and no passwords are stored in the program code.

- **What we would lose by switching.** Moving to another provider is possible, because AirBreda uses common building blocks, a standard database and ordinary data files, rather than features that only AWS offers. A move would still cost time: setting everything up again, testing it, and checking security once more. If the municipality required its data to remain physically in the Netherlands, a provider with a Dutch data centre, such as Microsoft's in the Amsterdam region, would be a better fit, and our design would carry over with modest effort.

**Value.** AWS gives the municipality a reliable, low-cost and secure home for public data within the EU, without binding it to one provider permanently.

---

## 7. Cost estimate

AWS eu-west-1, on-demand list prices, per month:

| Component | Current (1 corridor) | At 10 corridors | At 50 corridors |
|-----------|---------------------|-----------------|-----------------|
| **Compute (VM)** | €11: `t3.micro`, 16 GB disk, public IPv4 | €19: `t3.small`, 20 GB, public IPv4 | €34: `t3.medium`, 30 GB, public IPv4 |
| **Database** | €17: `db.t4g.micro`, 20 GB, public IPv4 | €25: `db.t4g.small`, 20 GB | €56: `db.t4g.small` Multi-AZ, 50 GB |
| **Object storage** | €1 | €7 | €36 (≈ €1 with hourly caching) |
| **Total** | **€29** | **€51** | **€126** |

- **Basis:** AWS Pricing Calculator (calculator.aws) and on-demand rates for eu-west-1: EC2 `t3.micro` $0.0114/h, `t3.small` $0.0228/h, `t3.medium` $0.0456/h; RDS `db.t4g.micro` ≈ $0.018/h and `db.t4g.small` $0.036/h (doubled for Multi-AZ); public IPv4 $0.005/h per address; S3 $0.023 per GB-month, $0.005 per 1,000 PUT and $0.0004 per 1,000 GET requests; converted at approximately €0.86 per US$.
- **Actual spend: €0.** The account runs on AWS's free plan; credits pay the usage (October's first deployment used about $20 of them), with about $140 of credit left.
- **S3 cost is driven by requests, not storage.** The data stays small (about 10 MB of CSV files per corridor per year), but an open dashboard re-reads up to 28 objects per minute; caching the latest complete hour would reduce this by a factor of about 60.

**Is a single VM still the right choice?** At **10 corridors, yes**: a `t3.small` with 2 GiB of memory can run ingestion for 40 sites and the dashboard, provided the NDW feed is parsed once for all sites. At **50 corridors, no**: one machine would collect data for the entire municipality, so a single failure would stop all collection and break the 99.5 % SLO. Ingestion should then move to scheduled managed containers, and the dashboard to at least two instances behind a load balancer (about €20 per month more).

---

## 8. Reflection and future improvements

### 8.1 The decision I am least confident in

Running all three containers on one VM. It is the right size for one corridor, but the NDW parse was killed by the out-of-memory killer without a log line, and while that happens, collection and the dashboard share one point of failure. Swap fixed the symptom and the VM then collected 67 of 67 hours, but three days do not show how much headroom remains. To become confident I would need weeks of memory and runtime measurements per run, how often runs fail and how long recovery takes, and how much downtime the municipality would accept.

### 8.2 What a full year of data would change

The features would change most: wind, the air ceiling, temperature, weekday against weekend and the previous hour's NO₂, because my investigation shows weather explains far more than traffic. The evaluation would keep the time-ordered split, but train on earlier months and test on later ones so every season appears. Weekends and holidays would also show whether lower traffic really lowers NO₂ when the weather is the same. Only then would a comparison with gradient-boosted trees be fair, and I would keep the linear model unless the alternative clearly wins on unseen months.

### 8.3 The first production improvement

Infrastructure as Code with a CI/CD pipeline. Almost every problem I met was an environmental difference that a person had to notice: a missing cron package, a role that had to be attached, memory that was too small. Described in Terraform and deployed by a pipeline, the environment becomes reviewable and can be recreated in minutes. With the environment in code, the Warm Standby from ADR-003 could be created from the same files in a second region instead of being a manual project. Least privilege, a fixed address and SSH restricted to my own IPs are already in place.

### 8.4 Future improvements

1. **Add weather to the live model.** A third hourly job stores wind and the air ceiling in the database, so the model reads them without a live API call.
2. **Collect weeks to months of data and retrain on a schedule**, with the same time-ordered test.
3. **Measure traffic over the whole hour.** Sample every 10–15 minutes and stream the NDW file instead of loading it into memory at once.
4. **Monitoring and alerts.** An alarm when `/health` reports stale data, and the SLO tracked automatically.
5. **Infrastructure as Code and CI/CD,** plus S3 versioning, HTTPS and a private database.

---

## 9. Conclusion

AirBreda demonstrates an end-to-end cloud architecture for collecting, storing, processing and presenting environmental and traffic data: two sources with different recoverability, idempotent storage in RDS and S3, scheduled ingestion with explicit data-quality handling, offline model training with served inference, and a dashboard and API, on a deliberately small AWS deployment that collected every hour for three days.

A working pipeline is not the same as a validated result. The traffic-only model does not beat a simple baseline on later, unseen hours, and the investigation shows why: traffic contributes a small, stable amount of NO₂, but weather decides whether it becomes an exceedance. AirBreda is a functional and honestly evaluated proof of concept, not yet a production municipal platform.

---

## References

- Amazon Web Services. *Amazon EC2 instance types* and *Burstable performance instances*. https://aws.amazon.com/ec2/instance-types/
- Kleppmann, M. (2017). *Designing Data-Intensive Applications*. O'Reilly. And: *Please stop calling databases CP or AP*. https://martin.kleppmann.com/2015/05/11/please-stop-calling-databases-cp-or-ap.html
- Google. *Rules of Machine Learning: Best Practices for ML Engineering*. https://developers.google.com/machine-learning/guides/rules-of-ml
- Google. *The Site Reliability Workbook: Implementing SLOs*. https://sre.google/workbook/implementing-slos/
- RIVM. *Luchtmeetnet open API*. https://api-docs.luchtmeetnet.nl/
- NDW. *Open data: snelheden en intensiteiten*. https://docs.ndw.nu/producten/snelhedenenintensiteiten/
- Open-Meteo. *Historical Forecast API* (hourly weather for Breda). https://open-meteo.com/en/docs/historical-forecast-api
- World Health Organization (2021). *WHO global air quality guidelines*. https://www.who.int/publications/i/item/9789240034228

<!-- Mermaid diagrams on GitHub Pages -->
<script type="module">
  import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs";
  document.querySelectorAll("pre > code.language-mermaid").forEach((code) => {
    const div = document.createElement("div");
    div.className = "mermaid";
    div.textContent = code.textContent;
    code.parentElement.replaceWith(div);
  });
  mermaid.initialize({ startOnLoad: false, theme: "neutral" });
  await mermaid.run();
</script>
