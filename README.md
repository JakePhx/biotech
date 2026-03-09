# 🧬 Aging Cure AI Agent System

An autonomous multi-agent AI research platform that runs biomedical simulations, searches live clinical trial databases, and synthesizes findings into cure hypotheses for aging-related diseases.

---

## Overview

The system runs **10 parallel AI agents** continuously. Each agent executes a different prediction model or simulation. A central **General Agent** aggregates all findings using **Google Gemini on Vertex AI**, scores confidence of cure hypotheses, and surfaces results on a live Streamlit dashboard.

Live data is pulled from **ClinicalTrials.gov** and **PubMed / NCBI** in real time.

---

## Architecture

| Component | Technology | Port |
|-----------|-----------|------|
| Agent System | Python 3.11 + Docker | 9090 |
| Dashboard | Streamlit | 8501 |
| Redis | Redis 7 (message bus) | 6379 |
| Prometheus | Metrics | 9091 |
| AI Engine | Google Gemini via Vertex AI | — |

---

## The 10 Simulation Agents

| Agent | Script | Task |
|-------|--------|------|
| agent_000 | sim_000 | Core aging: NAD+, senolytics, mTOR |
| agent_001 | 21_MIMIC_III_Mortality_Prediction.py | In-hospital mortality (XGBoost) |
| agent_002 | 22_Psilocybin_HeartRate_Prediction.py | Psilocybin cardiac safety |
| agent_003 | 23_Toxicity_Prediction.py | Compound toxicity screening |
| agent_004 | 24_Clinical_Trial_Outcome_Prediction.py | Trial success prediction |
| agent_005 | 25_Framingham_CHD_Prediction.py | 10-year CHD risk |
| agent_006 | 26_Bells_Palsy_Recovery_Prediction.py | Recovery RCT prediction |
| agent_007 | 27_COVID_Trial_Success_Prediction.py | COVID trial success v1 |
| agent_008 | 28_COVID_Trial_Success_Prediction_v2.py | COVID trial success v2 |
| agent_009 | 29_Adverse_Event_Prediction.py | Adverse event risk |

---

## Prerequisites

- Docker Desktop (Windows/Mac) or Docker Engine (Linux)
- Docker Compose v2+
- Google Cloud project with **Vertex AI API enabled**
- Service account JSON key with **Vertex AI User** role

---

## Setup

### 1. Clone the repository

```bash
git clone https://gitlab.com/your-org/aging-cure-agents.git
cd aging-cure-agents
```

### 2. Add your service account key

Create a `credentials/` folder and add your Google Cloud service account key:

```
credentials/
  service-account.json   ← your key file here
```

To get this file:
1. Go to [console.cloud.google.com](https://console.cloud.google.com)
2. **IAM & Admin → Service Accounts → Create Service Account**
3. Grant role: **Vertex AI User**
4. **Keys tab → Add Key → Create new key → JSON**
5. Download and rename to `service-account.json`

> ⚠️ This file is in `.gitignore` — it will never be committed to git.

### 3. Configure environment

```bash
cp .env.example .env
```

Edit `.env` with your real values:

```env
LLM_PROVIDER=vertex
GOOGLE_CLOUD_PROJECT=your-actual-project-id
VERTEX_LOCATION=us-central1
GEMINI_MODEL=gemini-2.5-pro
GOOGLE_APPLICATION_CREDENTIALS=/app/credentials/service-account.json
```

### 4. Generate datasets (first time only)

```bash
python agents/generate_all_datasets.py
```

### 5. Start the system

```bash
docker compose up --build -d
```

### 6. Open the dashboard

```
http://localhost:8501
```

---

## Configuration

Key settings in `config/settings.yaml`:

| Setting | Default | Description |
|---------|---------|-------------|
| `llm.provider` | `vertex` | vertex / google-genai / mock |
| `llm.model` | `gemini-2.5-pro` | Gemini model |
| `cure_confidence_threshold` | `0.75` | Min score to emit a Cure Finding |
| `cure_confidence_use_llm` | `true` | Use AI to score plausibility |

---

## Monitoring

| URL | Purpose |
|-----|---------|
| `http://localhost:8501` | Live dashboard |
| `http://localhost:9091` | Prometheus metrics |
| `http://localhost:9090/health` | Health check |

---

## Project Structure

```
aging-cure-agents/
├── agents/          — 9 simulation scripts + datasets
├── src/             — Core system (agents, LLM, memory, resilience)
├── dashboard/       — Streamlit dashboard
├── config/          — settings.yaml
├── simulations/     — JSON configs mapping agents to scripts
├── credentials/     — GCP service account key (gitignored)
├── data/            — Runtime data (gitignored)
├── docker-compose.yml
├── Dockerfile
└── .env             — Secrets (gitignored)
```

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `GOOGLE_CLOUD_PROJECT not set` | Add to `.env` |
| `403 Permission denied` | Add Vertex AI User role to service account |
| `credentials not found` | Check `credentials/service-account.json` exists |
| `429 RESOURCE_EXHAUSTED` | Upgrade GCP quota or switch model |
| Dashboard shows 0 agents | Run `docker ps` — all 4 containers must be running |
| `clinical_trials.csv not found` | Run `python agents/generate_all_datasets.py` |

---

## Development Mode (No Vertex AI)

For local testing without a GCP account, use the free Google AI Studio API:

```env
LLM_PROVIDER=google-genai
GEMINI_API_KEY=your-key-from-aistudio.google.com
GEMINI_MODEL=gemini-2.0-flash-lite
```

---

*Private repository — All rights reserved.*
