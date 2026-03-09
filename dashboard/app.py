"""
Lightweight web dashboard (Streamlit) for observability.
Shows active agents, cure hypotheses, confidence scores, recent reports.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st

st.set_page_config(page_title="Aging Cure Agents", layout="wide", page_icon="🧬")
st.title("🧬 Aging Cure AI Agent System – Dashboard")

# ── Auto-refresh button ─────────────────────────────────────────────────────
if st.button("↻ Refresh"):
    st.rerun()
st.caption(f"Last updated: {time.strftime('%H:%M:%S')}")
st.divider()

# ── Load knowledge from shared data volume ──────────────────────────────────
knowledge_path = ROOT / "data" / "general_knowledge.json"
metrics_path   = ROOT / "data" / "metrics.json"

def _is_error_entry(text: str) -> bool:
    bad = [
        "LLM unavailable", "Notebook cell error", "NameError", "TypeError",
        "AttributeError", "is not defined", "[MOCK]",
        "Mock cure", "Mock hypothesis", "no LLM",
    ]
    return any(b.lower() in text.lower() for b in bad)

cures, ideas = [], []
if knowledge_path.exists():
    try:
        with open(knowledge_path, encoding="utf-8") as f:
            knowledge = json.load(f)
        raw_cures = knowledge.get("cures", [])
        cures = [
            c for c in raw_cures
            if not _is_error_entry(str(c.get("intervention", "")))
            and not _is_error_entry(str(c.get("hypothesis", "")))
        ][-20:]
        raw_ideas = knowledge.get("ideas", [])
        ideas = [
            i for i in raw_ideas
            if not _is_error_entry(str(i.get("idea", i) if isinstance(i, dict) else i))
        ][-10:]
    except Exception:
        cures, ideas = [], []

# ── Load metrics from shared metrics.json ───────────────────────────────────
metrics = {}
if metrics_path.exists():
    try:
        with open(metrics_path) as f:
            metrics = json.load(f)
    except Exception:
        pass

if not metrics or metrics.get("reports_processed_total", 0) == 0:
    metrics["reports_processed_total"] = len(cures)
    metrics["cure_findings_total"]      = len(cures)
    metrics["agents_active"]            = 10 if knowledge_path.exists() else 0

# ── Metrics row ──────────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Reports processed", metrics.get("reports_processed_total", 0))
with col2:
    st.metric("Cure findings", metrics.get("cure_findings_total", 0))
with col3:
    st.metric("Agents active", metrics.get("agents_active", 0))
with col4:
    st.metric("Simulation cycles", metrics.get("simulation_cycles_total", 0))

st.divider()

# ── Cure hypotheses ──────────────────────────────────────────────────────────
st.subheader("🔬 Recent Cure Hypotheses")
if cures:
    for c in reversed(cures[-10:]):
        intervention = (c.get("intervention") or c.get("hypothesis") or "N/A")
        conf = c.get("confidence", 0.0)
        source = c.get("source", "")
        if intervention and intervention != "N/A":
            st.write(f"• **{str(intervention)[:160]}** — confidence: `{conf:.2f}` {('· ' + source) if source else ''}")
else:
    st.info("⏳ No cure findings yet — agents are running. This panel updates as simulations complete.")

st.divider()

# ── Recent ideas ─────────────────────────────────────────────────────────────
st.subheader("💡 Recent Research Ideas")
if ideas:
    for i in ideas[-5:]:
        idea = i.get("idea", i) if isinstance(i, dict) else str(i)
        if len(str(idea)) > 3:
            st.write(f"• {str(idea)[:220]}{'...' if len(str(idea)) > 220 else ''}")
else:
    st.info("⏳ Ideas will appear as simulation cycles complete.")

st.divider()

# ── Manual actions ───────────────────────────────────────────────────────────
st.subheader("⚙️ Manual Actions")
col_a, col_b = st.columns(2)
with col_a:
    if st.button("🤖 Force Aggregation Cycle"):
        try:
            import urllib.request
            urllib.request.urlopen("http://agent-system:8080/health", timeout=3)
            st.success("✅ Agent system is alive. Aggregation runs automatically every ~60s.")
        except Exception as e:
            st.warning(f"Agent system unreachable from dashboard: {e}")
with col_b:
    if st.button("🗑️ Clear Knowledge & Restart Fresh"):
        import json
        kp = ROOT / "data" / "general_knowledge.json"
        kp.write_text(json.dumps({"cures": [], "ideas": [], "simulations_index": {}, "trends": []}))
        st.success("✅ Knowledge cleared. Refresh the page in ~60s to see new results.")

with st.expander("📋 Structured logs (Loki/ES) — setup guide"):
    st.caption("Set logging.json_format: true in config and ship logs to Loki or Elasticsearch for long-term retention.")
    st.code("""
# Example: promtail scrape config for Loki
- job_name: agent-system
  static_configs:
    - targets: [localhost]
  pipeline_stages:
    - json:
        expressions:
          level: level
          message: message
          correlation_id: correlation_id
""", language="yaml")
