"""
Application settings with pydantic-settings.
Load from config/settings.yaml and env vars.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _load_yaml(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        return {}
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class LLMSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    provider: str = "google-genai"  # google-genai | vertex | mock; use GOOGLE_CLOUD_PROJECT for vertex
    model: str = "gemini-2.5-pro"  # or gemini-1.5-flash for lower latency
    api_key_env: str = "OPENAI_API_KEY"  # unused for google-genai/vertex; kept for config compat
    timeout_seconds: int = 60
    max_retries: int = 3
    temperature: float = 0.3
    use_cache: bool = True
    cache_dir: str = "data/llm_cache"
    max_concurrent_calls: int = 4
    calls_per_minute: int = 20


class ClinicalTrialsGovSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    enabled: bool = True
    base_url: str = "https://clinicaltrials.gov/api/v2/studies"
    timeout_seconds: int = 30
    max_retries: int = 2


class PubMedSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    enabled: bool = True
    base_url: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    timeout_seconds: int = 30
    max_retries: int = 2
    api_key_env: str = "NCBI_API_KEY"
    tool: Optional[str] = None
    email: Optional[str] = None
    requests_per_second: float = 3.0
    backoff_min_seconds: float = 1.0
    backoff_max_seconds: float = 10.0
    cache_ttl_seconds: int = 86400
    cache_max_entries: int = 2048


class TavilySettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    enabled: bool = False
    api_key_env: str = "TAVILY_API_KEY"
    timeout_seconds: int = 30
    max_results: int = 5


class EUCTRegisterSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    enabled: bool = False
    base_url: str = "https://www.clinicaltrialsregister.eu/ctr-search/search"
    timeout_seconds: int = 30
    max_retries: int = 2


class ExternalAPISettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    clinical_trials_gov: ClinicalTrialsGovSettings = Field(default_factory=ClinicalTrialsGovSettings)
    pubmed: PubMedSettings = Field(default_factory=PubMedSettings)
    tavily: TavilySettings = Field(default_factory=TavilySettings)
    eu_ct_register: EUCTRegisterSettings = Field(default_factory=EUCTRegisterSettings)


class MemorySettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    backend: str = "json"
    path: str = "data/memory"
    general_knowledge_path: str = "data/general_knowledge.json"
    max_history_per_agent: int = 100


class ResilienceSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    circuit_breaker_failure_threshold: int = 5
    circuit_breaker_recovery_timeout: int = 60
    retry_stop_after_attempt: int = 3
    retry_wait_min_seconds: int = 1
    retry_wait_max_seconds: int = 10


class LoggingSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    level: str = "INFO"
    file: str | None = "logs/agent_system.log"
    json_format: bool = False
    correlation_id_header: str = "X-Correlation-ID"


class SystemSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    name: str = "Aging Cure AI Agent System"
    version: str = "2.0.0"
    max_simulations: int = 52
    initial_agent_count: int = 50


class GeneralAgentSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    poll_interval_seconds: int = 60
    report_aggregation_interval_seconds: int = 300
    cure_confidence_threshold: float = 0.75
    cure_confidence_use_llm: bool = False
    max_agents_cap: Optional[int] = Field(default=None, description="Maximum agents (None = unlimited)")
    tiered_aggregation_threshold: int = Field(default=12, description="Use tiered summarisation when report count exceeds this")
    tiered_aggregation_group_size: int = Field(default=10, description="Reports per tier-1 group in Mount Sinai pattern")


class PluginsSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    agent_dir: Optional[str] = Field(default=None, description="Directory of Python files defining custom simulation agent (Agent class or create_agent)")


class RAGSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    enabled: bool = False
    persist_dir: str = "data/rag_chroma"


class SimulationAgentSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    use_handoff_workflow: bool = True
    poll_interval_seconds: int = 30
    search_interval_seconds: int = 120
    poll_interval_min: int = 10
    poll_interval_max: int = 120


class DataSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    simulations_dir: str = "simulations"
    retrospective_count: int = 29
    blinded_count: int = 23
    schema_version: str = "1.0"
    validate_on_load: bool = True


class DeploymentSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    graceful_shutdown_timeout_seconds: int = 30
    supervisor_interval_seconds: int = Field(default=30, description="Health-check supervisor: ping agents and restart failed ones")
    notebook_timeout_seconds: int = Field(default=300, description="Timeout per notebook execution when using notebook agents")
    llm_startup_self_test: bool = Field(default=True, description="Run a one-time LLM probe before reporting /ready")
    llm_startup_fail_open: bool = Field(default=False, description="If true, mark ready even when LLM probe fails")


class NotificationsSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    cure_finding_webhook_urls: list[str] = Field(default_factory=list, description="POST CURE_FINDING to these URLs (Slack, etc.)")


class MetricsSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    enabled: bool = False
    port: int = 9090
    health_port: Optional[int] = Field(default=8080, description="Health/ready probe port; 0 = disabled")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_nested_delimiter="__", extra="ignore")

    system: SystemSettings = Field(default_factory=SystemSettings)
    general_agent: GeneralAgentSettings = Field(default_factory=GeneralAgentSettings)
    simulation_agent: SimulationAgentSettings = Field(default_factory=SimulationAgentSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    external_apis: ExternalAPISettings = Field(default_factory=ExternalAPISettings)
    memory: MemorySettings = Field(default_factory=MemorySettings)
    plugins: PluginsSettings = Field(default_factory=PluginsSettings)
    rag: RAGSettings = Field(default_factory=RAGSettings)
    resilience: ResilienceSettings = Field(default_factory=ResilienceSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    data: DataSettings = Field(default_factory=DataSettings)
    deployment: DeploymentSettings = Field(default_factory=DeploymentSettings)
    notifications: NotificationsSettings = Field(default_factory=NotificationsSettings)
    metrics: MetricsSettings = Field(default_factory=MetricsSettings)

    @classmethod
    def from_yaml(cls, config_path: Path) -> "Settings":
        raw = _load_yaml(config_path)
        kwargs: dict[str, Any] = {}
        for key in cls.model_fields:
            if key not in raw:
                continue
            val = raw[key]
            if val is None:
                continue
            field_info = cls.model_fields[key]
            ann = field_info.annotation
            if hasattr(ann, "model_validate") and isinstance(val, dict):
                try:
                    kwargs[key] = ann.model_validate(val)
                except Exception:
                    kwargs[key] = val
            else:
                kwargs[key] = val
        return cls(**kwargs)


def get_settings(config_path: Path | None = None) -> Settings:
    import os
    if config_path is None:
        config_path = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"
    settings = Settings.from_yaml(config_path) if config_path.exists() else Settings()
    # Allow env vars to override YAML so .env / docker-compose environment: stanzas work
    llm_provider = os.environ.get("LLM_PROVIDER", "").strip()
    if llm_provider:
        settings.llm.provider = llm_provider
    llm_model = os.environ.get("GEMINI_MODEL", "").strip()
    if llm_model:
        settings.llm.model = llm_model
    return settings
