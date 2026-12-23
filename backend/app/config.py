"""
app/config.py — Analytiq backend configuration.
All values overridable via environment variables (.env supported).
"""
import logging
from typing import Optional

from pydantic_settings import BaseSettings
from pydantic import Field

logger = logging.getLogger(__name__)


class AppConfig(BaseSettings):
    # ── LLM providers ────────────────────────────────────
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    llm_model: str = "llama-3.3-70b-versatile"
    # Both of these were already-deprecated/shut-down models as of this
    # update — gemini-2.0-flash retired June 1, 2026, text-embedding-004
    # retired January 14, 2026. Any real GEMINI_API_KEY would have been
    # getting hard 404s from Google for every single call. Current GA
    # (generally available, production) replacements as of Aug 2026:
    gemini_model: str = "gemini-3.6-flash"
    gemini_embed_model: str = "gemini-embedding-001"
    # Base URLs are configurable because these all move: a provider
    # changes path, or a client fronts one with their own gateway. The
    # defaults are the vendors' current public endpoints.
    groq_base_url: str = Field(default="https://api.groq.com/openai",
                               alias="GROQ_BASE_URL")

    # ── Open-source / free-tier providers ────────────────
    # All three speak the OpenAI dialect, so they share one adapter in
    # ai/providers.py and differ only in these rows. Each has a free
    # tier that serves openly-licensed weights (Llama, Qwen, DeepSeek,
    # Gemma), which is what makes running this app cost nothing.
    openrouter_api_key: str = Field(default="", alias="OPENROUTER_API_KEY")
    # The `:free` suffix is not decoration — it selects OpenRouter's
    # no-cost pool. Drop it and the same slug bills.
    openrouter_model: str = Field(
        default="meta-llama/llama-3.3-70b-instruct:free",
        alias="OPENROUTER_MODEL")
    openrouter_base_url: str = Field(default="https://openrouter.ai/api",
                                     alias="OPENROUTER_BASE_URL")

    cerebras_api_key: str = Field(default="", alias="CEREBRAS_API_KEY")
    cerebras_model: str = Field(default="llama-3.3-70b", alias="CEREBRAS_MODEL")
    cerebras_base_url: str = Field(default="https://api.cerebras.ai",
                                   alias="CEREBRAS_BASE_URL")

    together_api_key: str = Field(default="", alias="TOGETHER_API_KEY")
    together_model: str = Field(
        default="meta-llama/Llama-3.3-70B-Instruct-Turbo-Free",
        alias="TOGETHER_MODEL")
    together_base_url: str = Field(default="https://api.together.xyz",
                                   alias="TOGETHER_BASE_URL")

    # ── Task routing ─────────────────────────────────────
    # Which provider gets first refusal on which kind of work, and the
    # order everything else falls back through. Both are plain strings
    # so a deployment can re-route without a code change:
    #   LLM_ROUTING="executive_summary=gemini,narrative=groq"
    #   LLM_PROVIDER_ORDER="groq,openrouter,cerebras,gemini,local"
    # A provider named here that isn't configured is skipped, not an
    # error — that is what makes a half-configured deployment work.
    llm_routing: str = Field(default="", alias="LLM_ROUTING")
    llm_provider_order: str = Field(
        default="groq,openrouter,cerebras,together,gemini,local",
        alias="LLM_PROVIDER_ORDER")

    llm_temperature: float = 0.0
    llm_max_tokens: int = 2048
    llm_timeout_sec: int = 20
    llm_max_retries: int = 3

    # ── Retrieval models ─────────────────────────────────
    # Were hardcoded in rag/vector_store.py and rag/retrieval.py. Neither
    # is a generative model, so neither belongs in the task registry —
    # but both change results, so neither should be a literal buried in
    # a call site either.
    embed_local_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        alias="EMBED_LOCAL_MODEL")
    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        alias="RERANKER_MODEL")

    # ── Local / open-source model ────────────────────────
    # Any OpenAI-compatible endpoint: Ollama, llama.cpp's server, vLLM,
    # LM Studio. Point LOCAL_LLM_URL at the base (e.g.
    # http://localhost:11434) and name the model you have pulled.
    #
    # Model choice is the client's, but for narrative work over tabular
    # findings an instruction-tuned model in the 7-14B class is enough on
    # a laptop, and a 30B+ one is noticeably better on a workstation with
    # the memory for it. The app never depends on the model: the domain
    # engines write their findings themselves and the LLM only adds prose.
    local_llm_url: str = Field(default="", alias="LOCAL_LLM_URL")
    # Gemma is the default because it is openly licensed, ships in sizes
    # that run on a laptop as well as a workstation, and is instruction-
    # tuned for exactly this kind of work — turning computed figures into
    # a paragraph. Set LOCAL_LLM_MODEL to whatever tag you have actually
    # pulled; this default only saves naming it when it matches.
    local_llm_model: str = Field(default="gemma3:12b", alias="LOCAL_LLM_MODEL")
    local_llm_timeout_sec: int = Field(default=120, alias="LOCAL_LLM_TIMEOUT")
    # When on, no client data may be sent to a third-party API. Cloud
    # calls are refused rather than skipped, so a misconfiguration is
    # visible immediately instead of showing up as slightly worse prose.
    llm_privacy_mode: bool = Field(default=False, alias="LLM_PRIVACY_MODE")

    # ── What this server can take ────────────────────────
    # The largest file it reads and the longest table it holds. Plans
    # are cut to fit these, so nobody is sold more than the machine can
    # do (plans.as_served). Raise them together with its memory: a table
    # takes many times the size of the file it came from.
    max_file_mb: int = Field(default=200, ge=1)
    max_rows: int = Field(default=1_000_000, ge=1000)
    max_media_mb: int = 100          # images / video / documents for RAG

    # ── Knowledge base limits ────────────────────────────
    # A knowledge base is held in memory and rewritten to disk on every
    # ingest, so it cannot be allowed to grow without bound: one user
    # uploading a library of PDFs would take the process down for
    # everyone. These are per-owner and enforced at ingest with an error
    # that says which limit was hit, rather than by silent truncation.
    rag_max_kbs_per_owner: int = Field(default=25, alias="RAG_MAX_KBS")

    # Warehouse connections are made by the SERVER to a host the CLIENT
    # names, which is the shape of every SSRF. Loopback and link-local
    # are refused always — nothing a client legitimately analyses lives
    # on the app server's own loopback, and 169.254.169.254 is the cloud
    # metadata endpoint that hands out instance credentials. Private
    # ranges depend on who is asking. For colleagues, a warehouse inside
    # the deployment's own VPC is the normal case; for strangers who
    # signed up five minutes ago it is somebody else's network. So,
    # unless this is set, they are open until sign-up is.
    warehouse_allow_private_hosts: Optional[bool] = Field(
        default=None, alias="WAREHOUSE_ALLOW_PRIVATE_HOSTS")
    rag_max_files_per_kb: int = Field(default=100, alias="RAG_MAX_FILES")
    rag_max_chunks_per_kb: int = Field(default=8000, alias="RAG_MAX_CHUNKS")
    max_rows_preview: int = 100_000
    max_rows_llm_context: int = 50
    max_cols_llm_context: int = 20

    # ── Storage ──────────────────────────────────────────
    data_dir: str = Field(default="./data", alias="DATA_DIR")

    # Object storage for generated reports. DATA_DIR on a container
    # platform is scratch: it survives a request, not a deploy. Share
    # links, scheduled delivery and background jobs all exist so a
    # report outlives the request that made it, and a disk that does not
    # outlive the process undoes all three. Set S3_BUCKET and artifacts
    # move to an S3-compatible bucket — AWS, Cloudflare R2, Backblaze,
    # MinIO all speak it. Left unset, behaviour is exactly as before.
    s3_bucket: str = Field(default="", alias="S3_BUCKET")
    s3_prefix: str = Field(default="", alias="S3_PREFIX")
    # R2 and MinIO need this; AWS does not.
    s3_endpoint_url: str = Field(default="", alias="S3_ENDPOINT_URL")
    s3_region: str = Field(default="", alias="S3_REGION")
    data_ttl_days: int = Field(default=30, alias="DATA_TTL_DAYS")
    cleanup_interval_hours: int = Field(default=6, alias="CLEANUP_INTERVAL_HOURS")

    # ── App meta ─────────────────────────────────────────
    app_name: str = "Analytiq"
    app_version: str = "2.0.0"
    # Empty by default, which means no cross-origin access at all.
    #
    # That costs nothing: in development Vite proxies /api to the backend,
    # so the browser only ever talks to the Vite origin, and in production
    # FastAPI serves the built frontend itself. The app's own UI is
    # same-origin in both, and same-origin needs no CORS headers.
    #
    # It closes something real. Unset APP_ADMIN_KEY with no accounts yet
    # is single-user open mode — no authentication on any route — so a
    # wildcard meant any page the operator happened to visit could read
    # every dataset on their machine and send it anywhere. Somebody
    # putting this API behind a separate front end names that origin.
    cors_origins: str = Field(default="", alias="CORS_ORIGINS")

    # ── Auth ─────────────────────────────────────────────
    # APP_ADMIN_KEY gates account management (POST /api/admin/*): creating
    # and removing client accounts. Each client then logs in with their own
    # username/password (POST /api/auth/login) and gets a token scoped to
    # only their own data. Unset APP_ADMIN_KEY *and* no accounts created yet
    # → single-user open dev mode (unchanged from before), so local
    # development and the test suite keep working with zero setup.
    # APP_PASSWORD is accepted as a fallback name for API_ADMIN_KEY so
    # existing single-workspace deployments don't need to change their env
    # immediately — but every client now needs their own account either way.
    app_admin_key: str = Field(default="", alias="APP_ADMIN_KEY")
    app_password: str = Field(default="", alias="APP_PASSWORD")
    app_secret: str = Field(default="", alias="APP_SECRET")
    token_ttl_days: int = Field(default=30, alias="TOKEN_TTL_DAYS")

    # ── Signup and billing ───────────────────────────────
    # Self-signup is OFF unless a deployment asks for it. The default has
    # to be the safe one: a self-hosted instance that quietly accepted
    # strangers would be a hole its operator never opened, and the cost
    # of the other mistake is one environment variable.
    signup_enabled: bool = Field(default=False, alias="SIGNUP_ENABLED")

    # The plan a self-signup lands on.
    signup_plan: str = Field(default="free", alias="SIGNUP_PLAN")

    # Stripe. Absent, checkout is simply unavailable and every account
    # keeps whatever plan it already has — billing is a way to CHANGE a
    # plan, never the thing that grants one, so an outage at Stripe must
    # not lock a paying customer out of their own data.
    stripe_secret_key: str = Field(default="", alias="STRIPE_SECRET_KEY")
    stripe_webhook_secret: str = Field(default="",
                                       alias="STRIPE_WEBHOOK_SECRET")
    # plan=price_id pairs, e.g. "solo=price_123,practice=price_456"
    stripe_prices: str = Field(default="", alias="STRIPE_PRICES")
    billing_return_url: str = Field(default="", alias="BILLING_RETURN_URL")

    @property
    def effective_admin_key(self) -> str:
        return self.app_admin_key or self.app_password

    @property
    def is_metered(self) -> bool:
        """Whether accounts are subject to plan ceilings.

        A deployment is metered once it invites strangers — which is
        exactly what turning signup on means. Before that it is somebody
        running the tool for their own clients, and capping their own
        container serves nobody.
        """
        return bool(self.signup_enabled)

    @property
    def private_warehouses_allowed(self) -> bool:
        if self.warehouse_allow_private_hosts is not None:
            return self.warehouse_allow_private_hosts
        return not self.signup_enabled

    @property
    def stripe_configured(self) -> bool:
        return bool(self.stripe_secret_key and self.stripe_price_map)

    @property
    def stripe_live(self) -> bool:
        """Whether the key in use charges real cards. (sk_live_, rk_live_)"""
        return "_live_" in self.stripe_secret_key

    @property
    def stripe_price_map(self) -> dict:
        """{plan_key: stripe_price_id} parsed from STRIPE_PRICES."""
        out = {}
        for pair in str(self.stripe_prices or "").split(","):
            if "=" not in pair:
                continue
            plan, _, price = pair.partition("=")
            plan, price = plan.strip().lower(), price.strip()
            if plan and price:
                out[plan] = price
        return out

    model_config = {
        "extra": "ignore",
        "populate_by_name": True,
        "env_file": ".env",
    }


config = AppConfig()
