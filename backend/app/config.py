"""
app/config.py — every setting of the backend, from the environment or a .env
file. backend/.env.example lists them.

Nothing else in the app reads a setting from the environment: what was read
there directly (the virus scanner's address, among others) did not see the
.env file and was ignored without a word when written in it.

A value that cannot be right stops the server when it starts, with the name
of the setting: a deployment then fails while somebody is looking, and a
host with health checks keeps the version before it running.
"""
import json
import logging
import re
from typing import Annotated, Literal
from zoneinfo import ZoneInfo

from pydantic import AliasChoices, Field, NonNegativeInt, PositiveInt, field_validator
from pydantic_settings import BaseSettings, NoDecode
from typing_extensions import NotRequired, TypedDict

logger = logging.getLogger(__name__)

# What costs credits (services/credits.py).
Charged = Literal["pdf_report", "health_report", "ml_train", "chat", "kb_answer", "kb_report",
                  "ai_reading"]


# What .env.example had in place of two keys. Copied as it was, it switched
# chat on with a key that every request failed with.
_NOT_A_KEY = {"gsk_your_key_here", "your_gemini_key_here"}


class Pack(TypedDict):
    """Credits on sale. Prices in the smallest unit: paise and cents."""
    id: Annotated[str, Field(min_length=1, max_length=64)]
    name: NotRequired[str]
    credits: PositiveInt
    inr: PositiveInt
    usd: PositiveInt


class AppConfig(BaseSettings):
    # ── LLM providers ────────────────────────────────────
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    # Anthropic Claude: asked first in chat, and for answers and reports from
    # a knowledge base. No report of a dataset uses any of these: the engines
    # write their findings themselves, from the figures.
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    claude_model: str = Field(default="claude-opus-5-5", alias="CLAUDE_MODEL")
    claude_timeout_sec: int = Field(default=90, alias="CLAUDE_TIMEOUT", ge=1)
    # Providers retire models a few times a year, and every request for a
    # retired one fails; the admin screen shows it. These can then be changed
    # without a new release. (llama-3.3-70b-versatile, the model here before,
    # was shut down by Groq on 16 August 2026.)
    llm_model: str = Field(default="openai/gpt-oss-120b",
                           validation_alias=AliasChoices("GROQ_MODEL", "LLM_MODEL"))
    gemini_model: str = Field(default="gemini-3.6-flash", alias="GEMINI_MODEL")
    gemini_embed_model: str = Field(default="gemini-embedding-001", alias="GEMINI_EMBED_MODEL")
    llm_temperature: float = 0.0
    llm_max_tokens: int = 2048
    llm_timeout_sec: int = 20
    llm_max_retries: int = 3

    # ── Local / open-source model ────────────────────────
    # Any OpenAI-compatible endpoint: Ollama, llama.cpp's server, vLLM,
    # LM Studio. Point LOCAL_LLM_URL at the base (e.g.
    # http://localhost:11434) and name the model you have pulled.
    #
    # It answers from a client's documents before any cloud provider is
    # asked, and in chat when none of those answers. An instruction-tuned
    # model in the 7-14B class is enough on a laptop; a 30B+ one is
    # noticeably better on a workstation with the memory for it.
    local_llm_url: str = Field(default="", alias="LOCAL_LLM_URL")
    # Gemma is the default because it is openly licensed and ships in sizes
    # that run on a laptop as well as a workstation. Set LOCAL_LLM_MODEL to
    # whatever tag you have actually pulled.
    local_llm_model: str = Field(default="gemma3:12b", alias="LOCAL_LLM_MODEL")
    local_llm_timeout_sec: int = Field(default=120, alias="LOCAL_LLM_TIMEOUT", ge=1)
    # When on, no client data may be sent to a third-party API. Cloud
    # calls are refused rather than skipped, so a misconfiguration is
    # visible immediately.
    llm_privacy_mode: bool = Field(default=False, alias="LLM_PRIVACY_MODE")

    # ── Upload limits ────────────────────────────────────
    # 50 MB by default: a 59 MB file was measured at 1 GB of memory while it
    # loads, so the old 200 MB limit needed about 3 GB the server did not
    # have. Raise MAX_FILE_MB only with the memory to match (about 20 MB of
    # RAM per MB of file, on top of 700 MB for the app).
    max_file_mb: int = Field(default=50, alias="MAX_FILE_MB", ge=1)
    # Images, video and documents for a knowledge base.
    max_media_mb: int = Field(default=100, alias="MAX_MEDIA_MB", ge=1)
    # The longest table accepted (engines/data_validator.py), and how much an
    # Excel or Word file may unpack to (services/upload_guard.py).
    max_rows: int = Field(default=2_000_000, alias="MAX_ROWS", ge=2)
    max_unzipped_mb: int = Field(default=1024, alias="MAX_UNZIPPED_MB", ge=1)
    # ClamAV's daemon, to scan every upload: a host and port, or a socket.
    clamd_host: str = Field(default="", alias="CLAMD_HOST")
    clamd_port: int = Field(default=3310, alias="CLAMD_PORT", ge=1, le=65535)
    clamd_socket: str = Field(default="", alias="CLAMD_SOCKET")
    clamd_timeout_sec: float = Field(default=60, alias="CLAMD_TIMEOUT", gt=0)

    # ── Memory ───────────────────────────────────────────
    # What the datasets and knowledge bases used last may take, kept ready
    # so that the next page does not read them from disk again.
    dataset_mem_mb: int = Field(default=768, alias="DATASET_MEM_MB", ge=0)
    rag_mem_mb: int = Field(default=256, alias="RAG_MEM_MB", ge=0)

    # ── Knowledge base limits ────────────────────────────
    # A knowledge base is held in memory and rewritten to disk on every
    # ingest, so it cannot be allowed to grow without bound: one user
    # uploading a library of PDFs would take the process down for
    # everyone. These are per-owner and enforced at ingest with an error
    # that says which limit was hit, rather than by silent truncation.
    rag_max_kbs_per_owner: int = Field(default=25, alias="RAG_MAX_KBS", ge=0)
    rag_max_files_per_kb: int = Field(default=100, alias="RAG_MAX_FILES", ge=0)
    rag_max_chunks_per_kb: int = Field(default=8000, alias="RAG_MAX_CHUNKS", ge=0)
    max_rows_preview: int = 100_000
    max_rows_llm_context: int = 50
    max_cols_llm_context: int = 20

    # ── Running more than one server (services/db.py, services/blobs.py) ──
    # Unset: one server, everything in files under DATA_DIR. Set, every
    # server shares accounts, credits, payments, invoices and throttles
    # through this database: postgresql://user:password@host:5432/db for
    # servers on several machines, sqlite:////path/app.db for several
    # workers on one machine. Copy an existing single server's records in
    # with `python -m app.migrate` (docs/OPERATIONS.md).
    database_url: str = Field(default="", alias="DATABASE_URL")
    db_pool_size: int = Field(default=5, alias="DB_POOL_SIZE", ge=1)
    # Uploaded data, knowledge bases and report PDFs in S3-compatible
    # storage (AWS S3, Cloudflare R2, Backblaze B2, MinIO), which every
    # server reads. Needs DATABASE_URL. Without a bucket they stay under
    # DATA_DIR, which every server must then mount.
    s3_bucket: str = Field(default="", alias="S3_BUCKET")
    s3_endpoint_url: str = Field(default="", alias="S3_ENDPOINT_URL")   # R2, B2, MinIO
    s3_region: str = Field(default="", alias="S3_REGION")
    s3_access_key_id: str = Field(default="", alias="S3_ACCESS_KEY_ID")
    s3_secret_access_key: str = Field(default="", alias="S3_SECRET_ACCESS_KEY")
    s3_prefix: str = Field(default="", alias="S3_PREFIX")              # e.g. "analytiq/"

    # ── Storage ──────────────────────────────────────────
    data_dir: str = Field(default="./data", alias="DATA_DIR")
    data_ttl_days: int = Field(default=30, alias="DATA_TTL_DAYS", ge=0)
    cleanup_interval_hours: int = Field(default=6, alias="CLEANUP_INTERVAL_HOURS", ge=1)

    # ── Limits (services/limits.py) ──────────────────────
    # Uploads, reports and model training that run at once; the rest queue
    # for up to HEAVY_JOB_WAIT seconds, then are told the server is busy.
    max_heavy_jobs: int = Field(default=2, alias="MAX_HEAVY_JOBS", ge=1)
    heavy_job_wait_sec: int = Field(default=90, alias="HEAVY_JOB_WAIT", ge=0)
    # Pictures, videos, documents for a knowledge base and files fetched from
    # a link that are worked on at once. They mostly wait for an AI model or
    # another server, holding up to MAX_MEDIA_MB each, so they are counted
    # apart from the jobs above.
    max_media_jobs: int = Field(default=3, alias="MAX_MEDIA_JOBS", ge=1)
    # Per client. 0 disables a limit.
    max_storage_mb_per_owner: int = Field(default=1024, alias="MAX_STORAGE_MB", ge=0)
    max_datasets_per_owner: int = Field(default=50, alias="MAX_DATASETS", ge=0)
    # Uploads stop while the data disk has less than this free.
    min_free_disk_mb: int = Field(default=300, alias="MIN_FREE_DISK_MB", ge=0)
    # API requests per caller per minute (0 = unlimited).
    rate_limit_per_minute: int = Field(default=300, alias="RATE_LIMIT_PER_MINUTE", ge=0)
    # The header that holds the visitor's address, for a host whose proxies
    # services/callers.py does not recognise. The admin screen shows what the
    # app takes your own address to be; if that is wrong, set this.
    client_ip_header: str = Field(default="", alias="CLIENT_IP_HEADER")
    # Shown to clients on error screens and the account page.
    support_email: str = Field(default="", alias="SUPPORT_EMAIL")
    # The address clients reach the app at (https://analytics.example.com):
    # used in emailed links, report links and the Claude connector address.
    # Render and Railway say what it is; elsewhere emails need it set.
    public_url: str = Field(default="", alias="APP_PUBLIC_URL")
    # A snapshot of all data every this many hours, kept on the data disk
    # (0 = off), and how many to keep.
    backup_every_hours: float = Field(default=24, alias="BACKUP_EVERY_HOURS", ge=0)
    backup_keep: int = Field(default=3, alias="BACKUP_KEEP", ge=1)
    # Unexpected errors are posted here ({"text": ...}: Slack, Discord
    # "/slack" and Teams-style incoming webhooks all accept it).
    alert_webhook_url: str = Field(default="", alias="ALERT_WEBHOOK_URL")

    # ── Credits and payments (services/credits.py, billing.py) ──
    # Free credits every account gets each day; they renew at midnight in
    # CREDITS_TIMEZONE and do not carry over. Bought credits never expire.
    free_daily_credits: int = Field(default=5, alias="FREE_DAILY_CREDITS", ge=0)
    credits_timezone: str = Field(default="Asia/Kolkata", alias="CREDITS_TIMEZONE")
    # JSON with what an action costs instead, e.g. {"pdf_report": 3, "chat": 0}.
    credit_costs: Annotated[dict[Charged, NonNegativeInt], NoDecode] = Field(
        default={}, alias="CREDIT_COSTS")
    # Free credits a day shared by every account that signed up from one
    # network (/24): opening more accounts from one place gains nothing.
    # 0 turns the pool off. Accounts an admin made are not counted.
    free_credits_per_network: int = Field(default=30, alias="FREE_CREDITS_PER_NETWORK", ge=0)
    # Cloudflare Turnstile on the sign-up form (free; dash.cloudflare.com):
    # stops scripts creating accounts. Both keys switch it on.
    turnstile_site_key: str = Field(default="", alias="TURNSTILE_SITE_KEY")
    turnstile_secret: str = Field(default="", alias="TURNSTILE_SECRET")
    # Comma-separated usernames that are never charged (e.g. your own).
    free_users: str = Field(default="", alias="FREE_USERS")
    # What is on sale, as a JSON list. A mistake in it once put the packs
    # below on sale instead, at prices the operator had not chosen.
    credit_packs: Annotated[list[Pack], NoDecode] = Field(alias="CREDIT_PACKS", min_length=1, default=[
        {"id": "starter", "name": "Starter", "credits": 50, "inr": 19900, "usd": 500},
        {"id": "pro", "name": "Pro", "credits": 150, "inr": 49900, "usd": 1200},
        {"id": "business", "name": "Business", "credits": 600, "inr": 149900, "usd": 3500}])
    # Anyone may create an account (and gets the free daily credits).
    signup_enabled: bool = Field(default=True, alias="SIGNUP_ENABLED")
    # Razorpay: cards, UPI, netbanking and wallets, charged in INR.
    razorpay_key_id: str = Field(default="", alias="RAZORPAY_KEY_ID")
    razorpay_key_secret: str = Field(default="", alias="RAZORPAY_KEY_SECRET")
    razorpay_webhook_secret: str = Field(default="", alias="RAZORPAY_WEBHOOK_SECRET")
    # Stripe Checkout. STRIPE_CURRENCY "usd" uses the USD pack prices, "inr"
    # the INR ones.
    stripe_secret_key: str = Field(default="", alias="STRIPE_SECRET_KEY")
    stripe_webhook_secret: str = Field(default="", alias="STRIPE_WEBHOOK_SECRET")
    stripe_currency: Literal["usd", "inr"] = Field(default="usd", alias="STRIPE_CURRENCY")
    # PayPal Checkout (Orders v2), charged in USD.
    paypal_client_id: str = Field(default="", alias="PAYPAL_CLIENT_ID")
    paypal_client_secret: str = Field(default="", alias="PAYPAL_CLIENT_SECRET")
    paypal_mode: Literal["sandbox", "live"] = Field(default="sandbox", alias="PAYPAL_MODE")

    # Shown on the public Contact, Terms, Privacy and Refund pages. Payment
    # providers check these pages before switching an account on, so set
    # them to the registered business name and address.
    business_name: str = Field(default="", alias="BUSINESS_NAME")
    business_address: str = Field(default="", alias="BUSINESS_ADDRESS")
    business_phone: str = Field(default="", alias="BUSINESS_PHONE")

    # Outgoing email (services/emails.py): verification, password reset,
    # receipts. Any SMTP server; port 465 uses SSL, others STARTTLS.
    smtp_host: str = Field(default="", alias="SMTP_HOST")
    smtp_port: int = Field(default=587, alias="SMTP_PORT", ge=1, le=65535)
    smtp_user: str = Field(default="", alias="SMTP_USER")
    smtp_password: str = Field(default="", alias="SMTP_PASSWORD")
    smtp_from: str = Field(default="", alias="SMTP_FROM")
    # Encrypt with STARTTLS on ports other than 465. Turn off only for a
    # relay on the same machine or private network that does not offer it.
    smtp_starttls: bool = Field(default=True, alias="SMTP_STARTTLS")
    # With email set up, a new sign-up gets free credits only once its
    # address is confirmed.
    require_email_verification: bool = Field(default=True, alias="REQUIRE_EMAIL_VERIFICATION")

    # Invoices (services/invoices.py). With GSTIN set, INR purchases get a
    # tax invoice showing the GST included in the price at GST_RATE, split by
    # the State the buyer gives before paying; without it, a receipt. Have
    # your CA check the rate, the SAC and one invoice.
    gstin: str = Field(default="", alias="GSTIN")
    gst_rate: float = Field(default=18.0, alias="GST_RATE", ge=0, le=100)
    invoice_sac: str = Field(default="", alias="INVOICE_SAC")
    invoice_prefix: str = Field(default="AQ", alias="INVOICE_PREFIX", max_length=20)

    # Direct UPI transfers (no gateway): the buyer pays this UPI ID and
    # enters the transaction reference; an admin approves it on /admin.
    upi_id: str = Field(default="", alias="UPI_ID")
    upi_payee_name: str = Field(default="", alias="UPI_PAYEE_NAME")

    # ── App meta ─────────────────────────────────────────
    app_name: str = "Analytiq"
    app_version: str = "2.0.0"
    # Other websites allowed to call the API from a browser. Empty (the
    # default) allows none: the app's own pages are served from the same
    # address and need no entry. "*" allowed every site.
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
    # Never run without sign-in. Without it, a server with no admin key and
    # no accounts is open to anyone with the address, every visitor an
    # admin: one setting forgotten on a deployment exposed it entirely. The
    # Docker image sets it, so a deployment without APP_ADMIN_KEY is locked
    # (every API call refused, /api/health reports setup_required) rather
    # than open. Running from a checkout leaves it off for local work.
    require_auth: bool = Field(default=False, alias="REQUIRE_AUTH")
    token_ttl_days: int = Field(default=30, alias="TOKEN_TTL_DAYS", ge=1)

    # Of validators that run before a value is read, the last one here runs
    # first.

    @field_validator("credit_costs", "credit_packs", mode="before")
    @classmethod
    def _json(cls, value):
        return json.loads(value) if isinstance(value, str) else value

    @field_validator("stripe_currency", "paypal_mode", mode="before")
    @classmethod
    def _any_case(cls, value):
        return value.lower() if isinstance(value, str) else value

    @field_validator("*", mode="before")
    @classmethod
    def _as_meant(cls, value, info):
        """What is pasted into a host's form often ends in a space or a line
        break, and a key with one never works. A setting nobody filled in
        arrives as an empty text (docker compose writes ${SMTP_PORT} that
        way) and means "not set"; it used to stop the server, or empty what
        it names. Only an on/off setting must say which: an empty
        REQUIRE_AUTH must not open a server to everyone."""
        if not isinstance(value, str):
            return value
        value, field = value.strip(), cls.model_fields[info.field_name]
        if info.field_name.endswith("_api_key"):
            # The example had a note after each key on the same line, which
            # docker run --env-file takes for part of it.
            value = "" if not value or value.split()[0] in _NOT_A_KEY else value.split()[0]
        return field.default if not value and field.annotation is not bool else value

    @field_validator("credits_timezone")
    @classmethod
    def _time_zone(cls, value):
        try:
            ZoneInfo(value)
        except Exception as e:
            raise ValueError("not the name of a time zone, such as Asia/Kolkata") from e
        return value

    @field_validator("credit_packs")
    @classmethod
    def _told_apart(cls, value):
        if len({p["id"] for p in value}) < len(value):
            raise ValueError("two packs have the same id")
        return value

    @field_validator("gstin")
    @classmethod
    def _capitals(cls, value):
        return value.upper()

    @field_validator("invoice_prefix")
    @classmethod
    def _part_of_an_address(cls, value):
        # The number is in the address an invoice is downloaded from: with
        # "AQ/IN" no buyer could open theirs.
        if not re.fullmatch(r"[A-Za-z0-9-]+", value):
            raise ValueError("use letters, digits and hyphens only")
        return value

    @property
    def effective_admin_key(self) -> str:
        return self.app_admin_key or self.app_password

    model_config = {
        "extra": "ignore",
        "populate_by_name": True,
        "env_file": ".env",
        # Notepad puts a mark at the start of a file, which became part of
        # the first setting's name.
        "env_file_encoding": "utf-8-sig",
        # What was wrong goes to the log, and a value can be a secret.
        "hide_input_in_errors": True,
    }


config = AppConfig()
