"""Settings (app/config.py), the file that explains them (.env.example) and
what the operator is told about ones that do not do what was meant."""
import ast
import json
import os
import re
import subprocess
import sys

import pytest
from pydantic import ValidationError

from app.config import AppConfig, config
from app.services import gst, status

BACKEND = os.path.join(os.path.dirname(__file__), "..")
EXAMPLE = os.path.join(BACKEND, ".env.example")

# Older names of a setting, still read.
OLD_NAMES = {"APP_PASSWORD", "LLM_MODEL"}


def _names() -> dict:
    """Every name read from the environment -> its field."""
    out = {}
    for name, field in AppConfig.model_fields.items():
        if field.alias:
            out[field.alias] = name
        elif field.validation_alias:
            out.update({c: name for c in field.validation_alias.choices})
    return out


def _example() -> dict:
    """Setting -> the value .env.example shows for it."""
    text = open(EXAMPLE, encoding="utf-8").read()
    found = re.findall(r"^# ([A-Z][A-Z0-9_]+)=(.*)$", text, re.M)
    assert len(found) == len({n for n, _ in found}), "a setting is listed twice"
    return dict(found)


@pytest.fixture
def settings(monkeypatch, tmp_path):
    """Settings read from a .env file with these lines and from nothing else."""
    def read(*lines, encoding="utf-8", **env):
        for name in _names():
            monkeypatch.delenv(name, raising=False)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        path = tmp_path / ".env"
        path.write_text("\n".join(lines) + "\n", encoding=encoding)
        return AppConfig(_env_file=str(path))
    return read


@pytest.fixture
def told(monkeypatch):
    """What the operator is told when these settings are changed."""
    def tell(**changes):
        with monkeypatch.context() as m:
            for name, value in changes.items():
                m.setattr(config, name, value)
            return " ".join(status.problems())
    return tell


# ── .env.example ──────────────────────────────────────────

def test_the_example_lists_every_setting_and_nothing_else():
    """The payment, email, invoice and database settings were missing."""
    assert set(_example()) == set(_names()) - OLD_NAMES


def test_the_example_shows_the_real_defaults():
    """Where there is a default, the line shows it; else an example."""
    names, checked = _names(), 0
    for name, shown in _example().items():
        default = AppConfig.model_fields[names[name]].default
        if default in ("", None):
            continue
        checked += 1
        if isinstance(default, bool):
            assert shown == str(int(default)), name
        elif isinstance(default, (dict, list)):
            assert json.loads(shown) == default, name
        else:
            assert type(default)(shown) == default, name
    assert checked > 30


def test_a_copy_of_the_example_changes_nothing(settings):
    """It switched the AI on with "gsk_your_key_here", which every chat then
    failed with, and docker run --env-file took the note after a key for
    part of it."""
    lines = open(EXAMPLE, encoding="utf-8").read().splitlines()
    assert [x for x in lines if x.strip() and not x.startswith("#")] == []
    assert settings(*lines).model_dump() == settings().model_dump()


def test_every_line_of_the_example_can_be_switched_on(settings):
    shown = _example()
    read = settings(*(f"{n}={v}" for n, v in shown.items()))
    assert read.database_url == shown["DATABASE_URL"] and read.max_file_mb == 50
    assert read.smtp_from == "Analytiq <hello@example.com>"
    assert [p["id"] for p in read.credit_packs] == ["starter", "pro", "business"]


# ── reading them ──────────────────────────────────────────

def test_nothing_else_reads_settings_from_the_environment():
    """CLAMD_HOST and four others were read there directly, so a virus
    scanner set up in .env never ran."""
    allowed = {"app/config.py", "app/__init__.py",
               "app/services/links.py", "app/services/callers.py",   # what the host says
               "app/rag/pdf_text.py",                                # a child's environment
               "app/mcp_server.py"}                                  # DATA_DIR for a laptop
    found = set()
    for folder, _, names in os.walk(os.path.join(BACKEND, "app")):
        for n in names:
            path = os.path.join(folder, n)
            if n.endswith(".py"):
                for node in ast.walk(ast.parse(open(path, encoding="utf-8").read())):
                    if isinstance(node, ast.Attribute) and node.attr in ("environ", "getenv"):
                        found.add(os.path.relpath(path, BACKEND).replace(os.sep, "/"))
    assert found <= allowed, found - allowed


def test_a_scanner_named_in_the_file_is_used(settings, monkeypatch):
    from app.services import upload_guard
    read = settings("CLAMD_HOST=127.0.0.1", "CLAMD_PORT=1", "CLAMD_TIMEOUT=1")
    for name in ("clamd_host", "clamd_port", "clamd_timeout_sec"):
        monkeypatch.setattr(config, name, getattr(read, name))
    with pytest.raises(upload_guard.UploadRejected, match="scanner is unavailable"):
        upload_guard.check("a.csv", b"a,b\n1,2\n")


def test_a_file_saved_by_notepad_is_read(settings):
    """It puts a mark before the first setting, which then had another name."""
    assert settings("SUPPORT_EMAIL=a@b.co", encoding="utf-8-sig").support_email == "a@b.co"


def test_spaces_and_empty_settings(settings):
    read = settings(RAZORPAY_KEY_SECRET=" secret\n", SMTP_PORT="", CREDIT_COSTS="",
                    PAYPAL_MODE="LIVE ", GSTIN="27aapfu0939f1zv")
    assert (read.razorpay_key_secret, read.smtp_port, read.credit_costs) == ("secret", 587, {})
    assert (read.paypal_mode, read.gstin) == ("live", "27AAPFU0939F1ZV")
    with pytest.raises(ValidationError):       # which of the two was meant?
        settings(REQUIRE_AUTH="")


def test_keys_copied_from_the_old_example_are_no_keys(settings):
    read = settings(GROQ_API_KEY="gsk_your_key_here          # console.groq.com (free)",
                    GEMINI_API_KEY="your_gemini_key_here",
                    ANTHROPIC_API_KEY="sk-ant-real     # mine")
    assert (read.groq_api_key, read.gemini_api_key) == ("", "")
    assert read.anthropic_api_key == "sk-ant-real"


@pytest.mark.parametrize("name,value", [
    ("CREDIT_PACKS", '[{"id": "a", "credits": 5, "inr": 100}]'),       # no dollar price
    ("CREDIT_PACKS", '[{"id": "a", "credits": 5, "inr": 9.5, "usd": 1}]'),
    ("CREDIT_PACKS", "[]"), ("CREDIT_PACKS", "50 for 199"),
    ("CREDIT_PACKS", '[{"id": "a", "credits": 5, "inr": 100, "usd": 9},'
                     ' {"id": "a", "credits": 9, "inr": 200, "usd": 9}]'),
    ("CREDIT_COSTS", '{"pdf_report": -1}'), ("CREDIT_COSTS", '{"pdf-report": 3}'),
    ("STRIPE_CURRENCY", "eur"), ("PAYPAL_MODE", "test"), ("CREDITS_TIMEZONE", "India"),
    ("GST_RATE", "180"), ("SMTP_PORT", "5870000"), ("MAX_FILE_MB", "50MB"),
    ("REQUIRE_AUTH", "maybe"), ("BACKUP_KEEP", "0"),
    ("INVOICE_PREFIX", "AQ/IN"), ("INVOICE_PREFIX", "A Q"),
])
def test_a_value_that_cannot_be_right_stops_the_server(settings, name, value):
    with pytest.raises(ValidationError) as e:
        settings(**{name: value})
    assert name in str(e.value)


def test_a_failed_start_names_the_setting_and_not_the_secret(tmp_path):
    """The log of a failed deployment is read, and pasted, by many."""
    env = {k: v for k, v in os.environ.items() if k not in _names()}
    out = subprocess.run(
        [sys.executable, "-c", "import app.config"], cwd=BACKEND, capture_output=True, text=True,
        env={**env, "DATA_DIR": str(tmp_path), "SMTP_PORT": "hunter2", "SMTP_PASSWORD": "hunter3"})
    assert out.returncode != 0 and "SMTP_PORT" in out.stderr
    assert "hunter" not in out.stderr + out.stdout


# ── accepted, and not doing what was meant ────────────────

BUSINESS = {"business_name": "Shop", "business_address": "Pune", "support_email": "a@shop.in"}
LIVE = {**BUSINESS, "razorpay_key_id": "rzp_live_x", "razorpay_key_secret": "s",
        "stripe_secret_key": "rk_live_x", "paypal_client_id": "c", "paypal_client_secret": "s",
        "paypal_mode": "live", "upi_id": "shop.in-1@okhdfcbank", "gstin": "27AAPFU0939F1ZV",
        "smtp_host": "h", "smtp_from": "Shop <a@shop.in>", "public_url": "https://a.in",
        "invoice_sac": "998314", "alert_webhook_url": "https://hooks.example.com/x"}


def test_a_server_set_up_for_selling_has_nothing_to_report(told):
    assert told() == "" and told(**LIVE) == ""


@pytest.mark.parametrize("there,missing", [
    ("razorpay_key_id", "RAZORPAY_KEY_SECRET"), ("razorpay_key_secret", "RAZORPAY_KEY_ID"),
    ("paypal_client_id", "PAYPAL_CLIENT_SECRET"), ("turnstile_site_key", "TURNSTILE_SECRET"),
    ("turnstile_secret", "TURNSTILE_SITE_KEY"), ("s3_access_key_id", "S3_SECRET_ACCESS_KEY"),
    ("smtp_user", "SMTP_PASSWORD"),
])
def test_half_of_a_pair_is_reported(told, there, missing):
    assert f"{there.upper()} is set but {missing} is not" in told(**{there: "x"})


@pytest.mark.parametrize("change,name", [
    ({"razorpay_key_id": "rzp_test_x"}, "Razorpay"),
    ({"stripe_secret_key": "sk_test_x"}, "Stripe"), ({"stripe_secret_key": "rk_test_x"}, "Stripe"),
    ({"paypal_mode": "sandbox"}, "PayPal"),
])
def test_payments_in_test_mode_are_reported(told, change, name):
    """Credits bought with a test card are real credits."""
    said = told(**{**LIVE, **change})
    assert "Payments are in test mode: " + name in said and "test card" in said
    assert len(re.findall("Razorpay|Stripe|PayPal", said)) == 1


def test_a_sandbox_nobody_pays_through_is_not_reported(told):
    assert told(paypal_mode="sandbox") == ""


@pytest.mark.parametrize("change,said", [
    ({"stripe_secret_key": "pk_live_x"}, "publishable key"),
    ({"upi_id": "9876543210"}, "not a UPI address"), ({"upi_id": "me@shop@bank"}, "not a UPI address"),
    ({"gstin": "27AAPFU0939F1ZW"}, "GSTIN 27AAPFU0939F1ZW is not a valid number"),
    ({"invoice_prefix": "ANALYT"}, "invoice numbers of 17 characters"),
    ({"invoice_sac": ""}, "GSTIN is set without INVOICE_SAC"),
    ({"smtp_from": "", "smtp_user": "apikey", "smtp_password": "p"}, "without an address to send"),
    ({"alert_webhook_url": "hooks.slack.com/x"}, "ALERT_WEBHOOK_URL is not a web address"),
    ({"support_email": ""}, "Payments are on, but SUPPORT_EMAIL is not set"),
    ({"business_name": "", "business_address": ""},
     "Payments are on, but BUSINESS_NAME and BUSINESS_ADDRESS are not set"),
])
def test_what_would_only_show_at_the_first_sale_is_reported(told, change, said):
    assert said in told(**{**LIVE, **change})


def test_the_check_digit_of_a_gstin():
    """Published numbers, and every slip of one character in one of them."""
    good = "27AAPFU0939F1ZV"
    assert gst.is_gstin(good) and gst.is_gstin("12AAACI1681G1Z0")
    assert not gst.is_gstin(good[:-1]) and not gst.is_gstin("27AAPFU0939F1Z-")
    slips = [good[:i] + c + good[i + 1:] for i in range(15)
             for c in "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c != good[i]]
    assert len(slips) == 525 and not any(gst.is_gstin(s) for s in slips)
