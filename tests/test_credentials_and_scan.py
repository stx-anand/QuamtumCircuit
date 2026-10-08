"""Credential hygiene tests (task 1.4).

Covers the `reproducibility-package` spec scenarios: no credentials committed,
credentials absent at run time, and logs redact credentials.
"""

from __future__ import annotations

import textwrap

import pytest

from qml_colon import credentials as creds
from qml_colon import secretscan

# Synthetic values, shaped like the real thing so the scanner is exercised
# honestly. The pragma is the scanner's own opt-out; see secretscan.PRAGMA.
TOKEN = "a7Fq2ZmXk9LpRvT4bN8sWc1Ye6Hj0UdG5iOaKzQxMnBv"  # pragma: allowlist secret
CRN = "crn:v1:bluemix:public:quantum-computing:us-east:a/abc:xyz::"  # pragma: allowlist secret


@pytest.fixture(autouse=True)
def clean_secret_registry():
    """The redactor's registry is module-level; isolate it between tests."""
    saved = set(creds._SECRETS)
    creds._SECRETS.clear()
    yield
    creds._SECRETS.clear()
    creds._SECRETS.update(saved)


@pytest.fixture
def no_ambient_credentials(monkeypatch):
    for name in ("QISKIT_IBM_TOKEN", "QISKIT_IBM_INSTANCE", "QISKIT_IBM_CHANNEL"):
        monkeypatch.delenv(name, raising=False)


# --- Scenario: credentials absent at run time --------------------------------


def test_missing_credentials_raise_with_expected_sources(
    monkeypatch, no_ambient_credentials, tmp_path
):
    monkeypatch.setattr(creds, "_repo_root", lambda: tmp_path)
    with pytest.raises(creds.CredentialsError) as excinfo:
        creds.load_credentials(required=True)

    message = str(excinfo.value)
    assert "QISKIT_IBM_TOKEN" in message
    assert creds.LOCAL_FILE in message


def test_missing_credentials_optional_returns_none(monkeypatch, no_ambient_credentials, tmp_path):
    monkeypatch.setattr(creds, "_repo_root", lambda: tmp_path)
    assert creds.load_credentials(required=False) is None


def test_error_message_contains_no_partial_credential(monkeypatch, tmp_path):
    monkeypatch.setenv("QISKIT_IBM_TOKEN", "")
    monkeypatch.setattr(creds, "_repo_root", lambda: tmp_path)
    with pytest.raises(creds.CredentialsError) as excinfo:
        creds.load_credentials(required=True)
    assert TOKEN[:8] not in str(excinfo.value)


# --- Loading ------------------------------------------------------------------


def test_load_from_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("QISKIT_IBM_TOKEN", TOKEN)
    monkeypatch.setenv("QISKIT_IBM_INSTANCE", CRN)
    monkeypatch.setattr(creds, "_repo_root", lambda: tmp_path)

    loaded = creds.load_credentials()
    assert loaded.token == TOKEN
    assert loaded.source == "environment"


def test_load_from_local_file(monkeypatch, no_ambient_credentials, tmp_path):
    (tmp_path / creds.LOCAL_FILE).write_text(
        textwrap.dedent(
            f"""
            [ibm_quantum]
            token = "{TOKEN}"
            instance = "{CRN}"
            channel = "ibm_cloud"
            """
        ).strip(),
        encoding="utf-8",
    )
    monkeypatch.setattr(creds, "_repo_root", lambda: tmp_path)

    loaded = creds.load_credentials()
    assert loaded.token == TOKEN
    assert loaded.source.startswith("file:")


OTHER = "Zq8Xw2Lk5Mn9Pb3Rv7Tc1Yd6Hf0Gj4Sa8Ue2Io5KpQwErTy"  # pragma: allowlist secret


def _two_account_file(tmp_path, monkeypatch):
    (tmp_path / creds.LOCAL_FILE).write_text(
        textwrap.dedent(
            f"""
            [ibm_quantum]
            token = "{TOKEN}"
            instance = "{CRN}"
            channel = "ibm_quantum_platform"

            [ibm_quantum.profiles.teammate]
            token = "{OTHER}"
            """
        ).strip(),
        encoding="utf-8",
    )
    monkeypatch.setattr(creds, "_repo_root", lambda: tmp_path)
    monkeypatch.delenv(creds.PROFILE_ENV, raising=False)


def test_named_profile_loads_its_own_token(monkeypatch, no_ambient_credentials, tmp_path):
    _two_account_file(tmp_path, monkeypatch)
    loaded = creds.load_credentials(profile="teammate")
    assert loaded.token == OTHER
    assert loaded.profile == "teammate"
    assert loaded.channel == "ibm_quantum_platform"  # inherited
    assert loaded.instance is None  # never the default account's instance
    assert creds.load_credentials().token == TOKEN


def test_profile_from_environment(monkeypatch, no_ambient_credentials, tmp_path):
    _two_account_file(tmp_path, monkeypatch)
    monkeypatch.setenv(creds.PROFILE_ENV, "teammate")
    assert creds.load_credentials().token == OTHER


def test_unknown_profile_is_an_error_even_when_optional(
    monkeypatch, no_ambient_credentials, tmp_path
):
    """Silently falling back would charge the wrong account's allowance."""
    _two_account_file(tmp_path, monkeypatch)
    with pytest.raises(creds.CredentialsError, match="teammate"):
        creds.load_credentials(required=False, profile="nobody")


def test_loading_one_profile_registers_every_token(monkeypatch, no_ambient_credentials, tmp_path):
    _two_account_file(tmp_path, monkeypatch)
    creds.load_credentials()
    assert creds.redact(f"a {OTHER} b {TOKEN}") == f"a {creds.REDACTED} b {creds.REDACTED}"


def test_profile_listing_has_names_only(monkeypatch, no_ambient_credentials, tmp_path):
    _two_account_file(tmp_path, monkeypatch)
    assert creds.available_profiles() == ["default", "teammate"]


def test_environment_wins_over_file(monkeypatch, tmp_path):
    (tmp_path / creds.LOCAL_FILE).write_text(
        f'[ibm_quantum]\ntoken = "{"f" * 44}"\n', encoding="utf-8"
    )
    monkeypatch.setenv("QISKIT_IBM_TOKEN", TOKEN)
    monkeypatch.setattr(creds, "_repo_root", lambda: tmp_path)
    assert creds.load_credentials().token == TOKEN


# --- Scenario: logs redact credentials ---------------------------------------


def test_repr_and_str_never_expose_token():
    c = creds.IBMQuantumCredentials(token=TOKEN, instance=CRN, source="test")
    assert TOKEN not in repr(c)
    assert TOKEN not in str(c)
    assert CRN not in str(c)


def test_describe_is_manifest_safe():
    c = creds.IBMQuantumCredentials(token=TOKEN, instance=CRN, source="test")
    rendered = str(c.describe())
    assert TOKEN not in rendered
    assert CRN not in rendered


def test_redact_replaces_registered_secret():
    creds.register_secret(TOKEN)
    assert TOKEN not in creds.redact(f"submitting with token={TOKEN} to backend")
    assert creds.REDACTED in creds.redact(f"token={TOKEN}")


def test_redact_prefers_longest_match():
    """A short secret contained in a longer one must not leave a readable tail."""
    long_secret = TOKEN
    short_secret = TOKEN[:12]
    creds.register_secret(long_secret)
    creds.register_secret(short_secret)
    assert long_secret not in creds.redact(f"value={long_secret}")


def test_short_values_are_not_registered():
    """Blanket-replacing a short string would corrupt unrelated log text."""
    creds.register_secret("abc")
    assert creds.redact("abc def") == "abc def"


def test_redact_mapping_is_recursive():
    creds.register_secret(TOKEN)
    payload = {
        "backend": "ibm_fez",
        "auth": {"token": TOKEN},
        "history": [f"used {TOKEN}"],
    }
    cleaned = creds.redact_mapping(payload)
    assert TOKEN not in str(cleaned)
    assert cleaned["backend"] == "ibm_fez"


def test_constructing_credentials_registers_for_redaction():
    creds.IBMQuantumCredentials(token=TOKEN, instance=CRN)
    assert TOKEN not in creds.redact(f"leaked {TOKEN}")
    assert CRN not in creds.redact(f"leaked {CRN}")


# --- Scenario: no credentials committed --------------------------------------


def _write(tmp_path, name, body):
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "t"\n', encoding="utf-8")
    path = tmp_path / name
    path.write_text(textwrap.dedent(body).strip(), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("body", "rule"),
    [
        (f'QISKIT_IBM_TOKEN = "{TOKEN}"', "ibm-quantum-token-assignment"),
        (f'instance = "{CRN}"', "ibm-cloud-crn"),
        ('password = ' + '"hunter2hunter2"', "generic-secret-assignment"),
        ("-----BEGIN RSA " + "PRIVATE KEY-----", "private-key-block"),
    ],
)
def test_scanner_detects(tmp_path, body, rule):
    _write(tmp_path, "leaky.py", body)
    findings = secretscan.scan_repository(tmp_path)
    assert [f.rule for f in findings] == [rule]


@pytest.mark.parametrize(
    "body",
    [
        'QISKIT_IBM_TOKEN = "<your-token>"',
        'token = "example-placeholder-value"',
        'api_key = "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"',
        'token = "***REDACTED***"',
    ],
)
def test_scanner_ignores_placeholders(tmp_path, body):
    _write(tmp_path, "docs.py", body)
    assert secretscan.scan_repository(tmp_path) == []


def test_pragma_suppresses_a_line(tmp_path):
    _write(tmp_path, "fixture.py", f'TOKEN = "{TOKEN}"  # pragma: allowlist secret')
    assert secretscan.scan_repository(tmp_path) == []


def test_pragma_does_not_suppress_other_lines(tmp_path):
    _write(
        tmp_path,
        "fixture.py",
        f'token = "{TOKEN}"  # pragma: allowlist secret\ntoken = "{TOKEN}"',
    )
    findings = secretscan.scan_repository(tmp_path)
    assert [f.line_number for f in findings] == [2]


def test_scanner_skips_binary_suffixes(tmp_path):
    _write(tmp_path, "blob.npy", f'token = "{TOKEN}"')
    assert secretscan.scan_repository(tmp_path) == []


def test_this_repository_is_clean():
    """The real repository must contain no committed credentials."""
    assert secretscan.scan_repository(secretscan.repo_root()) == []
