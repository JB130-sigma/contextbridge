"""Tests for M6 — Privacy Detection and Masking.

Test coverage:
1.  API key detection (OpenAI sk- format)
2.  GitHub PAT detection
3.  JWT token detection
4.  Email detection
5.  Phone number detection (US format)
6.  IP address detection
7.  Password/secret assignment detection
8.  SSN detection
9.  Multiple categories in one text
10. Clean text returns no matches
11. Redacted text replaces spans correctly
12. No double-masking of already-replaced spans
13. /api/privacy endpoint returns matches
14. /api/privacy with redact=True returns redacted_text in response
15. /api/privacy with empty text returns 400
"""

import pytest
from fastapi.testclient import TestClient

from contextbridge.api import app
from contextbridge.privacy import scan_for_sensitive_data, redact_text

client = TestClient(app)


# ---- Test 1: API key detection -------------------------------------------

def test_detects_openai_api_key():
    fake_key = "sk-" + "abcdefghijklmnopqrstuvwxyz1234567890"
    text = f"Use the key {fake_key} in your config."
    report = scan_for_sensitive_data(text)
    assert report.has_sensitive_data
    cats = {m.category for m in report.matches}
    assert "api_key" in cats


def test_detects_github_pat():
    fake_pat = "ghp_" + "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghij"
    text = f"Export GH_TOKEN={fake_pat}"
    report = scan_for_sensitive_data(text)
    assert report.has_sensitive_data
    cats = {m.category for m in report.matches}
    assert "api_key" in cats


# ---- Test 2: JWT detection -----------------------------------------------

def test_detects_jwt_token():
    jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    text = f"Authorization: Bearer {jwt}"
    report = scan_for_sensitive_data(text)
    assert report.has_sensitive_data
    cats = {m.category for m in report.matches}
    assert "jwt" in cats


# ---- Test 3: Email detection ---------------------------------------------

def test_detects_email():
    text = "Contact the admin at admin@example.com for access."
    report = scan_for_sensitive_data(text)
    assert report.has_sensitive_data
    cats = {m.category for m in report.matches}
    assert "email" in cats
    email_matches = [m for m in report.matches if m.category == "email"]
    assert any("admin@example.com" in m.matched_text for m in email_matches)


# ---- Test 4: Phone detection ---------------------------------------------

def test_detects_us_phone():
    text = "Call support at 555-867-5309 for assistance."
    report = scan_for_sensitive_data(text)
    assert report.has_sensitive_data
    cats = {m.category for m in report.matches}
    assert "phone" in cats


# ---- Test 5: IP address detection ----------------------------------------

def test_detects_public_ip():
    text = "The server is running at 203.0.113.42 on port 8080."
    report = scan_for_sensitive_data(text)
    cats = {m.category for m in report.matches}
    assert "ip_address" in cats


def test_does_not_flag_private_ip():
    # 192.168.x.x is RFC1918 private — excluded by pattern
    text = "Connect to local network at 192.168.1.1."
    report = scan_for_sensitive_data(text)
    cats = {m.category for m in report.matches}
    assert "ip_address" not in cats


# ---- Test 6: Password detection ------------------------------------------

def test_detects_password_assignment():
    text = 'DATABASE_URL = "postgresql://user:mysecretpassword@localhost/db"\npassword="hunter2"'
    report = scan_for_sensitive_data(text)
    cats = {m.category for m in report.matches}
    assert "password" in cats
    pass_matches = [m for m in report.matches if m.category == "password"]
    # The matched text should be the VALUE not the key name
    assert any("hunter2" in m.matched_text for m in pass_matches)


# ---- Test 7: SSN detection -----------------------------------------------

def test_detects_ssn():
    text = "Employee SSN: 123-45-6789 on file."
    report = scan_for_sensitive_data(text)
    cats = {m.category for m in report.matches}
    assert "ssn" in cats


# ---- Test 8: Multiple categories in one text -----------------------------

def test_detects_multiple_categories():
    fake_key = "sk-" + "testkey" + "1234567890" * 3
    text = (
        f"API key: {fake_key}\n"
        "Contact: dev@company.io\n"
        "Phone: +1 800-555-0199\n"
        'secret="abc123def"'
    )
    report = scan_for_sensitive_data(text)
    cats = {m.category for m in report.matches}
    assert "api_key" in cats
    assert "email" in cats
    # phone and password may or may not trigger depending on pattern specificity
    assert len(cats) >= 2


# ---- Test 9: Clean text returns no matches -------------------------------

def test_clean_text_no_matches():
    text = "The system processes customer orders and ships them within 3 business days."
    report = scan_for_sensitive_data(text)
    assert not report.has_sensitive_data
    assert report.matches == []
    assert report.warning_message == ""


# ---- Test 10: Redacted text replaces spans correctly ---------------------

def test_redacted_text_replaces_email():
    text = "Send report to analyst@corp.com and manager@corp.com."
    report = scan_for_sensitive_data(text)
    assert "[EMAIL_REDACTED]" in report.redacted_text
    # Original emails should not appear in redacted text
    assert "analyst@corp.com" not in report.redacted_text
    assert "manager@corp.com" not in report.redacted_text


def test_redact_text_convenience_fn():
    fake_key = "sk-" + "x" * 40
    text = f"Key: {fake_key} and email: x@y.com"
    result = redact_text(text)
    assert "[API_KEY_REDACTED]" in result or "[EMAIL_REDACTED]" in result


# ---- Test 11: No double-masking of higher-priority spans -----------------

def test_no_double_masking_jwt():
    jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJ1c2VyMSJ9.abc123DEF456"
    text = f"Token: {jwt}"
    report = scan_for_sensitive_data(text)
    # JWT is highest priority; API_KEY must not also match the same span
    jwt_matches = [m for m in report.matches if m.category == "jwt"]
    api_matches = [m for m in report.matches if m.category == "api_key"]
    # Verify no overlapping spans between jwt and api_key matches
    for jm in jwt_matches:
        for am in api_matches:
            assert not (jm.start <= am.start < jm.end), \
                f"Overlap detected between JWT {jm.start}-{jm.end} and api_key {am.start}-{am.end}"


# ---- Test 12: /api/privacy endpoint warns only (no redacted_text) --------

def test_api_privacy_warn_only():
    fake_key = "sk-" + "abc123def456ghi789jkl012mno345p"
    resp = client.post("/api/privacy", json={
        "text": f"My email is user@test.com and key {fake_key}",
        "redact": False,
    })
    assert resp.status_code == 200
    data = resp.json()
    assert data["has_sensitive_data"] is True
    assert "email" in data["categories_found"] or "api_key" in data["categories_found"]
    # redacted_text should NOT be in response when redact=False
    assert "redacted_text" not in data


# ---- Test 13: /api/privacy with redact=True returns redacted_text --------

def test_api_privacy_redact_true():
    resp = client.post("/api/privacy", json={
        "text": "admin@example.com should not appear",
        "redact": True,
    })
    assert resp.status_code == 200
    data = resp.json()
    assert "redacted_text" in data
    assert "admin@example.com" not in data["redacted_text"]
    assert "[EMAIL_REDACTED]" in data["redacted_text"]


# ---- Test 14: /api/privacy empty text returns 400 ------------------------

def test_api_privacy_empty_text_returns_400():
    resp = client.post("/api/privacy", json={"text": "  "})
    assert resp.status_code == 400
