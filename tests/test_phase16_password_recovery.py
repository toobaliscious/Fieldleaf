"""Unit tests for local-only password recovery, token expiry/reuse, session invalidation, and RBAC (Phase 16)."""

import asyncio
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from starlette.requests import Request

from src.auth.auth_store import SQLiteAuthStore, hash_reset_token
import src.web.api as web_api


def _make_json_post(path: str, payload: dict, cookies: dict | None = None) -> Request:
    body = json.dumps(payload).encode("utf-8")
    headers = [(b"content-type", b"application/json")]
    if cookies:
        cookie_hdr = "; ".join(f"{k}={v}" for k, v in cookies.items())
        headers.append((b"cookie", cookie_hdr.encode("latin-1")))
    scope = {
        "type": "http",
        "method": "POST",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers,
        "scheme": "http",
        "server": ("127.0.0.1", 8000),
        "client": ("127.0.0.1", 50000),
    }
    sent = False

    async def receive() -> dict:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.request", "body": b"", "more_body": False}

    return Request(scope, receive=receive)


class TestPasswordRecovery(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "test_users.sqlite3"
        self.store = SQLiteAuthStore(self.db_path)
        web_api._RECOVERY_RATE_BUCKETS.clear()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _cookie(self, username: str, role: str, session_version: int = 1) -> dict:
        token = web_api._SIGNER.dumps(
            {
                "username": username,
                "role": role,
                "display_name": username,
                "created_utc": "2026-01-01T00:00:00Z",
                "session_version": session_version,
            }
        )
        return {web_api.SESSION_COOKIE_NAME: token}

    def test_token_stored_hashed_only_and_single_use(self) -> None:
        reg = self.store.register_user("alice", "OldPass123!", role="researcher")
        self.assertTrue(reg.ok)

        found, raw_token, _ = self.store.issue_password_reset_token("alice", issued_by="local-cli", now_ts=1000.0)
        self.assertTrue(found)
        self.assertIsNotNone(raw_token)
        assert raw_token is not None

        # Verify plaintext token is NEVER stored in SQLite
        conn = sqlite3.connect(str(self.db_path))
        try:
            row = conn.execute("SELECT token_hash FROM password_reset_tokens").fetchone()
            self.assertIsNotNone(row)
            self.assertEqual(row[0], hash_reset_token(raw_token))
            self.assertNotEqual(row[0], raw_token)
        finally:
            conn.close()

        # Lock account via failed logins
        for _ in range(5):
            self.store.authenticate("alice", "WrongPass!", now_ts=1010.0)
        locked = self.store.authenticate("alice", "OldPass123!", now_ts=1015.0)
        self.assertFalse(locked.ok)
        self.assertGreater(locked.locked_remaining_sec, 0)

        # Reset succeeds, unlocks account, revokes old session version
        old_sv = reg.user.session_version if reg.user else 1
        self.assertTrue(self.store.is_session_valid("alice", old_sv))
        reset = self.store.reset_password_with_token(raw_token, "NewPass456!", now_ts=1020.0)
        self.assertTrue(reset.ok)
        self.assertFalse(self.store.is_session_valid("alice", old_sv))
        self.assertTrue(self.store.is_session_valid("alice", old_sv + 1))

        # Old password fails, new password works
        self.assertFalse(self.store.authenticate("alice", "OldPass123!", now_ts=1025.0).ok)
        self.assertTrue(self.store.authenticate("alice", "NewPass456!", now_ts=1030.0).ok)

        # Reusing the same token fails with non-enumerating error
        reuse = self.store.reset_password_with_token(raw_token, "ThirdPass789!", now_ts=1035.0)
        self.assertFalse(reuse.ok)
        self.assertEqual(reuse.error, "Invalid or expired recovery token.")

    def test_expired_token_rejected(self) -> None:
        self.store.register_user("bob", "InitialPass1!", role="viewer")
        found, raw_token, _ = self.store.issue_password_reset_token("bob", ttl_sec=60, now_ts=2000.0)
        self.assertTrue(found)
        assert raw_token is not None

        res = self.store.reset_password_with_token(raw_token, "NewPass456!", now_ts=2061.0)
        self.assertFalse(res.ok)
        self.assertEqual(res.error, "Invalid or expired recovery token.")

    def test_api_rbac_401_403_and_non_enumeration(self) -> None:
        # Unauthenticated -> 401
        r_unauth = asyncio.run(
            web_api.auth_recovery_issue(_make_json_post("/api/auth/recovery/issue", {"username": "alice"}))
        )
        self.assertEqual(r_unauth.status_code, 401)

        with patch.object(web_api, "_AUTH_STORE", self.store):
            self.store.register_user("viewer_u", "ViewerPass1!", role="viewer")
            self.store.register_user("res_u", "ResPass123!", role="researcher")

            # Viewer and researcher -> 403
            r_viewer = asyncio.run(
                web_api.auth_recovery_issue(
                    _make_json_post(
                        "/api/auth/recovery/issue",
                        {"username": "res_u"},
                        cookies=self._cookie("viewer_u", "viewer"),
                    )
                )
            )
            r_res = asyncio.run(
                web_api.auth_recovery_issue(
                    _make_json_post(
                        "/api/auth/recovery/issue",
                        {"username": "viewer_u"},
                        cookies=self._cookie("res_u", "researcher"),
                    )
                )
            )
            self.assertEqual(r_viewer.status_code, 403)
            self.assertEqual(r_res.status_code, 403)

            # Seed a real admin record so session_version check passes (fails closed otherwise)
            self.store.register_user("admin_u", "AdminPass1!", role="researcher")
            conn = sqlite3.connect(str(self.db_path))
            try:
                conn.execute("UPDATE users SET role = 'admin' WHERE username = 'admin_u'")
                conn.commit()
            finally:
                conn.close()

            # Admin issuing for nonexistent user returns generic 200 without token (non-enumerating)
            admin_cookies = self._cookie("admin_u", "admin", session_version=1)
            r_missing = asyncio.run(
                web_api.auth_recovery_issue(
                    _make_json_post(
                        "/api/auth/recovery/issue",
                        {"username": "ghost_user"},
                        cookies=admin_cookies,
                    )
                )
            )
            self.assertEqual(r_missing.status_code, 200)
            missing_data = json.loads(r_missing.body.decode("utf-8"))
            self.assertTrue(missing_data["ok"])
            self.assertNotIn("recovery_token", missing_data)

            # Admin issuing for real user succeeds and old cookie is invalidated after reset
            old_cookie = self._cookie("viewer_u", "viewer", session_version=1)
            r_issue = asyncio.run(
                web_api.auth_recovery_issue(
                    _make_json_post(
                        "/api/auth/recovery/issue",
                        {"username": "viewer_u"},
                        cookies=admin_cookies,
                    )
                )
            )
            self.assertEqual(r_issue.status_code, 200)
            issue_data = json.loads(r_issue.body.decode("utf-8"))
            self.assertIn("recovery_token", issue_data)

            # Old session is valid before reset
            self.assertIsNotNone(
                web_api._get_current_user(_make_json_post("/api/auth/me", {}, cookies=old_cookie))
            )

            # Redeem token
            r_reset = asyncio.run(
                web_api.auth_recovery_reset(
                    _make_json_post(
                        "/api/auth/recovery/reset",
                        {"token": issue_data["recovery_token"], "new_password": "BrandNewPassword9!"},
                    )
                )
            )
            self.assertEqual(r_reset.status_code, 200)

            # Old cookie is now invalidated (None -> 401 on protected routes)
            self.assertIsNone(
                web_api._get_current_user(_make_json_post("/api/auth/me", {}, cookies=old_cookie))
            )

    def test_api_recovery_rate_limit_429(self) -> None:
        with patch.object(web_api, "_AUTH_STORE", self.store):
            for _ in range(web_api._RECOVERY_RATE_LIMIT_MAX):
                r = asyncio.run(
                    web_api.auth_recovery_reset(
                        _make_json_post(
                            "/api/auth/recovery/reset",
                            {"token": "bad", "new_password": "ValidPassword1!"},
                        )
                    )
                )
                self.assertEqual(r.status_code, 400)
            r_limited = asyncio.run(
                web_api.auth_recovery_reset(
                    _make_json_post(
                        "/api/auth/recovery/reset",
                        {"token": "bad", "new_password": "ValidPassword1!"},
                    )
                )
            )
            self.assertEqual(r_limited.status_code, 429)


if __name__ == "__main__":
    unittest.main()
