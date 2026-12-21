"""Focused unit tests for Starlette web API hardening (Phase 2-3)."""

import asyncio
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from starlette.requests import Request

import src.web.api as web_api


def _make_request(path: str, query_string: str = "", cookies: dict | None = None) -> Request:
    headers = []
    if cookies:
        cookie_hdr = "; ".join(f"{k}={v}" for k, v in cookies.items())
        headers.append((b"cookie", cookie_hdr.encode("latin-1")))
    scope = {
        "type": "http",
        "method": "GET",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query_string.encode("ascii"),
        "headers": headers,
        "scheme": "http",
        "server": ("127.0.0.1", 8000),
        "client": ("127.0.0.1", 50000),
    }
    return Request(scope)


class TestPhase13WebApiHardening(unittest.TestCase):
    def test_sanitize_error_detail_strips_bytesio_repr(self) -> None:
        raw = "Corrupt or invalid image file: cannot identify image file <_io.BytesIO object at 0x000002D158708720>"
        cleaned = web_api._sanitize_error_detail(raw)
        self.assertNotIn("BytesIO", cleaned)
        self.assertNotIn("0x", cleaned)
        self.assertIn("uploaded image stream", cleaned)

    def test_parse_positive_int_param_rejects_bad_values(self) -> None:
        val, err = web_api._parse_positive_int_param("abc", default=6, maximum=12, name="per_class")
        self.assertIsNone(val)
        self.assertIsNotNone(err)
        self.assertEqual(err.status_code, 400)

        val0, err0 = web_api._parse_positive_int_param("0", default=200, maximum=500, name="limit")
        self.assertIsNone(val0)
        self.assertIsNotNone(err0)
        self.assertEqual(err0.status_code, 400)

        val_ok, err_ok = web_api._parse_positive_int_param("999", default=6, maximum=12, name="per_class")
        self.assertIsNone(err_ok)
        self.assertEqual(val_ok, 12)

    def test_gallery_and_sessions_return_400_on_non_numeric_params(self) -> None:
        fake_user = {"username": "tester", "role": "researcher", "display_name": "Tester"}
        with patch.object(web_api, "_get_current_user", return_value=fake_user):
            resp_g = asyncio.run(web_api.get_gallery(_make_request("/api/gallery", "per_class=abc")))
            self.assertEqual(resp_g.status_code, 400)
            self.assertIn("per_class", json.loads(resp_g.body.decode("utf-8"))["error"])

            resp_s = asyncio.run(web_api.list_sessions(_make_request("/api/sessions", "limit=abc")))
            self.assertEqual(resp_s.status_code, 400)
            self.assertIn("limit", json.loads(resp_s.body.decode("utf-8"))["error"])

    def test_spa_fallback_returns_404_json_for_unmatched_api_routes(self) -> None:
        resp_api = asyncio.run(web_api.spa_fallback(_make_request("/api/does-not-exist")))
        self.assertEqual(resp_api.status_code, 404)
        self.assertEqual(
            json.loads(resp_api.body.decode("utf-8")),
            {"error": "API endpoint not found."},
        )

    def test_security_headers_middleware_adds_nosniff(self) -> None:
        sent_messages = []

        async def dummy_app(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        async def capture_send(msg):
            sent_messages.append(msg)

        mw = web_api.SecurityHeadersMiddleware(dummy_app)
        scope = {"type": "http", "method": "GET", "path": "/api/health"}
        asyncio.run(mw(scope, None, capture_send))

        start = sent_messages[0]
        header_map = {k.lower(): v for k, v in start["headers"]}
        self.assertEqual(header_map.get(b"x-content-type-options"), b"nosniff")

    def test_viewer_rbac_still_enforced_403(self) -> None:
        viewer = {"username": "viewer1", "role": "viewer", "display_name": "Viewer"}
        with patch.object(web_api, "_get_current_user", return_value=viewer):
            r_save = asyncio.run(web_api.save_session(_make_request("/api/sessions")))
            r_gt = asyncio.run(
                web_api.update_session_gt(_make_request("/api/sessions/x/ground-truth"))
            )
            r_csv = asyncio.run(web_api.export_sessions_csv(_make_request("/api/sessions/export.csv")))
            self.assertEqual(r_save.status_code, 403)
            self.assertEqual(r_gt.status_code, 403)
            self.assertEqual(r_csv.status_code, 403)


if __name__ == "__main__":
    unittest.main()
