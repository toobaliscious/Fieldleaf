"""Unit tests for the FieldLeaf OOD / abstention API contract (Phase 15)."""

import asyncio
import io
import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from PIL import Image
from starlette.datastructures import FormData, UploadFile
from starlette.requests import Request

from src import config
from src.inference.ood import ABSTENTION_LABEL, ABSTENTION_MESSAGE, FeatureCentroidOODDetector
from src.inference.predictor import PredictionResult
import src.web.api as web_api


def _make_predict_request(image_bytes: bytes, experiment: str = config.EXP_A_NAME) -> tuple[Request, FormData]:
    token = web_api._SIGNER.dumps(
        {
            "username": "ood_tester",
            "role": "viewer",
            "display_name": "OOD Tester",
            "created_utc": "2026-01-01T00:00:00Z",
        }
    )
    cookie_hdr = f"{web_api.SESSION_COOKIE_NAME}={token}".encode("latin-1")
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/predict",
        "raw_path": b"/api/predict",
        "query_string": b"",
        "headers": [(b"cookie", cookie_hdr)],
        "scheme": "http",
        "server": ("127.0.0.1", 8000),
        "client": ("127.0.0.1", 50000),
    }
    upload = UploadFile(file=io.BytesIO(image_bytes), filename="probe.png")
    form = FormData({"file": upload, "experiment": experiment, "device": "cpu"})
    return Request(scope), form


def _sample_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (70, 120, 65)).save(buf, format="PNG")
    return buf.getvalue()


def _base_probs() -> dict:
    return {
        "Purslane": 0.20,
        "Radish Leaves": 0.18,
        "Red Amaranth": 0.17,
        "Spinach": 0.30,
        "Sweet Pumpkin Leaves": 0.15,
    }


class TestAbstentionContract(unittest.TestCase):
    def test_optional_ood_loader_falls_back_when_absent(self) -> None:
        detector = web_api._load_optional_ood_detector("nonexistent_experiment")
        self.assertIsInstance(detector, FeatureCentroidOODDetector)
        self.assertFalse(detector.has_centroids)

    def test_ood_triggered_contract(self) -> None:
        fake_res = PredictionResult(
            predicted_class="Spinach",
            confidence=0.30,
            probabilities=_base_probs(),
            experiment=config.EXP_A_NAME,
            inference_time_ms=12.3,
            model_version="exp_a_ordinary_aug:mobilenet_v3_small",
            config_status="ok",
            low_confidence_warning=True,
            is_ood=True,
            display_label="Unpredicted / Outside Supported Classes",
            abstention_message=ABSTENTION_MESSAGE,
            ood_mode="energy_confidence_fallback",
            energy_score=-0.42,
        )
        fake_pred = MagicMock()
        fake_pred.predict_pil.return_value = fake_res

        req, form = _make_predict_request(_sample_png_bytes())
        with (
            patch.object(Request, "form", new=AsyncMock(return_value=form)),
            patch.object(web_api, "_get_predictor", return_value=fake_pred),
        ):
            resp = asyncio.run(web_api.predict_leaf(req))

        self.assertEqual(resp.status_code, 200)
        data = json.loads(resp.body.decode("utf-8"))
        self.assertTrue(data["is_ood"])
        self.assertTrue(data["abstained"])
        self.assertEqual(data["status_badge"], ABSTENTION_LABEL)
        self.assertEqual(data["display_label"], ABSTENTION_LABEL)
        self.assertEqual(data["abstention_message"], ABSTENTION_MESSAGE)
        self.assertEqual(data["ood_mode"], "energy_confidence_fallback")
        self.assertEqual(len(data["probabilities"]), 5)

    def test_low_confidence_non_ood_still_abstains(self) -> None:
        fake_res = PredictionResult(
            predicted_class="Purslane",
            confidence=0.52,
            probabilities=_base_probs(),
            experiment=config.EXP_B_NAME,
            inference_time_ms=15.0,
            model_version="exp_b_illum_bg_aug:mobilenet_v3_small",
            config_status="ok",
            low_confidence_warning=True,
            is_ood=False,
            display_label="Purslane",
            abstention_message="",
            ood_mode="energy_confidence_fallback",
            energy_score=-1.9,
        )
        fake_pred = MagicMock()
        fake_pred.predict_pil.return_value = fake_res

        req, form = _make_predict_request(_sample_png_bytes(), experiment=config.EXP_B_NAME)
        with (
            patch.object(Request, "form", new=AsyncMock(return_value=form)),
            patch.object(web_api, "_get_predictor", return_value=fake_pred),
        ):
            resp = asyncio.run(web_api.predict_leaf(req))

        self.assertEqual(resp.status_code, 200)
        data = json.loads(resp.body.decode("utf-8"))
        self.assertTrue(data["abstained"])
        self.assertEqual(data["status_badge"], ABSTENTION_LABEL)
        self.assertEqual(data["display_label"], ABSTENTION_LABEL)
        self.assertEqual(data["abstention_message"], ABSTENTION_MESSAGE)

    def test_confident_in_domain_not_abstained(self) -> None:
        probs = {
            "Purslane": 0.01,
            "Radish Leaves": 0.01,
            "Red Amaranth": 0.01,
            "Spinach": 0.96,
            "Sweet Pumpkin Leaves": 0.01,
        }
        fake_res = PredictionResult(
            predicted_class="Spinach",
            confidence=0.96,
            probabilities=probs,
            experiment=config.EXP_A_NAME,
            inference_time_ms=11.1,
            model_version="exp_a_ordinary_aug:mobilenet_v3_small",
            config_status="ok",
            low_confidence_warning=False,
            is_ood=False,
            display_label="Spinach",
            abstention_message="",
            ood_mode="centroid_energy_confidence",
            energy_score=-6.1,
            max_cosine_similarity=0.88,
        )
        fake_pred = MagicMock()
        fake_pred.predict_pil.return_value = fake_res

        req, form = _make_predict_request(_sample_png_bytes())
        with (
            patch.object(Request, "form", new=AsyncMock(return_value=form)),
            patch.object(web_api, "_get_predictor", return_value=fake_pred),
        ):
            resp = asyncio.run(web_api.predict_leaf(req))

        self.assertEqual(resp.status_code, 200)
        data = json.loads(resp.body.decode("utf-8"))
        self.assertFalse(data["abstained"])
        self.assertEqual(data["status_badge"], "Prediction ready")
        self.assertEqual(data["display_label"], "Spinach")
        self.assertEqual(data["abstention_message"], "")


    def test_ood_scorer_never_crashes_on_malformed_logits(self) -> None:
        import torch

        detector = FeatureCentroidOODDetector()
        dec = detector.score(torch.tensor([float("nan"), 1.0, 2.0, 0.0, 0.0]))
        self.assertTrue(dec.is_ood)
        self.assertEqual(dec.mode, "error_fallback")
        self.assertEqual(dec.message, ABSTENTION_MESSAGE)


if __name__ == "__main__":
    unittest.main()
