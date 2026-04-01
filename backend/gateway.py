from datetime import datetime
import argparse
import json
import logging
import os
import traceback
from typing import Dict, List

import numpy as np
import requests
import torch
import torch.nn as nn
from flask import Flask, jsonify, request
from flask_cors import CORS


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

AIGC_URL = os.getenv("AIGC_SERVICE_URL", "http://backend-aigc:5000")
INTENT_URL = os.getenv("INTENT_SERVICE_URL", "http://backend-intent:5000")
IMG_URL = os.getenv("IMG_SERVICE_URL", "http://backend-img:5000")
CALL_TIMEOUT = float(os.getenv("SERVICE_CALL_TIMEOUT", "120"))

FUSION_CHECKPOINT_PATH = os.getenv(
    "FUSION_CHECKPOINT_PATH",
    "/app/fusion_layer/fusion_dataset/train/model/fusion_model_v2/fusion_mlp_v1_best.pt",
)
FUSION_THRESHOLD = float(os.getenv("FUSION_THRESHOLD", "0.5"))

session = requests.Session()


class FusionMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: List[int], dropout: float):
        super().__init__()
        layers: List[nn.Module] = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class FusionRuntime:
    def __init__(self, checkpoint_path: str):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_path = checkpoint_path
        self.model = None
        self.feature_names: List[str] = []
        self.feature_mean = None
        self.feature_std = None
        self.loaded = False

    def load(self):
        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(f"fusion checkpoint not found: {self.checkpoint_path}")

        ckpt = torch.load(self.checkpoint_path, map_location=self.device)
        self.feature_names = ckpt.get("feature_names", [])
        if not self.feature_names:
            raise ValueError("feature_names missing in fusion checkpoint")

        input_dim = int(ckpt.get("input_dim", len(self.feature_names)))
        hidden_dims = ckpt.get("hidden_dims", [])
        dropout = float(ckpt.get("dropout", 0.0))

        model = FusionMLP(input_dim=input_dim, hidden_dims=hidden_dims, dropout=dropout).to(self.device)
        model.load_state_dict(ckpt["model_state"], strict=True)
        model.eval()

        self.feature_mean = np.asarray(ckpt.get("feature_mean"), dtype=np.float32)
        self.feature_std = np.asarray(ckpt.get("feature_std"), dtype=np.float32)
        if self.feature_mean.shape[0] != len(self.feature_names) or self.feature_std.shape[0] != len(self.feature_names):
            raise ValueError("feature_mean/feature_std shape mismatch")
        self.feature_std[self.feature_std < 1e-8] = 1.0

        self.model = model
        self.loaded = True
        logger.info("Fusion checkpoint loaded: %s", self.checkpoint_path)

    @staticmethod
    def _safe_float(x, default=0.0):
        try:
            if x is None:
                return default
            return float(x)
        except (TypeError, ValueError):
            return default

    def _feature_value(self, feature_name: str, agg: Dict):
        image_score = (agg.get("imageAigcScore") or {}).get("score")
        roberta_score = (agg.get("textAigcScore") or {}).get("score")
        intent = agg.get("textIntentScore") or {}

        if feature_name == "img_probability":
            return self._safe_float(image_score, 0.0)
        if feature_name == "roberta_p_fake":
            return self._safe_float(roberta_score, 0.0)
        if feature_name == "cbllm_fake_prob":
            return self._safe_float(intent.get("cbllm_fake_prob", intent.get("score", 0.0)), 0.0)
        if feature_name.startswith("cbllm_concept_"):
            idx = int(feature_name.split("_")[-1]) - 1
            concepts = intent.get("cbllm_concept_probs")
            if isinstance(concepts, list) and 0 <= idx < len(concepts):
                return self._safe_float(concepts[idx], 0.0)
            return 0.0
        return 0.0

    def predict(self, agg: Dict) -> float:
        if not self.loaded:
            raise RuntimeError("fusion model not loaded")

        row = [self._feature_value(name, agg) for name in self.feature_names]
        x = np.asarray(row, dtype=np.float32)
        x = (x - self.feature_mean) / self.feature_std

        xb = torch.from_numpy(x).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logit = self.model(xb)
            prob_fake = torch.sigmoid(logit).item()
        return float(prob_fake)


fusion_runtime = FusionRuntime(FUSION_CHECKPOINT_PATH)


def _post_json(base_url: str, path: str, payload: Dict) -> Dict:
    url = f"{base_url}{path}"
    resp = session.post(url, json=payload, timeout=CALL_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def _aggregate_predictions(payload: Dict) -> Dict:
    aigc = _post_json(AIGC_URL, "/api/detect", payload)
    intent = _post_json(INTENT_URL, "/api/detect", payload)
    img = _post_json(IMG_URL, "/api/detect", payload)

    merged = {
        "title": payload.get("title", ""),
        "sourceUrl": payload.get("sourceUrl"),
        "textAigcScore": aigc.get("textAigcScore"),
        "textIntentScore": intent.get("textIntentScore"),
        "imageAigcScore": img.get("imageAigcScore"),
        "upstream": {
            "aigc": {"service": AIGC_URL},
            "intent": {"service": INTENT_URL},
            "img": {"service": IMG_URL},
        },
    }

    final_score = fusion_runtime.predict(merged)
    merged["finalScore"] = final_score
    merged["finalLabel"] = "Highly Likely Fake" if final_score >= FUSION_THRESHOLD else "Likely Real"
    merged["finalConfidence"] = float(abs(final_score - 0.5) * 2)
    merged["fusion"] = {
        "model": "FusionMLP",
        "checkpoint_path": fusion_runtime.checkpoint_path,
        "decision_threshold": FUSION_THRESHOLD,
        "feature_names": fusion_runtime.feature_names,
    }
    merged["analyzedAt"] = datetime.now().isoformat()

    return merged


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "healthy",
            "gateway": True,
            "aigc_url": AIGC_URL,
            "intent_url": INTENT_URL,
            "img_url": IMG_URL,
            "fusion_loaded": fusion_runtime.loaded,
            "fusion_checkpoint": fusion_runtime.checkpoint_path,
            "timestamp": datetime.now().isoformat(),
        }
    )


@app.route("/api/detect", methods=["POST"])
def detect():
    try:
        payload = request.get_json() or {}
        if not payload.get("title") or not payload.get("content"):
            return jsonify({"error": "Bad Request", "message": "Missing required fields: title, content"}), 400

        result = _aggregate_predictions(payload)
        return jsonify(result)
    except requests.RequestException as e:
        logger.error("Upstream service error: %s", e)
        return jsonify({"error": "Upstream Error", "message": str(e)}), 502
    except Exception as e:
        logger.error("Gateway detect error: %s", e)
        logger.error(traceback.format_exc())
        return jsonify({"error": "Internal Server Error", "message": str(e)}), 500


@app.route("/api/crawl", methods=["POST"])
def crawl_passthrough():
    try:
        payload = request.get_json() or {}
        if not payload.get("url"):
            return jsonify({"error": "Bad Request", "message": "Missing required field: url"}), 400
        data = _post_json(AIGC_URL, "/api/crawl", payload)
        return jsonify(data)
    except requests.RequestException as e:
        return jsonify({"error": "Upstream Error", "message": str(e)}), 502


@app.route("/api/detect-from-url", methods=["POST"])
def detect_from_url():
    try:
        payload = request.get_json() or {}
        if not payload.get("url"):
            return jsonify({"error": "Bad Request", "message": "Missing required field: url"}), 400

        crawl = _post_json(AIGC_URL, "/api/crawl", {"url": payload["url"]})
        title = crawl.get("title", "")
        content = crawl.get("content", "")
        images = crawl.get("imageUrls") or []

        detect_payload = {
            "title": title,
            "content": content,
            "imageUrl": images[0] if images else None,
            "sourceUrl": payload["url"],
            "debugImageAigc": bool(payload.get("debugImageAigc", False)),
        }
        result = _aggregate_predictions(detect_payload)
        return jsonify(result)
    except requests.RequestException as e:
        return jsonify({"error": "Upstream Error", "message": str(e)}), 502
    except Exception as e:
        logger.error("Gateway detect-from-url error: %s", e)
        logger.error(traceback.format_exc())
        return jsonify({"error": "Internal Server Error", "message": str(e)}), 500


def main():
    parser = argparse.ArgumentParser(description="Gateway API server")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    fusion_runtime.load()
    logger.info("Gateway ready")
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)


if __name__ == "__main__":
    main()
