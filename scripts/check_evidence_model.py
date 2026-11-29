"""Probe the configured evidence model with a tiny, non-personal JSON request.

Run from the project root: .venv/bin/python -m scripts.check_evidence_model
Prints only the parsed probe and sanitized failure categories, never credentials.
"""
import json

from backend.web.verify import _json_model, json_model_diagnostic


if __name__ == "__main__":
    response, model = _json_model('Return {"ok":true}. This is a connectivity and JSON-format probe.', {"probe": "healthnest-evidence"})
    print(json.dumps({"working": isinstance(response, dict) and response.get("ok") is True,
                      "model": model, "diagnostic": json_model_diagnostic()}, indent=2))
