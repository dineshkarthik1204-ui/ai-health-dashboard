from __future__ import annotations

import json
import os
import random
import time
from typing import Any, Dict

import requests


def _extract_json_from_text(text: str) -> Dict[str, Any]:
    raw = text.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Fallback for responses that wrap JSON in extra text.
        start = raw.find("{")
        end = raw.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("Gemini response did not contain valid JSON.")
        return json.loads(raw[start : end + 1])


def predict_disease_api(symptom_text: str, api_key: str | None = None) -> Dict[str, str]:
    text = (symptom_text or "").strip()
    if not text:
        raise ValueError("Please enter symptoms.")

    api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Google API key is missing. Set GEMINI_API_KEY (or GOOGLE_API_KEY).")

    configured_model = os.getenv("GEMINI_MODEL", "").strip()
    model_candidates = [
        configured_model,
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
        "gemini-1.5-flash-latest",
        "gemini-1.5-flash",
    ]
    model_candidates = [m for m in model_candidates if m]
    api_versions = ["v1beta", "v1"]

    prompt = (
        "You are a medical triage assistant. Based on symptoms, provide a likely disease prediction. "
        "This is educational only and not a diagnosis.\n"
        "Return ONLY valid JSON with this exact schema:\n"
        "{\n"
        '  "predicted_disease": "<short disease name>",\n'
        '  "confidence_level": "<High|Medium|Low>",\n'
        '  "reasoning": "<1-3 concise sentences>"\n'
        "}\n"
        f"Symptoms: {text}"
    )

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
    }
    headers = {"Content-Type": "application/json"}

    data = None
    last_error: Exception | None = None
    saw_rate_limit = False
    retry_delays = [0.8, 1.6, 3.2]
    for api_version in api_versions:
        for model_name in model_candidates:
            endpoint = (
                f"https://generativelanguage.googleapis.com/{api_version}/models/"
                f"{model_name}:generateContent?key={api_key}"
            )
            for attempt in range(len(retry_delays) + 1):
                try:
                    response = requests.post(endpoint, headers=headers, json=payload, timeout=20)
                    response.raise_for_status()
                    data = response.json()
                    last_error = None
                    break
                except requests.HTTPError as exc:
                    status = getattr(exc.response, "status_code", None)
                    if status == 429:
                        saw_rate_limit = True
                        last_error = exc
                        if attempt < len(retry_delays):
                            time.sleep(retry_delays[attempt] + random.uniform(0.0, 0.35))
                            continue
                        break
                    # For unavailable model/version combos, try next candidate.
                    if status in (400, 404):
                        last_error = exc
                        break
                    raise RuntimeError("Google AI API request failed. Please try again.") from exc
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    if attempt < len(retry_delays):
                        time.sleep(retry_delays[attempt] + random.uniform(0.0, 0.35))
                        continue
                    break
            if data is not None:
                break
        if data is not None:
            break

    if data is None:
        if saw_rate_limit:
            raise RuntimeError(
                "Google AI API rate limit reached (429). Please wait 1-2 minutes and try again."
            )
        msg = (
            "Gemini API request failed for all model candidates. "
            "Set GEMINI_MODEL to a valid model for your key/project."
        )
        if last_error is not None:
            raise RuntimeError(msg) from last_error
        raise RuntimeError(msg)

    try:
        output_text = data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("Unexpected response format from Gemini API.") from exc

    parsed = _extract_json_from_text(output_text)
    result = {
        "predicted_disease": str(parsed.get("predicted_disease", "")).strip(),
        "confidence_level": str(parsed.get("confidence_level", "")).strip() or "Medium",
        "reasoning": str(parsed.get("reasoning", "")).strip() or "No reasoning provided.",
    }

    if not result["predicted_disease"]:
        raise RuntimeError("Gemini response missing predicted_disease.")

    return result
