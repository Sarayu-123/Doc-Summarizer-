"""
chat_llm.py — Robust wrapper for Google Gemini cloud LLM API calls.
Single Responsibility: Send assembled prompts to Gemini and return completion text.
Includes automatic model resolution and fallback if specific model tag is unavailable.
"""

import hashlib
import os
import threading
from typing import Dict, Optional
import google.generativeai as genai
import config

_cached_models_by_key: Dict[str, str] = {}
_genai_lock = threading.Lock()


def _key_cache_id(api_key: str) -> str:
    """Hash API key for in-memory model cache lookup without storing raw secrets."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def _resolve_api_key(api_key: Optional[str] = None) -> str:
    """Prefer caller-provided key (BYOK), falling back to server environment config."""
    return (api_key or config.GOOGLE_API_KEY or os.getenv("GOOGLE_API_KEY") or "").strip()


def _generate_with_model(model_name: str, prompt: str) -> Optional[str]:
    """Invoke a configured Gemini model and return stripped response text."""
    model = genai.GenerativeModel(
        model_name=model_name,
        generation_config=genai.types.GenerationConfig(
            temperature=config.LLM_TEMPERATURE,
            max_output_tokens=config.LLM_MAX_OUTPUT_TOKENS,
        ),
    )
    response = model.generate_content(prompt)
    if response and response.text:
        return response.text.strip()
    return None


def find_best_available_model(api_key: str) -> str:
    """Query available models from Google AI Studio and select the best chat model."""
    cache_id = _key_cache_id(api_key)
    if cache_id in _cached_models_by_key:
        return _cached_models_by_key[cache_id]

    candidates_priority = [
        "gemini-3.6-flash",
        "gemini-2.5-flash-lite",
        "gemini-flash-latest",
        "gemini-pro-latest",
        "gemma-4-31b-it",
        "gemini-1.5-flash-latest",
    ]

    try:
        genai.configure(api_key=api_key)
        available = list(genai.list_models())
        supported_names = [
            m.name.replace("models/", "")
            for m in available
            if "generateContent" in getattr(m, "supported_generation_methods", [])
        ]

        # Match against priority list
        for candidate in candidates_priority:
            if candidate in supported_names or f"models/{candidate}" in [
                m.name for m in available
            ]:
                _cached_models_by_key[cache_id] = candidate
                return candidate

        if supported_names:
            _cached_models_by_key[cache_id] = supported_names[0]
            return supported_names[0]
    except Exception:
        pass

    # Fallback to configured default
    return config.CHAT_MODEL


def generate_chat_response(prompt: str, api_key: Optional[str] = None) -> str:
    """
    Send prompt to Google Gemini model and return text response.
    Supports per-request BYOK api_key or server-configured GOOGLE_API_KEY.
    Handles automatic model fallback, rate-limits, and errors.
    """
    effective_key = _resolve_api_key(api_key)
    if not effective_key:
        return (
            "⚠️ Google Gemini API Key is missing. "
            "Please enter your Gemini API key in the sidebar (or set GOOGLE_API_KEY in your .env / environment variables) to enable generation."
        )

    with _genai_lock:
        model_name = find_best_available_model(effective_key)
        try:
            genai.configure(api_key=effective_key)
            text = _generate_with_model(model_name, prompt)
            return text if text is not None else "No response generated from the model."
        except Exception as e:
            error_msg = str(e)

            # If 404 model not found, try auto-discovering the exact model ID from list_models
            if "404" in error_msg or "not found" in error_msg.lower():
                try:
                    available_models = [
                        m.name
                        for m in genai.list_models()
                        if "generateContent"
                        in getattr(m, "supported_generation_methods", [])
                    ]
                    if available_models:
                        fallback_model = available_models[0]
                        _cached_models_by_key[_key_cache_id(effective_key)] = fallback_model
                        text = _generate_with_model(fallback_model, prompt)
                        if text is not None:
                            return text
                except Exception as inner_e:
                    error_msg = f"{error_msg} | Fallback failed: {inner_e}"

            if "429" in error_msg or "ResourceExhausted" in error_msg:
                return "⚠️ Gemini API rate limit reached. Please wait a moment before sending another message."
            elif "API_KEY_INVALID" in error_msg or "invalid" in error_msg.lower():
                return "⚠️ The provided GOOGLE_API_KEY appears to be invalid. Please verify your key at https://aistudio.google.com/."
            else:
                return f"⚠️ Error communicating with Gemini API: {error_msg}"
