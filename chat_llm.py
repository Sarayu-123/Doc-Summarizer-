"""
chat_llm.py — Robust wrapper for Google Gemini cloud LLM API calls.
Single Responsibility: Send assembled prompts to Gemini and return completion text.
Includes automatic model resolution and fallback if specific model tag is unavailable.
"""

import os
from typing import Optional, List
import google.generativeai as genai
import config

_cached_working_model: Optional[str] = None


def find_best_available_model(api_key: str) -> str:
    """Query available models from Google AI Studio and select the best chat model."""
    global _cached_working_model
    if _cached_working_model:
        return _cached_working_model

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
                _cached_working_model = candidate
                return candidate

        if supported_names:
            _cached_working_model = supported_names[0]
            return supported_names[0]
    except Exception:
        pass

    # Fallback to configured default
    return config.CHAT_MODEL


def generate_chat_response(prompt: str) -> str:
    """
    Send prompt to Google Gemini model and return text response.
    Handles automatic model fallback, rate-limits, and errors.
    """
    api_key = config.GOOGLE_API_KEY or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return (
            "⚠️ Google Gemini API Key is missing. "
            "Please set GOOGLE_API_KEY in your .env file or environment variables to enable generation."
        )

    # Resolve working model name
    model_name = _cached_working_model or find_best_available_model(api_key)

    try:
        genai.configure(api_key=api_key)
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
        return "No response generated from the model."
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
                    model = genai.GenerativeModel(
                        model_name=fallback_model,
                        generation_config=genai.types.GenerationConfig(
                            temperature=config.LLM_TEMPERATURE,
                            max_output_tokens=config.LLM_MAX_OUTPUT_TOKENS,
                        ),
                    )
                    res = model.generate_content(prompt)
                    if res and res.text:
                        return res.text.strip()
            except Exception as inner_e:
                error_msg = f"{error_msg} | Fallback failed: {inner_e}"

        if "429" in error_msg or "ResourceExhausted" in error_msg:
            return "⚠️ Gemini API rate limit reached. Please wait a moment before sending another message."
        elif "API_KEY_INVALID" in error_msg or "invalid" in error_msg.lower():
            return "⚠️ The provided GOOGLE_API_KEY appears to be invalid. Please verify your key at https://aistudio.google.com/."
        else:
            return f"⚠️ Error communicating with Gemini API: {error_msg}"
