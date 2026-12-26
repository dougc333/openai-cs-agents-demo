"""Model choices are read once when the backend starts."""

import os

from agents import ModelSettings, OpenAIChatCompletionsModel
from agents.models import get_default_model_settings
from openai import AsyncOpenAI
from openai.types.shared import Reasoning

_LUNA = "gpt-6-luna"
_AGENT_MODEL_NAME = os.getenv("OPENAI_AGENT_MODEL", "").strip() or "gpt-5.2"
_GUARDRAIL_MODEL_NAME = os.getenv("OPENAI_GUARDRAIL_MODEL", "").strip() or _LUNA
_BASE_URL = os.getenv("OPENAI_BASE_URL", "").strip()

if _BASE_URL:
    _client = AsyncOpenAI(base_url=_BASE_URL, api_key=os.getenv("OPENAI_API_KEY", ""))
    AGENT_MODEL: str | OpenAIChatCompletionsModel = OpenAIChatCompletionsModel(
        model=_AGENT_MODEL_NAME, openai_client=_client
    )
    GUARDRAIL_MODEL: str | OpenAIChatCompletionsModel = OpenAIChatCompletionsModel(
        model=_GUARDRAIL_MODEL_NAME, openai_client=_client
    )
else:
    AGENT_MODEL = _AGENT_MODEL_NAME
    GUARDRAIL_MODEL = _GUARDRAIL_MODEL_NAME


def guardrail_settings() -> ModelSettings:
    # Both classifiers block the first response. Luna defaults to medium reasoning.
    if _GUARDRAIL_MODEL_NAME == _LUNA:
        return ModelSettings(reasoning=Reasoning(effort="none"), verbosity="low")
    return get_default_model_settings(_GUARDRAIL_MODEL_NAME)
