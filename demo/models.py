"""The Claude models of `demo --claude`, and all that decides where your words go."""

import logging
import os
from typing import Final

import anthropic
import httpx2
from langchain_anthropic import ChatAnthropic
from langchain_core.exceptions import ModelRefusalError
from scripted import Talker

from agent_with_memory import ModelExtractor

# The two current models: https://platform.claude.com/docs/en/models/overview
CHAT, SMALL = "claude-sonnet-5-6", "claude-haiku-5-5"
# Thinking and text together may take this much:
# https://platform.claude.com/docs/en/build-with-claude/thinking/reference/configuration
MAX_TOKENS = 4_000
# Both models think by themselves, and take no temperature, top_p or top_k (the same page).
THINKING = {"type": "adaptive"}
# The least thinking, for short chat: https://platform.claude.com/docs/en/build-with-claude/effort
EFFORT: Final = "low"
# No retry: the SDK waits as long as Anthropic asks. https://platform.claude.com/docs/en/api/errors
TIMEOUT, MAX_RETRIES = 30, 0
# Given to the client, or `ANTHROPIC_BASE_URL` would decide.
API = "https://api.anthropic.com"

# What the page says of an error: https://platform.claude.com/docs/en/api/errors
ERRORS = {
    "authentication_error": "Anthropic did not accept the API key.",
    "invalid_request_error": "Anthropic refused the request, or a spend limit is reached.",
    "billing_error": "Anthropic could not bill your account.",
    "rate_limit_error": "Your key has reached a rate limit or a spend limit at Anthropic.",
    "overloaded_error": "Anthropic is overloaded. Try again in a little while.",
}
UNREACHED = "Anthropic could not be reached, or did not answer in time."
REFUSED_HALFWAY = (
    "Claude stopped here: it refused halfway. "
    "It may go on refusing in this conversation, so start a new one."
)
CUT = "Claude stopped here."
# What the page says of a turn without a reply, and under a reply that stopped halfway:
# https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons
STOPS = {
    "refusal": ("Claude refused to answer. Your message is kept.", REFUSED_HALFWAY),
    "max_tokens": ("Claude was cut off before it answered. Your message is kept.", CUT),
}
NOTICE = (
    "Claude replies, and says what counts as a fact. "
    "Your messages and the facts go to Anthropic and cost you money."
)


def said(error: BaseException) -> str | None:
    """One sentence of ours, and Anthropic's own words, which are for the page only."""
    if str(error).startswith("The call to the model failed"):
        # `ModelExtractor` says only the class of the error, which is named after its type.
        named = {f"Anthropic{kind.title().replace('_', '')}": s for kind, s in ERRORS.items()}
        named |= dict.fromkeys(("AnthropicConnectionError", "AnthropicTimeoutError"), UNREACHED)
        other = "Claude could not be asked for facts."
        return next((s for name, s in named.items() if name in str(error)), other)
    if isinstance(error, anthropic.APIConnectionError | httpx2.TransportError):
        return UNREACHED
    if not isinstance(error, anthropic.APIStatusError):
        return None
    # An error inside a stream comes with the status of the stream, which is 200.
    what = f" ({error.type})" if error.status_code == 200 else f" {error.status_code}"
    sentence = ERRORS.get(error.type or "", f"Anthropic answered with an error{what}.")
    return f"{sentence} Anthropic says: {error.api_message}" if error.api_message else sentence


def claude(key: str, url: str = API) -> Talker:
    # Both would log what is sent, if `ANTHROPIC_LOG` asks for it.
    for name in ("anthropic", "httpx2"):
        logging.getLogger(name).setLevel(logging.WARNING)
    # Nothing in the environment may take the words elsewhere, or replace the key with a header.
    os.environ.pop("ANTHROPIC_CUSTOM_HEADERS", None)
    client = anthropic.Anthropic(
        api_key=key,
        base_url=url,
        timeout=TIMEOUT,
        max_retries=MAX_RETRIES,
        http_client=anthropic.DefaultHttpxClient(trust_env=False),
        open_telemetry=False,
    )

    def model(name: str, streaming: bool = False) -> ChatAnthropic:
        return ChatAnthropic(
            model_name=name,
            client=client,
            max_tokens_to_sample=MAX_TOKENS,
            thinking=THINKING,
            effort=EFFORT,
            streaming=streaming,
            timeout=None,
            stop=None,
        )

    chat, extractor = model(CHAT, streaming=True), ModelExtractor(model(SMALL))
    return Talker(
        lambda fail, delay: (chat, extractor),
        NOTICE,
        out_of_reach="It also does not reach what Anthropic has received.",
        # A `RuntimeError` is `ModelExtractor`'s, when its call fails.
        errors=(anthropic.AnthropicError, httpx2.TransportError, ModelRefusalError, RuntimeError),
        said=said,
        stops=STOPS,
    )
