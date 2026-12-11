import time
from dataclasses import dataclass
from pydantic import BaseModel, ValidationError
from abc import ABC, abstractmethod

from src.config.settings import (
    get_settings, BLOCKED_CODES, RETRYABLE_CODES, 
    NO_RETRY_CODES, RETRYABLE_STATUS)
from src.utils.logging_config import get_logger
from src.llm.llm_engine import get_genai_client
from src.llm.greeting_guard import canned_reply


logger = get_logger(__name__)

class LLMError(Exception):
    """Custom exception for LLM-related errors."""
    pass

class LLMBlockedError(LLMError):
    """Input or output was blocked by a policy or safety filter."""

    def __init__(self, code: str, message: str ):
        super().__init__(f"LLMBlockedError: {code} - {message}")
        self.code = code

class LLMClient(ABC):
    """Abstract base class for LLM clients."""

    @abstractmethod
    def generate(self, system: str, user: str, schema: type[BaseModel] | None = None) -> "LLMResult":
        """Generate a response from the LLM based on user input."""
        pass

@dataclass
class LLMResult:
    """Dataclass to hold the result of an LLM operation."""
    text: str
    input_tokens: int | None
    output_tokens: int | None
    thought_tokens: int | None
    latency_s: float
    interaction_id: str | None

def _classify(exc: Exception) -> tuple[str | None, str | None]:
    """Pull an error code / HTTP status off an SDK exception, defensively.
    The Python exception classes aren't documented on the pages I read,
    so probe common attributes instead of importing a specific class."""
    code = next(
        (v for a in ("code", "error_code") if isinstance(v := getattr(exc, a, None), str)),
        None,
    )
    status = next(
        (v for a in ("status_code", "http_status") if isinstance(v := getattr(exc, a, None), int)),
        None,
    )
    return code, status

class GeminiClient(LLMClient):
    """"
    Client for interacting with the Google Gemini LLM API.
    """

    def __init__(self, max_retries: int = 3):
        cfg = get_settings().llm
        self.model = cfg.model
        self.client = get_genai_client()
        self.max_output_tokens = cfg.max_output_tokens
        self.temperature = cfg.temperature
        self.max_retries = max_retries
        self.thinking_level = getattr(cfg, "thinking_level", None)  # Default to 0 if not set

    def _create_with_retry(self, kwargs: dict):
        for attempt in range(self.max_retries + 1):
            try:
                return self.client.interactions.create(**kwargs)
            except Exception as e:
                code, status = _classify(e)
                if code in BLOCKED_CODES:
                    raise LLMBlockedError(code, str(e)) from e

                retryable = code in RETRYABLE_CODES or (
                    code not in NO_RETRY_CODES and status in RETRYABLE_STATUS
                )
                if retryable and attempt < self.max_retries:
                    wait = 2 ** attempt
                    logger.warning("Gemini error (code=%s status=%s); retry %d in %ds",
                                   code, status, attempt + 1, wait)
                    time.sleep(wait)
                    continue
                logger.exception("Gemini call failed (code=%s status=%s)", code, status)
                raise LLMError(f"Gemini call failed (code={code}, status={status})") from e
            
        
    def generate(self, system: str, user: str, schema: type[BaseModel] | None = None) -> LLMResult:

        if schema is None and (reply := canned_reply(user)):
            logger.info("Greeting detected; returning standby reply without calling the model")
            return LLMResult(
                text=reply,
                input_tokens=0,
                output_tokens=0,
                thought_tokens=0,
                latency_s=0.0,
                interaction_id=None,
            )
        gen_config = {
            "max_output_tokens": self.max_output_tokens,
            "temperature": self.temperature,
        }
        if self.thinking_level:
            gen_config["thinking_level"] = self.thinking_level

        kwargs = dict(
            model=self.model,
            input=user,
            system_instruction=system,      # interaction-scoped: sent on every call
            generation_config=gen_config,   # interaction-scoped: sent on every call
            store=False,                    # don't keep user questions server-side
        )
        if schema is not None:
            kwargs["response_format"] = {
                "type": "text",
                "mime_type": "application/json",
                "schema": schema.model_json_schema(),
            }

        start = time.perf_counter()
        interaction = self._create_with_retry(kwargs)
        latency = time.perf_counter() - start

        if interaction.status != "completed":
            raise LLMError(
                f"Interaction ended with status={interaction.status}, errors={interaction.errors}"
            )

        text = (interaction.output_text or "").strip()
        if not text:
            raise LLMError("Empty response from model")

        usage = interaction.usage
        result = LLMResult(
            text=text,
            input_tokens=getattr(usage, "total_input_tokens", None),
            output_tokens=getattr(usage, "total_output_tokens", None),
            thought_tokens=getattr(usage, "total_thought_tokens", None),
            latency_s=latency,
            interaction_id=interaction.id,
        )
        logger.info(
            "Gemini call: %.2fs | in=%s out=%s thought=%s",
            latency, result.input_tokens, result.output_tokens, result.thought_tokens,
        )
        return result

    def generate_structured(self, system: str, user: str, schema: type[BaseModel]):
        result = self.generate(system, user, schema=schema)
        try:
            return schema.model_validate_json(result.text), result
        except ValidationError as e:
            raise LLMError("Model returned JSON that doesn't match the schema") from e

if __name__ == "__main__":
    from src.prompts.prompt_loader import build_user_prompt
    context = "This is some context."
    question = "Hi"
    prompt = build_user_prompt(context, question)
    client = GeminiClient()
    result = client.generate(
        system=prompt,
        user=question
    )
    print(result.text)