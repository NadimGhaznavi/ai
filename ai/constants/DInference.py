"""Wire and resource limits for the private pilot."""
from typing import Final


class DInference:
    MODEL: Final = "gpt-6.3-astra"
    HOST: Final = "api.openai.com"
    PROVIDER_TIMEOUT: Final = 120
    READ_TIMEOUT: Final = 10
    MAX_BODY: Final = 64 * 1024
    MAX_STREAM: Final = 8 * 1024 * 1024
    HEALTH: Final = "/health"
    BEGIN: Final = "/v1/attempts"
    FINISH: Final = "/v1/attempts/finish"
    USAGE: Final = "/v1/usage"
