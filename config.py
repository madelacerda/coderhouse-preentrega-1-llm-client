"""Lee la configuración del archivo .env.

pydantic-settings usa python-dotenv por debajo para leer el .env, y además valida
los tipos (por ejemplo, que REQUEST_TIMEOUT sea un número).
"""

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Cada atributo se llena con la variable del mismo nombre (LLM_PROVIDER, OPENAI_API_KEY, ...)
    llm_provider: str = "mock"  # openai | anthropic | mock

    openai_api_key: SecretStr | None = None  # SecretStr: al imprimirlo muestra **********
    openai_model: str = "gpt-6-luna"

    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-haiku-5-5"

    request_timeout: float = 30  # segundos máximos por llamada
    max_retries: int = 3  # intentos ante errores temporales


settings = Settings()
