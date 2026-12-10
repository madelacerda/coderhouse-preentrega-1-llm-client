"""AsyncLLMManager: elige el proveedor según el .env y maneja los errores.

Es la versión ampliada de la "fábrica" de la clase:
  1. Lee LLM_PROVIDER del .env y crea OpenAIClient, AnthropicClient o MockClient.
  2. generate(): timeout + reintentos con espera exponencial ante errores temporales
     (rate limit, red, timeout, error 5xx del servidor).
  3. stream(): si falla antes del primer token, reintenta; si falla a mitad de camino,
     corta prolijamente con un mensaje.
  4. Errores sin arreglo (API key inválida, cuota agotada, pedido mal armado) se
     devuelven como mensaje controlado: el programa nunca se corta.
  5. Cualquier otro error inesperado también se devuelve como mensaje (último resguardo).
"""

import asyncio
from collections.abc import AsyncIterator

import anthropic
import openai

from base import BaseLLMClient
from cliente_anthropic import AnthropicClient
from cliente_mock import MockClient
from cliente_openai import OpenAIClient
from config import settings
from schemas import ChatMessage, ModelConfig, ModelResponse

# Errores en los que vale la pena esperar y volver a intentar
ERRORES_TEMPORALES = (
    openai.RateLimitError,  # 429: demasiados pedidos
    openai.APIConnectionError,  # problema de red (incluye APITimeoutError)
    openai.InternalServerError,  # 5xx: falla momentánea del servidor
    anthropic.RateLimitError,
    anthropic.APIConnectionError,
    anthropic.InternalServerError,
    TimeoutError,  # nuestro propio timeout (asyncio.timeout)
)

# Errores en los que reintentar no sirve (key inválida, modelo inexistente, etc.)
ERRORES_DEFINITIVOS = (openai.APIError, anthropic.APIError)

CLIENTES = {
    "openai": (OpenAIClient, "openai_api_key", "OPENAI_API_KEY"),
    "anthropic": (AnthropicClient, "anthropic_api_key", "ANTHROPIC_API_KEY"),
    "mock": (MockClient, None, None),
}


def describir_error(error: Exception) -> str:
    """Convierte una excepción en un mensaje corto y entendible."""
    nombre = type(error).__name__
    if isinstance(error, (openai.RateLimitError, anthropic.RateLimitError)):
        return f"Límite de tasa o de cuota alcanzado ({nombre})"
    if isinstance(error, (openai.AuthenticationError, anthropic.AuthenticationError)):
        return f"API key inválida ({nombre})"
    if isinstance(error, (TimeoutError, openai.APITimeoutError, anthropic.APITimeoutError)):
        return f"La API tardó demasiado en responder ({nombre})"
    if isinstance(error, (openai.APIConnectionError, anthropic.APIConnectionError)):
        return f"Error de red: no se pudo conectar con la API ({nombre})"
    return f"Error del proveedor ({nombre}): {error}"


class AsyncLLMManager:
    """Punto de entrada único: el resto del programa no sabe qué proveedor hay detrás."""

    def __init__(
        self,
        provider: str | None = None,
        max_retries: int | None = None,
        timeout: float | None = None,
    ):
        self.provider = (provider or settings.llm_provider).strip().lower()
        self.max_retries = max_retries or settings.max_retries
        self.timeout = timeout or settings.request_timeout
        self.client = self._crear_cliente()

    def get_client(self) -> BaseLLMClient:
        """Devuelve el cliente elegido según LLM_PROVIDER (sin el manejo de errores del manager)."""
        return self.client

    def _crear_cliente(self) -> BaseLLMClient:
        if self.provider not in CLIENTES:
            opciones = ", ".join(CLIENTES)
            raise ValueError(f"Proveedor desconocido: '{self.provider}'. Usá: {opciones}")

        clase, campo_key, variable = CLIENTES[self.provider]
        if campo_key and not getattr(settings, campo_key):
            raise ValueError(f"Falta {variable} en el .env")
        return clase()

    async def _esperar_antes_de_reintentar(self, intento: int, error: Exception) -> None:
        print(f"⚠️  {describir_error(error)}. Intento {intento} de {self.max_retries}")
        if intento < self.max_retries:
            await asyncio.sleep(2**intento)  # backoff exponencial: 2 s, 4 s, ...

    async def generate(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> ModelResponse:
        """Respuesta completa. Nunca lanza excepciones de la API: devuelve el error en la respuesta."""
        ultimo_error: Exception | None = None

        for intento in range(1, self.max_retries + 1):
            try:
                async with asyncio.timeout(self.timeout):
                    return await self.client.generate(messages, config)
            except ERRORES_TEMPORALES as error:
                ultimo_error = error
                await self._esperar_antes_de_reintentar(intento, error)
            except ERRORES_DEFINITIVOS as error:
                return ModelResponse(provider=self.provider, error=describir_error(error))
            except Exception as error:  # último resguardo: nada corta el programa
                return ModelResponse(
                    provider=self.provider, error=f"Error inesperado ({type(error).__name__}): {error}"
                )

        return ModelResponse(
            provider=self.provider,
            error=f"Sin respuesta tras {self.max_retries} intentos: {describir_error(ultimo_error)}",
        )

    async def stream(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        """Generador asíncrono de tokens. Si algo falla, emite un mensaje controlado y termina."""
        for intento in range(1, self.max_retries + 1):
            recibio_tokens = False
            try:
                async for pedazo in self.client.stream(messages, config):
                    recibio_tokens = True
                    yield pedazo
                return  # terminó bien
            except ERRORES_TEMPORALES as error:
                if recibio_tokens:
                    # Ya mostramos parte del texto: reintentar lo duplicaría
                    yield f"\n[stream interrumpido] {describir_error(error)}"
                    return
                await self._esperar_antes_de_reintentar(intento, error)
            except ERRORES_DEFINITIVOS as error:
                yield f"[error] {describir_error(error)}"
                return
            except Exception as error:  # último resguardo: nada corta el programa
                yield f"[error] Error inesperado ({type(error).__name__}): {error}"
                return

        yield f"[error] Sin respuesta tras {self.max_retries} intentos"
