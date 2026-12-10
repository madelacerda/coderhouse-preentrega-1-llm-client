"""El "contrato" que tienen que cumplir todos los clientes de LLM."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from schemas import ChatMessage, ModelConfig, ModelResponse


class BaseLLMClient(ABC):
    """Interfaz común: cualquier proveedor se usa igual."""

    provider: str = "base"

    @abstractmethod
    async def generate(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> ModelResponse:
        """Devuelve la respuesta completa de una vez."""

    @abstractmethod
    def stream(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        """Devuelve la respuesta de a pedacitos (generador asíncrono de tokens)."""
