"""El "contrato" que tienen que cumplir todos los clientes de LLM."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from schemas import ChatMessage, ModelConfig, ModelResponse


class BaseLLMClient(ABC):
    """Interfaz común: cualquier proveedor se usa igual.

    No se puede instanciar directamente: cada proveedor (OpenAIClient,
    AnthropicClient, MockClient) tiene que implementar generate() y stream().
    """

    provider: str = "base"

    @abstractmethod
    async def generate(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> ModelResponse:
        """Devuelve la respuesta completa de una vez."""
        raise NotImplementedError

    @abstractmethod
    async def stream(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        """Generador asíncrono: devuelve los tokens a medida que llegan.

        Se consume con:  async for pedazo in cliente.stream(...)
        """
        raise NotImplementedError
        yield  # nunca se ejecuta: hace que este método sea un generador asíncrono
