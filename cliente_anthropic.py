"""Cliente real de Anthropic (Claude), con el SDK asíncrono (AsyncAnthropic)."""

from anthropic import AsyncAnthropic

from base import BaseLLMClient
from config import settings
from schemas import ModelResponse


class AnthropicClient(BaseLLMClient):
    provider = "anthropic"

    def __init__(self):
        self.client = AsyncAnthropic(
            api_key=settings.anthropic_api_key.get_secret_value(),
            # Los reintentos los maneja AsyncLLMManager; así no se suman a los del SDK
            max_retries=0,
            timeout=settings.request_timeout,
        )
        self.model = settings.anthropic_model

    def _armar_pedido(self, messages, config):
        # Anthropic recibe el mensaje "system" aparte, no dentro de la lista
        system = " ".join(m.content for m in messages if m.role == "system")
        resto = [m.model_dump() for m in messages if m.role != "system"]

        pedido = {
            "model": self.model,
            "messages": resto,
            "max_tokens": config.max_tokens,  # en Anthropic es obligatorio
            # temperature NO se manda: la versión actual del SDK de Anthropic ya no
            # acepta ese parámetro (lanza TypeError). ModelConfig la valida igual,
            # y OpenAI sí la usa.
        }
        if system:
            pedido["system"] = system
        return pedido

    async def generate(self, messages, config):
        resp = await self.client.messages.create(**self._armar_pedido(messages, config))
        # La respuesta viene en bloques; juntamos solo los de texto
        texto = "".join(b.text for b in resp.content if b.type == "text")
        return ModelResponse(provider=self.provider, content=texto)

    async def stream(self, messages, config):
        async with self.client.messages.stream(
            **self._armar_pedido(messages, config)
        ) as respuesta:
            async for pedazo in respuesta.text_stream:
                yield pedazo
