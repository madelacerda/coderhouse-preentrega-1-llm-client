"""Cliente real de OpenAI, con el SDK asíncrono (AsyncOpenAI)."""

from openai import AsyncOpenAI, BadRequestError

from base import BaseLLMClient
from config import settings
from schemas import ModelResponse


def rechaza_temperature(error: BadRequestError) -> bool:
    """Algunos modelos (por ejemplo, los de razonamiento) solo aceptan la temperatura por defecto."""
    return "temperature" in str(error)


class OpenAIClient(BaseLLMClient):
    provider = "openai"

    def __init__(self):
        self.client = AsyncOpenAI(
            api_key=settings.openai_api_key.get_secret_value(),
            # Los reintentos los maneja AsyncLLMManager; así no se suman a los del SDK
            max_retries=0,
            timeout=settings.request_timeout,
        )
        self.model = settings.openai_model
        self.usar_temperature = True  # se apaga si el modelo no la acepta

    def _armar_pedido(self, messages, config):
        pedido = {
            "model": self.model,
            "messages": [m.model_dump() for m in messages],  # Pydantic → dict
            "max_completion_tokens": config.max_tokens,
        }
        if self.usar_temperature:
            pedido["temperature"] = config.temperature
        return pedido

    async def _crear(self, messages, config, **extra):
        """Llama a la API; si el modelo rechaza temperature, reintenta sin ella una vez."""
        try:
            return await self.client.chat.completions.create(
                **self._armar_pedido(messages, config), **extra
            )
        except BadRequestError as error:
            if not (self.usar_temperature and rechaza_temperature(error)):
                raise
            print(f"ℹ️  {self.model} no acepta temperature={config.temperature}; uso la del modelo")
            self.usar_temperature = False
            return await self.client.chat.completions.create(
                **self._armar_pedido(messages, config), **extra
            )

    async def generate(self, messages, config):
        # await: el event loop sigue libre mientras esperamos al modelo
        resp = await self._crear(messages, config)
        texto = resp.choices[0].message.content or ""
        return ModelResponse(provider=self.provider, content=texto)

    async def stream(self, messages, config):
        respuesta = await self._crear(messages, config, stream=True)  # de a pedazos
        async for chunk in respuesta:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
