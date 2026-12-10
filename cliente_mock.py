"""Cliente FALSO: no llama a ninguna API. Sirve para probar sin internet y sin gastar."""

import asyncio

from base import BaseLLMClient
from schemas import ModelResponse

RESPUESTA = "La entropía mide el desorden de un sistema. Cuanto más desordenado está, mayor es su entropía."


class MockClient(BaseLLMClient):
    provider = "mock"

    async def generate(self, messages, config):
        await asyncio.sleep(0.5)  # simulamos la espera de la red sin bloquear
        return ModelResponse(provider=self.provider, content=RESPUESTA)

    async def stream(self, messages, config):
        for palabra in RESPUESTA.split():
            await asyncio.sleep(0.1)
            yield palabra + " "  # yield: entrega un pedacito y sigue con el próximo
