"""Script de validación: pregunta "¿Qué es la entropía?" en modo normal y en streaming.

Correr:  python main.py
Cambiá LLM_PROVIDER en el .env (openai | anthropic | mock) y volvé a correr:
este archivo no cambia.
"""

import asyncio
import sys

from dotenv import load_dotenv

# En Windows la consola puede no ser UTF-8 y romperse al imprimir tildes o emojis
sys.stdout.reconfigure(encoding="utf-8")

load_dotenv()  # carga el .env antes de importar la configuración

from manager import AsyncLLMManager  # noqa: E402
from schemas import ChatMessage, ModelConfig  # noqa: E402


async def main():
    try:
        manager = AsyncLLMManager()
    except ValueError as error:  # por ejemplo: falta la API key o el proveedor no existe
        print(f"❌ {error}")
        return

    print(f"Proveedor: {manager.provider}\n")

    mensajes = [
        ChatMessage(
            role="system",
            content="Sos un profesor de física. Respondé en dos oraciones.",
        ),
        ChatMessage(role="user", content="¿Qué es la entropía?"),
    ]
    config = ModelConfig(temperature=0.5, max_tokens=200)

    # 1) Modo normal: esperamos la respuesta completa
    print("--- Modo normal ---")
    respuesta = await manager.generate(mensajes, config)
    if respuesta.ok:
        print(f"[{respuesta.provider}] {respuesta.content}")
    else:
        print(f"❌ {respuesta.error}")

    # 2) Modo streaming: mostramos cada pedacito apenas llega
    print("\n--- Modo streaming ---")
    async for pedazo in manager.stream(mensajes, config):
        print(pedazo, end="", flush=True)  # end="": no salta de línea; flush: muestra ya
    print()


if __name__ == "__main__":
    asyncio.run(main())  # arranca el event loop y ejecuta main()
