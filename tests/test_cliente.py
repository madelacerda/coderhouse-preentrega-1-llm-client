"""Tests del Unified Async LLM Client.

No llaman a ninguna API real: los errores (red, rate limit, key inválida, timeout)
se simulan con clientes falsos, así corren sin internet y sin API keys.

Correr desde la raíz del proyecto:  python -m unittest discover -s tests -v
"""

import asyncio
import inspect
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import anthropic
import httpx2
import openai
from pydantic import SecretStr, ValidationError

from base import BaseLLMClient
from cliente_anthropic import AnthropicClient
from cliente_mock import MockClient
from cliente_openai import OpenAIClient
from config import settings
from manager import AsyncLLMManager
from schemas import ChatMessage, ModelConfig, ModelResponse

MENSAJES = [ChatMessage(role="user", content="¿Qué es la entropía?")]
CONFIG = ModelConfig(temperature=0.5, max_tokens=50)
PEDIDO = httpx2.Request("POST", "https://api.ejemplo.com")


# --- Errores simulados, iguales a los que lanzan los SDK -------------------------

def error_de_red():
    return openai.APIConnectionError(request=PEDIDO)


def error_rate_limit():
    return anthropic.RateLimitError(
        "Rate limit", response=httpx2.Response(429, request=PEDIDO), body=None
    )


def error_key_invalida():
    return openai.AuthenticationError(
        "Invalid API key", response=httpx2.Response(401, request=PEDIDO), body=None
    )


def error_temperature(sdk):
    return sdk.BadRequestError(
        "Unsupported value: 'temperature'",
        response=httpx2.Response(400, request=PEDIDO),
        body=None,
    )


class ClienteQueFalla(BaseLLMClient):
    """Lanza los errores de la lista (uno por llamada) y después responde bien."""

    provider = "falso"

    def __init__(self, errores, tokens=("Hola ", "mundo")):
        self.errores = list(errores)
        self.tokens = tokens
        self.llamadas = 0

    async def generate(self, messages, config):
        self.llamadas += 1
        if self.errores:
            raise self.errores.pop(0)
        return ModelResponse(provider=self.provider, content="".join(self.tokens))

    async def stream(self, messages, config):
        self.llamadas += 1
        if self.errores:
            raise self.errores.pop(0)
        for token in self.tokens:
            yield token


class ClienteQueSeCortaAMitad(BaseLLMClient):
    """Manda un token y después se cae la red."""

    provider = "falso"

    async def generate(self, messages, config):
        raise NotImplementedError

    async def stream(self, messages, config):
        yield "La entropía "
        raise error_de_red()


class ClienteLento(BaseLLMClient):
    """Nunca responde: sirve para probar el timeout."""

    provider = "falso"

    async def generate(self, messages, config):
        await asyncio.Event().wait()

    async def stream(self, messages, config):
        await asyncio.Event().wait()
        yield ""


def manager_con(cliente, max_retries=3, timeout=30):
    manager = AsyncLLMManager(provider="mock", max_retries=max_retries, timeout=timeout)
    manager.client = cliente
    return manager


async def juntar(stream):
    return "".join([pedazo async for pedazo in stream])


# --- 1) Validación con Pydantic --------------------------------------------------

class TestSchemas(unittest.TestCase):
    def test_mensaje_valido(self):
        mensaje = ChatMessage(role="user", content="hola")
        self.assertEqual(mensaje.model_dump(), {"role": "user", "content": "hola"})

    def test_role_invalido(self):
        with self.assertRaises(ValidationError):
            ChatMessage(role="robot", content="hola")

    def test_content_vacio(self):
        with self.assertRaises(ValidationError):
            ChatMessage(role="user", content="")

    def test_campo_desconocido(self):
        with self.assertRaises(ValidationError):
            ChatMessage(role="user", content="hola", contnet="typo")

    def test_temperatura_en_los_limites(self):
        self.assertEqual(ModelConfig(temperature=0).temperature, 0)
        self.assertEqual(ModelConfig(temperature=2).temperature, 2)

    def test_temperatura_fuera_de_rango(self):
        for valor in (-0.1, 2.1):
            with self.subTest(temperature=valor), self.assertRaises(ValidationError):
                ModelConfig(temperature=valor)

    def test_max_tokens_debe_ser_mayor_que_cero(self):
        for valor in (0, -5):
            with self.subTest(max_tokens=valor), self.assertRaises(ValidationError):
                ModelConfig(max_tokens=valor)

    def test_config_campo_desconocido(self):
        with self.assertRaises(ValidationError):
            ModelConfig(temperatura=0.5)


# --- 2) Abstracción: BaseLLMClient + AsyncLLMManager ------------------------------

class TestAbstraccion(unittest.TestCase):
    def test_base_no_se_puede_instanciar(self):
        with self.assertRaises(TypeError):
            BaseLLMClient()

    def test_un_cliente_incompleto_no_se_puede_instanciar(self):
        class SinStream(BaseLLMClient):
            async def generate(self, messages, config): ...

        with self.assertRaises(TypeError):
            SinStream()

    def test_los_clientes_heredan_de_la_base_y_son_async(self):
        for clase in (OpenAIClient, AnthropicClient, MockClient):
            with self.subTest(cliente=clase.__name__):
                self.assertTrue(issubclass(clase, BaseLLMClient))
                self.assertTrue(inspect.iscoroutinefunction(clase.generate))
                self.assertTrue(inspect.isasyncgenfunction(clase.stream))

    @patch.object(settings, "openai_api_key", SecretStr("sk-test"))
    @patch.object(settings, "anthropic_api_key", SecretStr("sk-ant-test"))
    def test_el_manager_elige_segun_el_proveedor(self):
        casos = {"openai": OpenAIClient, "anthropic": AnthropicClient, "mock": MockClient}
        for proveedor, clase in casos.items():
            with self.subTest(proveedor=proveedor):
                self.assertIsInstance(AsyncLLMManager(provider=proveedor).get_client(), clase)

    @patch.object(settings, "llm_provider", "anthropic")
    @patch.object(settings, "anthropic_api_key", SecretStr("sk-ant-test"))
    def test_el_manager_lee_llm_provider(self):
        self.assertIsInstance(AsyncLLMManager().get_client(), AnthropicClient)

    @patch.object(settings, "openai_api_key", SecretStr("sk-test"))
    def test_proveedor_sin_importar_mayusculas(self):
        self.assertIsInstance(AsyncLLMManager(provider=" OpenAI ").get_client(), OpenAIClient)

    def test_proveedor_desconocido(self):
        with self.assertRaisesRegex(ValueError, "Proveedor desconocido"):
            AsyncLLMManager(provider="gemini")

    @patch.object(settings, "openai_api_key", None)
    def test_falta_la_api_key(self):
        with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
            AsyncLLMManager(provider="openai")


# --- 3) Asincronía y streaming ---------------------------------------------------

class TestAsincroniaYStreaming(unittest.IsolatedAsyncioTestCase):
    async def test_stream_es_un_generador_asincrono(self):
        manager = AsyncLLMManager(provider="mock")
        self.assertTrue(inspect.isasyncgen(manager.stream(MENSAJES, CONFIG)))

    async def test_stream_entrega_los_tokens_en_orden(self):
        manager = manager_con(ClienteQueFalla([], tokens=("La ", "entropía ", "mide")))
        pedazos = [p async for p in manager.stream(MENSAJES, CONFIG)]
        self.assertEqual(pedazos, ["La ", "entropía ", "mide"])

    async def test_stream_y_generate_dan_el_mismo_texto(self):
        manager = AsyncLLMManager(provider="mock")
        completo = await manager.generate(MENSAJES, CONFIG)
        por_partes = await juntar(manager.stream(MENSAJES, CONFIG))
        self.assertEqual(completo.content, por_partes.strip())

    async def test_no_bloquea_el_event_loop(self):
        # 3 pedidos de 0.5 s cada uno: en paralelo tardan ~0.5 s, no 1.5 s
        manager = AsyncLLMManager(provider="mock")
        inicio = time.perf_counter()
        respuestas = await asyncio.gather(*(manager.generate(MENSAJES, CONFIG) for _ in range(3)))
        self.assertLess(time.perf_counter() - inicio, 1.0)
        self.assertTrue(all(r.ok for r in respuestas))


# --- 4) Resiliencia y manejo de errores ------------------------------------------

@patch("manager.asyncio.sleep", new_callable=AsyncMock)  # sin esperar el backoff real
class TestResiliencia(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        # Silenciamos los avisos de reintento para que la salida de los tests quede limpia
        silenciar = patch("builtins.print")
        silenciar.start()
        self.addCleanup(silenciar.stop)

    async def test_reintenta_ante_rate_limit_y_responde(self, sleep):
        cliente = ClienteQueFalla([error_rate_limit(), error_rate_limit()])
        respuesta = await manager_con(cliente).generate(MENSAJES, CONFIG)

        self.assertTrue(respuesta.ok)
        self.assertEqual(cliente.llamadas, 3)
        self.assertEqual([c.args[0] for c in sleep.await_args_list], [2, 4])  # backoff exponencial

    async def test_red_caida_devuelve_error_controlado(self, sleep):
        cliente = ClienteQueFalla([error_de_red()] * 3)
        respuesta = await manager_con(cliente).generate(MENSAJES, CONFIG)

        self.assertFalse(respuesta.ok)
        self.assertIn("Error de red", respuesta.error)
        self.assertEqual(cliente.llamadas, 3)

    async def test_key_invalida_no_reintenta(self, sleep):
        cliente = ClienteQueFalla([error_key_invalida()])
        respuesta = await manager_con(cliente).generate(MENSAJES, CONFIG)

        self.assertIn("API key inválida", respuesta.error)
        self.assertEqual(cliente.llamadas, 1)
        sleep.assert_not_awaited()

    async def test_timeout_devuelve_error_controlado(self, sleep):
        manager = manager_con(ClienteLento(), max_retries=2, timeout=0.05)
        respuesta = await manager.generate(MENSAJES, CONFIG)

        self.assertFalse(respuesta.ok)
        self.assertIn("tardó demasiado", respuesta.error)

    async def test_stream_reintenta_si_falla_antes_del_primer_token(self, sleep):
        cliente = ClienteQueFalla([error_rate_limit()])
        texto = await juntar(manager_con(cliente).stream(MENSAJES, CONFIG))

        self.assertEqual(texto, "Hola mundo")
        self.assertEqual(cliente.llamadas, 2)

    async def test_stream_cortado_a_mitad_no_rompe_el_programa(self, sleep):
        texto = await juntar(manager_con(ClienteQueSeCortaAMitad()).stream(MENSAJES, CONFIG))

        self.assertTrue(texto.startswith("La entropía "))
        self.assertIn("[stream interrumpido]", texto)

    async def test_stream_con_key_invalida(self, sleep):
        cliente = ClienteQueFalla([error_key_invalida()])
        texto = await juntar(manager_con(cliente).stream(MENSAJES, CONFIG))

        self.assertIn("[error] API key inválida", texto)
        self.assertEqual(cliente.llamadas, 1)

    async def test_stream_red_caida_siempre(self, sleep):
        cliente = ClienteQueFalla([error_de_red()] * 3)
        texto = await juntar(manager_con(cliente).stream(MENSAJES, CONFIG))

        self.assertIn("Sin respuesta tras 3 intentos", texto)

    async def test_error_inesperado_tampoco_corta_el_programa(self, sleep):
        cliente = ClienteQueFalla([TypeError("algo raro"), TypeError("algo raro")])
        manager = manager_con(cliente)

        respuesta = await manager.generate(MENSAJES, CONFIG)
        texto = await juntar(manager.stream(MENSAJES, CONFIG))

        self.assertIn("Error inesperado (TypeError)", respuesta.error)
        self.assertIn("[error] Error inesperado (TypeError)", texto)


# --- 5) Modelos que no aceptan temperature ---------------------------------------

class TestTemperatureNoSoportada(unittest.IsolatedAsyncioTestCase):
    @patch.object(settings, "openai_api_key", SecretStr("sk-test"))
    async def test_openai_reintenta_sin_temperature(self):
        cliente = OpenAIClient()
        ok = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="hola"))])
        cliente.client.chat.completions.create = AsyncMock(
            side_effect=[error_temperature(openai), ok]
        )

        with patch("builtins.print"):
            respuesta = await cliente.generate(MENSAJES, CONFIG)

        self.assertEqual(respuesta.content, "hola")
        llamadas = cliente.client.chat.completions.create.await_args_list
        self.assertIn("temperature", llamadas[0].kwargs)
        self.assertNotIn("temperature", llamadas[1].kwargs)

    @patch.object(settings, "anthropic_api_key", SecretStr("sk-ant-test"))
    async def test_anthropic_no_manda_temperature(self):
        # El SDK actual de Anthropic ya no acepta temperature
        cliente = AnthropicClient()
        ok = SimpleNamespace(content=[SimpleNamespace(type="text", text="hola")])
        cliente.client.messages.create = AsyncMock(return_value=ok)

        respuesta = await cliente.generate(MENSAJES, CONFIG)

        self.assertEqual(respuesta.content, "hola")
        self.assertNotIn("temperature", cliente.client.messages.create.await_args.kwargs)

    @patch.object(settings, "anthropic_api_key", SecretStr("sk-ant-test"))
    async def test_anthropic_manda_el_system_aparte(self):
        cliente = AnthropicClient()
        mensajes = [
            ChatMessage(role="system", content="Sos profe de física."),
            ChatMessage(role="user", content="¿Qué es la entropía?"),
        ]
        pedido = cliente._armar_pedido(mensajes, CONFIG)

        self.assertEqual(pedido["system"], "Sos profe de física.")
        self.assertEqual(pedido["messages"], [{"role": "user", "content": "¿Qué es la entropía?"}])


if __name__ == "__main__":
    unittest.main()
