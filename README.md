# Unified Async LLM Client

Pre-entrega 1 · Coderhouse. Cliente asíncrono de LLM con una interfaz común para
**OpenAI** y **Anthropic**, con streaming, validación con Pydantic y manejo de errores.

## Qué hace

- **Intercambiabilidad:** `OpenAIClient` y `AnthropicClient` heredan de `BaseLLMClient`.
  Cambiar de proveedor es cambiar `LLM_PROVIDER` en el `.env`; el código no cambia.
- **Asincronía:** usa los SDK asíncronos (`AsyncOpenAI`, `AsyncAnthropic`) con `await`,
  así el event loop nunca se bloquea.
- **Streaming:** `stream()` es un generador asíncrono que hace `yield` de cada fragmento
  de texto a medida que llega de la API.
- **Validación:** `ChatMessage` y `ModelConfig` (Pydantic) rechazan datos inválidos antes
  de llamar a la API (por ejemplo `temperature=3` o `max_tokens=0`).
- **Errores controlados:** los errores de red, timeout, rate limit y 5xx se reintentan con
  espera exponencial (2 s, 4 s, ...). Los que no tienen arreglo (API key inválida, cuota
  agotada) se devuelven como mensaje. El programa nunca se corta.

## Estructura

| Archivo | Contenido |
|---|---|
| `schemas.py` | Modelos Pydantic: `ChatMessage`, `ModelConfig`, `ModelResponse` |
| `config.py` | Lee y valida las variables del `.env` |
| `base.py` | Clase abstracta `BaseLLMClient` con `generate()` y `stream()` |
| `cliente_openai.py` | `OpenAIClient` (`AsyncOpenAI`) |
| `cliente_anthropic.py` | `AnthropicClient` (`AsyncAnthropic`) |
| `cliente_mock.py` | `MockClient`: respuesta fija, para probar sin API key ni internet |
| `manager.py` | `AsyncLLMManager`: elige el cliente según `LLM_PROVIDER` y maneja errores y reintentos |
| `main.py` | Script de validación: pregunta "¿Qué es la entropía?" en modo normal y en streaming |

## Instalación

Requiere **Python 3.12**.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Variables de entorno

Copiá `.env.example` como `.env` y completá tus datos:

```powershell
copy .env.example .env               # Linux/macOS: cp .env.example .env
```

| Variable | Obligatoria | Descripción |
|---|---|---|
| `LLM_PROVIDER` | Sí | `openai`, `anthropic` o `mock` |
| `OPENAI_API_KEY` | Si usás `openai` | API key de OpenAI |
| `OPENAI_MODEL` | No | Modelo de OpenAI (por defecto `gpt-6-luna`) |
| `ANTHROPIC_API_KEY` | Si usás `anthropic` | API key de Anthropic |
| `ANTHROPIC_MODEL` | No | Modelo de Anthropic (por defecto `claude-haiku-5-5`) |
| `REQUEST_TIMEOUT` | No | Segundos máximos por llamada (por defecto `30`) |
| `MAX_RETRIES` | No | Intentos ante errores temporales (por defecto `3`) |

El archivo `.env` está en `.gitignore`: tus keys nunca se suben al repositorio.

## Ejecución

```powershell
python main.py
```

Salida de ejemplo con `LLM_PROVIDER=openai`:

```
Proveedor: openai

--- Modo normal ---
[openai] La entropía es una magnitud física que describe cuántas configuraciones
microscópicas pueden corresponder a un mismo estado macroscópico...

--- Modo streaming ---
La entropía es una magnitud física que mide cuántas maneras microscópicas...
```

Con una API key inválida, el programa no se corta:

```
--- Modo normal ---
❌ API key inválida (AuthenticationError)

--- Modo streaming ---
[error] API key inválida (AuthenticationError)
```

## Uso desde código

```python
from manager import AsyncLLMManager
from schemas import ChatMessage, ModelConfig

manager = AsyncLLMManager()                     # o AsyncLLMManager(provider="anthropic")
mensajes = [ChatMessage(role="user", content="¿Qué es la entropía?")]
config = ModelConfig(temperature=0.5, max_tokens=200)

respuesta = await manager.generate(mensajes, config)
print(respuesta.content if respuesta.ok else respuesta.error)

async for pedazo in manager.stream(mensajes, config):
    print(pedazo, end="", flush=True)
```

## Notas por proveedor

- **Anthropic:** el mensaje `system` se manda aparte, no dentro de la lista de mensajes,
  y no se envía `temperature` porque los modelos actuales de Anthropic no lo aceptan.
- **OpenAI:** algunos modelos solo aceptan la temperatura por defecto. Si la API rechaza
  el valor de `temperature`, el cliente vuelve a intentar sin mandarlo y lo avisa por consola.
- Los reintentos automáticos de los SDK están desactivados (`max_retries=0`), porque los
  maneja `AsyncLLMManager` y así no se acumulan.

## Autor

Matías de la Cerda · Coderhouse, comisión 102140
