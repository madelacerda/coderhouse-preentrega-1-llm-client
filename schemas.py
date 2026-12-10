"""Modelos de datos con Pydantic.

Pydantic valida los datos al crearlos: si algo no cumple las reglas, lanza un
ValidationError antes de que llegue a la API.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    """Un mensaje de la conversación."""

    # extra="forbid": un campo mal escrito (ej. "contnet") da error en vez de ignorarse
    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]  # solo acepta estos 3 valores
    content: str = Field(min_length=1)  # el texto no puede estar vacío


class ModelConfig(BaseModel):
    """Configuración del modelo para una llamada."""

    model_config = ConfigDict(extra="forbid")

    temperature: float = Field(default=0.7, ge=0, le=2)  # entre 0 y 2
    max_tokens: int = Field(default=300, gt=0)  # mayor que 0


class ModelResponse(BaseModel):
    """Respuesta con el mismo formato venga de OpenAI, Anthropic o el mock.

    Si algo falla, `error` trae un mensaje controlado y `content` queda vacío:
    así el programa nunca se corta por una excepción de la API.
    """

    provider: str
    content: str = ""
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None
