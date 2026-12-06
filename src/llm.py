"""Cliente de generación estructurada con Ollama."""

import json
from typing import TypeVar

from ollama import Client
from pydantic import BaseModel

from .config import LLM_MODEL, OLLAMA_BASE_URL

Respuesta = TypeVar("Respuesta", bound=BaseModel)


class LLM:
    def __init__(self, modelo: str = LLM_MODEL):
        """Configura el modelo y crea su cliente de Ollama."""
        self.modelo = modelo
        self._cliente = Client(host=OLLAMA_BASE_URL, timeout=300)

    def close(self) -> None:
        """Cierra el cliente de Ollama y libera sus conexiones."""
        self._cliente.close()

    def generar(
        self,
        *,
        instrucciones: str,
        entrada: str,
        esquema: type[Respuesta],
        temperatura: float,
        max_tokens: int | None = None,
        permitir_texto_final: bool = False,
    ) -> Respuesta:
        """Genera una respuesta y la valida con el esquema de Pydantic."""
        opciones = {"temperature": temperatura, "num_ctx": 8192}
        if max_tokens is not None:
            opciones["num_predict"] = max_tokens

        salida = self._cliente.chat(
            model=self.modelo,
            think=False,
            format=esquema.model_json_schema(),
            messages=[
                {"role": "system", "content": instrucciones},
                {"role": "user", "content": entrada},
            ],
            options=opciones,
        )
        contenido = salida.message.content or ""
        if permitir_texto_final:
            objeto, _ = json.JSONDecoder().raw_decode(contenido.lstrip())
            return esquema.model_validate(objeto)
        return esquema.model_validate_json(contenido)
