import json
import unittest
from unittest.mock import patch

from . import llm
from .recommendations import Recomendacion, generar_recomendacion


class RecomendacionTests(unittest.TestCase):
    def test_valida_el_json_y_cita_la_guia_con_cliente_propio_o_compartido(self):
        """Verifica la cita y el cierre del cliente de Ollama según quién lo haya creado."""
        respuesta = {
            "fuente": 1,
            "opcion": "Consultá con tu equipo sobre tu alimentación",
            "motivo": "Revisar tus hábitos puede ayudarte a cuidarte",
            "proximo_paso": "Llevá tus estudios a la próxima consulta",
        }
        guia = {"texto": "Fragmento de prueba.", "fuente": "guia.pdf", "pagina": 7}

        for compartido in (False, True):
            with self.subTest(compartido=compartido), patch.object(llm, "Client") as cliente:
                ollama = cliente.return_value
                ollama.chat.return_value.message.content = f"  {json.dumps(respuesta)}\nTexto adicional"
                opciones = {"llm": llm.LLM("modelo-prueba")} if compartido else {}

                texto = generar_recomendacion({"antecedentes": {}}, [guia], **opciones)

                self.assertEqual(texto, (
                    f"{respuesta['opcion']}. {respuesta['motivo']}. {respuesta['proximo_paso']}.\n"
                    "[guia.pdf · p. 7]"
                ))
                cliente.assert_called_once()
                ollama.chat.assert_called_once()
                llamada = ollama.chat.call_args.kwargs
                self.assertEqual(llamada["model"], "modelo-prueba" if compartido else llm.LLM_MODEL)
                self.assertEqual(llamada["format"], Recomendacion.model_json_schema())
                self.assertEqual(llamada["options"], {"temperature": 0.3, "num_ctx": 8192, "num_predict": 450})
                if compartido:
                    ollama.close.assert_not_called()
                else:
                    ollama.close.assert_called_once_with()
