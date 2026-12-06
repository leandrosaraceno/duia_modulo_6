import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.documents import Document

from . import clinical_notes_reader, llm
from .agente import Agente, PREGUNTAS


class ClinicalNotesReaderTests(unittest.TestCase):
    pregunta = "¿Se documenta un antecedente familiar de diabetes?"
    afirmacion = "Refiere antecedente de diabetes tipo 2 en la madre."
    negacion = "Niega antecedentes familiares de diabetes."

    def setUp(self):
        """Prepara un lector simulado con una nota afirmativa y otra negativa del mismo paciente."""
        with patch.object(llm, "Client") as cliente, patch.object(
            clinical_notes_reader, "ClinicalNotesRetriever"
        ):
            self.lector = clinical_notes_reader.ClinicalNotesReader()
        self.ollama = cliente.return_value
        self.lector.retriever.retrieve.return_value = [
            Document(
                page_content=texto,
                metadata={"patient_id": "PAT-1", "note_id": f"N-{numero}", "date": "2024-01-01"},
            )
            for numero, texto in enumerate((self.afirmacion, self.negacion), start=1)
        ]

    def responder(self, estado, detalle, citas, pregunta=None):
        """Simula la salida JSON de Ollama y devuelve la respuesta validada por el lector."""
        self.ollama.chat.return_value.message.content = json.dumps({
            "estado": estado,
            "detalle": detalle,
            "citas": citas,
        })
        return self.lector.responder("PAT-1", pregunta or self.pregunta)

    def test_conserva_detalle_breve_y_cita_para_los_dos_sentidos(self):
        """Comprueba que el lector conserve la cita y el detalle de una afirmación o negación."""
        for estado, fuente, sentido, frase in (
            ("sí", "F1", "presencia", self.afirmacion),
            ("no", "F2", "ausencia", self.negacion),
        ):
            with self.subTest(estado=estado):
                resultado = self.responder(estado, frase, [
                    {"fuente": fuente, "cita_literal": frase, "sentido": sentido},
                ])
                self.assertEqual(resultado["estado"], estado)
                self.assertEqual(resultado["detalle"], frase)
                self.assertEqual(resultado["citas"][0]["cita_literal"], frase)

    def test_descarta_el_detalle_si_la_cita_no_es_literal(self):
        """Comprueba que una cita alterada produzca una respuesta sin evidencia."""
        resultado = self.responder("sí", self.afirmacion, [
            {"fuente": "F1", "cita_literal": "La madre y el padre tienen diabetes.", "sentido": "presencia"},
        ])
        self.assertEqual(resultado["estado"], "sin evidencia suficiente")
        self.assertIn("evidencia suficiente", resultado["detalle"])
        self.assertEqual(resultado["citas"], [])

    def test_descarta_un_pasaje_literal_de_otro_antecedente(self):
        """Comprueba que un pasaje sobre un diagnóstico personal no respalde un antecedente familiar."""
        pasaje_irrelevante = "No se documenta un diagnóstico personal de diabetes."
        self.lector.retriever.retrieve.return_value[0].page_content += f" {pasaje_irrelevante}"
        resultado = self.responder("no", self.negacion, [
            {"fuente": "F1", "cita_literal": pasaje_irrelevante, "sentido": "ausencia"},
        ])
        self.assertEqual(resultado["estado"], "sin evidencia suficiente")
        self.assertEqual(resultado["citas"], [])

    def test_contradiccion_requiere_citas_con_respaldo_opuesto(self):
        """Comprueba que una contradicción requiera una cita afirmativa y otra negativa."""
        citas = [
            {"fuente": "F1", "cita_literal": self.afirmacion, "sentido": "presencia"},
            {"fuente": "F2", "cita_literal": self.negacion, "sentido": "ausencia"},
        ]
        detalle = "Las notas discrepan sobre los antecedentes familiares de diabetes."
        self.assertEqual(self.responder("contradictorio", detalle, citas)["detalle"], detalle)
        citas[1]["sentido"] = "presencia"
        self.assertEqual(self.responder("contradictorio", detalle, citas)["estado"], "sin evidencia suficiente")

    def test_sin_documentos_devuelve_una_frase_y_no_llama_al_modelo(self):
        """Comprueba que una búsqueda vacía produzca un aviso de falta de evidencia sin llamar al LLM."""
        self.lector.retriever.retrieve.return_value = []
        resultado = self.lector.responder("PAT-1", self.pregunta)
        self.assertEqual(resultado["estado"], "sin evidencia suficiente")
        self.assertIn("evidencia suficiente", resultado["detalle"])
        self.assertEqual(resultado["citas"], [])
        self.ollama.chat.assert_not_called()

    def test_no_pasa_al_modelo_notas_de_otro_antecedente(self):
        """Comprueba que las notas de diabetes familiar se filtren antes de responder sobre tabaquismo."""
        resultado = self.lector.responder("PAT-1", "¿Se documenta que el paciente fuma actualmente?")
        self.assertEqual(resultado["estado"], "sin evidencia suficiente")
        self.ollama.chat.assert_not_called()

    def test_diagnostico_sin_registro_no_es_evidencia_negativa(self):
        """Comprueba que la falta de un diagnóstico documentado produzca un estado de evidencia insuficiente."""
        pregunta = "¿Se documenta un diagnóstico previo de diabetes tipo 2 en el paciente?"
        pasaje = "Sin diagnóstico de diabetes documentado en esta consulta."
        self.lector.retriever.retrieve.return_value[0].page_content = pasaje
        resultado = self.responder("no", pasaje, [
            {"fuente": "F1", "cita_literal": pasaje, "sentido": "ausencia"},
        ], pregunta=pregunta)
        self.assertEqual(resultado["estado"], "sin evidencia suficiente")
        self.assertEqual(resultado["citas"], [])

    def test_detalle_incompleto_usa_pasaje_validado(self):
        """Comprueba que una cita literal validada sustituya un detalle incompleto."""
        resultado = self.responder("sí", "Se documenta diabetes ... (cita: F1)", [
            {"fuente": "F1", "cita_literal": self.afirmacion, "sentido": "presencia"},
        ])
        self.assertEqual(resultado["estado"], "sí")
        self.assertEqual(resultado["detalle"], self.afirmacion)

    def test_agente_muestra_la_sintesis_antes_de_las_citas_textuales(self):
        """Comprueba el orden de la síntesis y las citas agrupadas por nota en el resumen."""
        negacion_personal = "Niega diagnóstico previo personal de diabetes tipo 2."
        nota = {"paciente_id": "PAT-1", "nota_id": "N-1", "fecha": "2024-01-01"}
        lecturas = {
            PREGUNTAS["diagnostico_previo_diabetes"][0]: {
                "estado": "no", "citas": [{**nota, "cita_literal": negacion_personal}],
            },
            PREGUNTAS["antecedente_familiar_diabetes"][0]: {
                "estado": "sí", "citas": [{**nota, "cita_literal": self.afirmacion}],
            },
        }
        sin_evidencia = {"estado": "sin evidencia suficiente", "citas": []}
        sintesis = "La madre tiene diabetes tipo 2. El paciente refiere que nunca recibió ese diagnóstico."
        self.ollama.chat.return_value.message.content = json.dumps({"resumen": sintesis})
        modelo = SimpleNamespace(variables=["edad"], numericas={"edad"})

        with patch.object(
            self.lector, "responder", side_effect=lambda _, pregunta: lecturas.get(pregunta, sin_evidencia)
        ):
            salida = Agente(modelo, self.lector).ejecutar("PAT-1", {})["resumen"]

        self.ollama.chat.assert_called_once()
        entrada = json.loads(self.ollama.chat.call_args.kwargs["messages"][-1]["content"])
        self.assertEqual([item["estado"] for item in entrada["hallazgos"]], ["no", "sí"])
        resumen, referencias = salida.split("\nNotas utilizadas\n", 1)
        self.assertIn(sintesis, resumen)
        self.assertIn("Sin evidencia suficiente en las notas", resumen)
        self.assertEqual(referencias.count("[N-1 · 2024-01-01]"), 1)
        for pasaje in (negacion_personal, self.afirmacion):
            self.assertNotIn(pasaje, resumen)
            self.assertIn(f"«{pasaje}»", referencias)


if __name__ == "__main__":
    unittest.main()
