import json
import tempfile
import unittest
from pathlib import Path

from .clinical_notes import ClinicalNote, load_clinical_notes


class ClinicalNotesLoaderTests(unittest.TestCase):
    def setUp(self):
        """Ubica el archivo de notas sintéticas usado en las pruebas."""
        self.notes_file = (
            Path(__file__).resolve().parents[3]
            / "datos"
            / "notas"
            / "synthetic_clinical_notes.json"
        )

    def test_loads_synthetic_dataset(self):
        """Comprueba la cantidad de notas y pacientes, y el contenido del primer registro."""
        notes = load_clinical_notes(self.notes_file)

        self.assertEqual(len(notes), 320)
        self.assertEqual(len({note.patient_id for note in notes}), 50)
        self.assertIsInstance(notes[0], ClinicalNote)
        self.assertEqual(notes[0].note_id, "NOTE-0001")
        self.assertEqual(notes[0].patient_id, "PAT-001")

    def test_rejects_duplicate_note_id(self):
        """Comprueba que un ID de nota repetido se rechace incluso entre pacientes distintos."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "notes.json"
            records = [
                {
                    "note_id": "N-1",
                    "patient_id": "P-1",
                    "date": "2024-01-01",
                    "note_type": "general",
                    "specialty": "Clínica",
                    "synthetic": True,
                    "content": "Primera nota.",
                },
                {
                    "note_id": "N-1",
                    "patient_id": "P-2",
                    "date": "2024-01-02",
                    "note_type": "general",
                    "specialty": "Clínica",
                    "synthetic": True,
                    "content": "Segunda nota.",
                },
            ]
            path.write_text(json.dumps(records), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "note_id duplicados"):
                load_clinical_notes(path)

    def test_rejects_invalid_date(self):
        """Comprueba que una fecha escrita como día, mes y año se rechace."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "notes.json"
            record = {
                "note_id": "N-1",
                "patient_id": "P-1",
                "date": "01/01/2024",
                "note_type": "general",
                "specialty": "Clínica",
                "synthetic": True,
                "content": "Nota.",
            }
            path.write_text(json.dumps([record]), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "formato AAAA-MM-DD"):
                load_clinical_notes(path)


if __name__ == "__main__":
    unittest.main()
