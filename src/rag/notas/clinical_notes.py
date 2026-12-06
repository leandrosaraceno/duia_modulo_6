"""Carga y validación de notas clínicas estructuradas."""

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path


@dataclass(frozen=True)
class ClinicalNote:
    """Nota clínica lista para ser fragmentada e indexada."""

    note_id: str
    patient_id: str
    date: str
    note_type: str
    specialty: str
    content: str
    synthetic: bool
    source_file: str


def _required_text(record: dict, field: str, position: int) -> str:
    """Lee un campo obligatorio de texto y recorta sus espacios externos."""
    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Registro {position}: {field} debe ser texto no vacío.")
    return value.strip()


def _parse_record(record: object, position: int, source_file: Path) -> ClinicalNote:
    """Valida los campos de un registro JSON y construye la nota clínica con su archivo de origen."""
    if not isinstance(record, dict):
        raise ValueError(f"Registro {position}: se esperaba un objeto JSON.")

    note_id = _required_text(record, "note_id", position)
    patient_id = _required_text(record, "patient_id", position)
    note_date = _required_text(record, "date", position)
    note_type = _required_text(record, "note_type", position)
    specialty = _required_text(record, "specialty", position)
    content = _required_text(record, "content", position)

    try:
        date.fromisoformat(note_date)
    except ValueError as exc:
        raise ValueError(
            f"Registro {position}: date debe tener formato AAAA-MM-DD."
        ) from exc

    synthetic = record.get("synthetic")
    if not isinstance(synthetic, bool):
        raise ValueError(f"Registro {position}: synthetic debe ser booleano.")

    return ClinicalNote(
        note_id=note_id,
        patient_id=patient_id,
        date=note_date,
        note_type=note_type,
        specialty=specialty,
        content=content,
        synthetic=synthetic,
        source_file=source_file.as_posix(),
    )


def load_clinical_notes(notes_file: Path | str) -> list[ClinicalNote]:
    """Lee y valida un archivo JSON de notas clínicas."""
    path = Path(notes_file)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de notas: {path}")

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"El archivo de notas no contiene JSON válido: {path}") from exc

    if not isinstance(payload, list) or not payload:
        raise ValueError("El archivo de notas debe contener una lista no vacía.")

    notes = [_parse_record(record, position, path) for position, record in enumerate(payload, 1)]
    note_ids = [note.note_id for note in notes]
    if len(note_ids) != len(set(note_ids)):
        raise ValueError("El archivo contiene note_id duplicados.")

    patient_note_keys = [(note.patient_id, note.note_id) for note in notes]
    if len(patient_note_keys) != len(set(patient_note_keys)):
        raise ValueError("El archivo contiene notas duplicadas para un paciente.")

    return notes
