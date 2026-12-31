"""Unit tests for Phase 4: Air-Gapped Field Medic Voice Appliance."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from evr.emergency_library import EmergencyLibrary
from evr.field_medic import answer_field_medic


class FieldMedicTests(unittest.TestCase):
    def test_verified_offline_entry_and_translation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lib = EmergencyLibrary(db_path=Path(tmp) / "medic.db")
            resp = answer_field_medic("water", lib=lib)
            self.assertEqual(resp.status, "verified_entry")
            self.assertEqual(resp.entry_id, "prep-water-purification")
            self.assertEqual(resp.gate_decision, "proceed")

            resp_es = answer_field_medic(
                "water",
                lib=lib,
                target_lang="es",
                translator_fn=lambda t, b, lang: ("Purificación de Agua", "Hervir 1 minuto."),
            )
            self.assertEqual(resp_es.status, "verified_entry")
            self.assertEqual(resp_es.lang, "es")
            self.assertEqual(resp_es.title, "Purificación de Agua")

    def test_unverified_dosing_and_unknown_query_abstain_null(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lib = EmergencyLibrary(db_path=Path(tmp) / "medic.db")
            dosing = answer_field_medic("water insulin dosage mg/kg", lib=lib)
            self.assertEqual(dosing.status, "abstained_null")
            self.assertIsNone(dosing.body)

            unknown = answer_field_medic("quantum flux hyperdrive surgery", lib=lib)
            self.assertEqual(unknown.status, "abstained_null")
            self.assertIsNone(unknown.body)


if __name__ == "__main__":
    unittest.main()
