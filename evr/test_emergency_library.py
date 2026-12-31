"""Unit tests for EVR-Universe Built-in Emergency Library (.ikm IKMOD2 + editable/translatable SQLite)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from evr.emergency_library import DEFAULT_MODULES_DIR, EmergencyLibrary, parse_ikmod2_header


class EmergencyLibraryTests(unittest.TestCase):
    def test_ikmod2_modules_installed_and_parsed(self) -> None:
        expected = [
            "alternative-medicine-1.4.0.ikm",
            "food-nutrition-1.5.0.ikm",
            "preparedness-survival-1.1.0.ikm",
        ]
        for name in expected:
            hdr = parse_ikmod2_header(DEFAULT_MODULES_DIR / name)
            self.assertEqual(hdr.filename, name)
            self.assertEqual(hdr.format_version, 2)
            self.assertGreater(hdr.section_count, 0)
            self.assertGreater(hdr.file_size_bytes, 1_000_000_000)

    def test_editable_and_translatable_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lib = EmergencyLibrary(db_path=Path(tmp) / "emergency.db")
            self.assertEqual(len(lib.list_ikm_modules()), 3)

            hits = lib.search("water")
            self.assertTrue(any(h["entry_id"] == "prep-water-purification" for h in hits))

            # Edit entry and verify revision increments.
            edited = lib.edit_entry(
                "prep-water-purification",
                body="Boil water for 1-3 minutes and filter through clean cloth.",
            )
            self.assertEqual(edited["revision"], 2)

            # Translate into Spanish using deterministic offline translator callable.
            translated = lib.translate_entry(
                "prep-water-purification",
                "es",
                translator_fn=lambda t, b, lang: ("Purificación de Agua de Emergencia", "Hervir el agua 1-3 minutos."),
            )
            self.assertEqual(translated["lang"], "es")
            self.assertEqual(translated["title"], "Purificación de Agua de Emergencia")
            self.assertFalse(translated["translation_stale"])

            # Editing source entry marks existing translation as stale honestly.
            lib.edit_entry("prep-water-purification", title="Emergency Water Purification (Updated)")
            stale_es = lib.get_entry("prep-water-purification", lang="es")
            self.assertTrue(stale_es["translation_stale"])


if __name__ == "__main__":
    unittest.main()
