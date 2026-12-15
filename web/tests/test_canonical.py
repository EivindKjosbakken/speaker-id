from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

from speakerid_web import canonical, db, engines
from speakerid_web.config import settings


class CanonicalExportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="speakerid-canonical-test-")
        self.root = Path(self.temporary.name)
        os.environ["SPEAKERID_WEB_DATA"] = str(self.root / "data")
        settings.cache_clear()
        current = getattr(db._local, "conn", None)
        if current is not None:
            current.close()
            del db._local.conn
        conn = db.connect(settings().sqlite_path)
        conn.execute(
            "INSERT INTO recordings "
            "(id,filename,title,engine,language,status,stage,created_at,duration_s,word_count,"
            "asr_engine,source_id,source_title,source_url,recorded_at) "
            "VALUES (?,?,?,?,?,'done','',?,?,?,?,?,?,?,?)",
            (
                "recording-1", "original.m4a", "2026-09-21 — Imported title", "soniox", "en",
                1.0, 8.0, 4, "soniox", "page-id-1234", "Exact Notion title",
                "https://notion.example/page", "2026-09-21T10:00:00+02:00",
            ),
        )
        conn.execute(
            "INSERT INTO speakers "
            "(recording_id,speaker_id,decision,person_name,score,speech_seconds,turn_count,resolution) "
            "VALUES (?,?,?,?,?,?,?,?)",
            ("recording-1", "SPEAKER_00", "auto", "Alice", 0.95, 8, 1, None),
        )
        conn.execute(
            "INSERT INTO segments VALUES (?,?,?,?,?,?)",
            ("recording-1", 0, "SPEAKER_00", 0.0, 8.0, "A short test transcript."),
        )
        conn.commit()

    def tearDown(self) -> None:
        current = getattr(db._local, "conn", None)
        if current is not None:
            current.close()
            del db._local.conn
        settings.cache_clear()
        os.environ.pop("SPEAKERID_WEB_DATA", None)
        self.temporary.cleanup()

    def test_export_is_versioned_copy_with_manifest_and_exception(self) -> None:
        output = self.root / "exports"
        result = canonical.export(
            output,
            from_date="2026-09-21",
            to_date="2026-09-21",
            exceptions=[{"sourceId": "missing-page", "reason": "no retained audio"}],
        )

        current = output / "current"
        self.assertTrue(current.is_symlink())
        manifest = json.loads((current / "manifest.json").read_text())
        self.assertTrue(manifest["copyOnly"])
        self.assertEqual(manifest["meetings"], 1)
        self.assertEqual(manifest["canonicalForBrain"], 1)
        self.assertEqual(manifest["exceptions"][0]["sourceId"], "missing-page")
        entry = manifest["entries"][0]
        self.assertEqual(entry["sourceTitle"], "Exact Notion title")
        self.assertEqual(entry["identityStatus"], "complete")
        brain = current / entry["brainFile"]["path"]
        self.assertTrue(brain.name.startswith("exact-notion-title-pageid1"))
        self.assertIn("**[00:00:00] Alice:**", brain.read_text())

    def test_saved_soniox_result_is_passed_to_engine(self) -> None:
        args = engines.command(
            "soniox",
            Path("audio.m4a"),
            Path("out"),
            "en",
            soniox_json=Path("saved.json"),
        )
        self.assertEqual(args[-2:], ["--soniox-json", "saved.json"])


if __name__ == "__main__":
    unittest.main()
