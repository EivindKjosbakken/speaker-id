from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from speakerid_web import db, recordings
from speakerid_web.app import app, templates
from speakerid_web.config import settings


class MeetingLibraryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="speakerid-meetings-test-")
        os.environ["SPEAKERID_WEB_DATA"] = str(Path(self.temporary.name) / "data")
        settings.cache_clear()
        current = getattr(db._local, "conn", None)
        if current is not None:
            current.close()
            del db._local.conn
        self.conn = db.connect(settings().sqlite_path)

    def tearDown(self) -> None:
        current = getattr(db._local, "conn", None)
        if current is not None:
            current.close()
            del db._local.conn
        settings.cache_clear()
        os.environ.pop("SPEAKERID_WEB_DATA", None)
        self.temporary.cleanup()

    def add_recording(self, recording_id: str, title: str | None, status: str = "done") -> None:
        self.conn.execute(
            "INSERT INTO recordings (id,filename,title,engine,language,status,stage,created_at) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (recording_id, f"{recording_id}.m4a", title, "soniox", "en", status, "", 1.0),
        )

    def test_library_is_distinct_and_excludes_import_artifacts(self) -> None:
        title = "2026-09-21 — Strategy call 2026-09-21T09:30:00.000+02:00"
        self.add_recording("failed-copy", title, "failed")
        self.add_recording("canonical", title)
        self.add_recording("untitled", None)
        self.add_recording("superseded", "SUPERSEDED COPY — 2026-09-21 — Strategy call")
        self.conn.execute(
            "INSERT INTO speakers (recording_id,speaker_id,decision,person_name,resolution) "
            "VALUES ('canonical','SPEAKER_00','labeled','Alice','named')"
        )
        self.conn.execute(
            "INSERT INTO speakers (recording_id,speaker_id,decision,person_name,resolution) "
            "VALUES ('canonical','SPEAKER_01','suggested','Bob','named')"
        )
        self.conn.execute(
            "INSERT INTO segments VALUES ('canonical',0,'SPEAKER_00',0,2,'Hello')"
        )
        self.conn.commit()

        meetings = recordings.meeting_library()

        self.assertEqual([meeting["id"] for meeting in meetings], ["canonical"])
        self.assertEqual(meetings[0]["attempt_count"], 2)
        self.assertEqual(meetings[0]["participants"], ["Alice", "Bob"])
        self.assertEqual(meetings[0]["display_title"], "2026-09-21 — Strategy call")
        self.assertTrue(meetings[0]["identity_complete"])
        self.assertEqual(recordings.speakers("canonical")[1]["display_name"], "Bob")

    def test_templates_and_routes_include_named_transcript_journey(self) -> None:
        self.add_recording("meeting-1", "2026-09-20 — Demo")
        self.conn.execute(
            "INSERT INTO speakers (recording_id,speaker_id,decision,person_name,resolution) "
            "VALUES ('meeting-1','SPEAKER_00','labeled','Bob','named')"
        )
        self.conn.execute(
            "INSERT INTO segments VALUES ('meeting-1',0,'SPEAKER_00',0,2,'Named transcript')"
        )
        self.conn.commit()
        meeting = recordings.meeting_library()[0]
        index_html = templates.get_template("meetings.html").render(
            meetings=[meeting], ready=1, unavailable=0, unknown=0
        )
        detail_html = templates.get_template("meeting.html").render(
            meeting=meeting,
            speakers=recordings.speakers("meeting-1"),
            segments=recordings.transcript("meeting-1"),
        )

        self.assertIn('href="/meetings/meeting-1"', index_html)
        self.assertIn("Every spoken voice is identified", index_html)
        self.assertIn("Bob", detail_html)
        self.assertIn("Named transcript", detail_html)
        paths = {route.path for route in app.routes}
        self.assertIn("/meetings", paths)
        self.assertIn("/meetings/{recording_id}", paths)

    def test_role_label_with_unknown_note_is_not_counted_as_identified(self) -> None:
        self.add_recording("meeting-2", "2026-09-19 — Sales call")
        self.conn.execute(
            "INSERT INTO speakers "
            "(recording_id,speaker_id,decision,person_name,resolution,note) VALUES "
            "('meeting-2','SPEAKER_00','labeled','Vendor attendee (name unknown)',"
            "'named','identity unknown: name was not retained')"
        )
        self.conn.execute(
            "INSERT INTO segments VALUES "
            "('meeting-2',0,'SPEAKER_00',0,2,'Role-labelled transcript')"
        )
        self.conn.commit()

        meeting = recordings.meeting_library()[0]

        self.assertFalse(meeting["identity_complete"])
        self.assertEqual(meeting["unknown_voice_count"], 1)
        self.assertEqual(meeting["unknown_people"], ["Vendor attendee (name unknown)"])
        self.assertEqual(len(meeting["unknown_identity_keys"]), 1)


if __name__ == "__main__":
    unittest.main()
