import hashlib
import json
import shutil
import sqlite3
import subprocess
import wave
from contextlib import closing

import pytest

from tgbackman import voice


@pytest.fixture
def archive(tmp_path):
    root = tmp_path / "Telegram Backup"
    chat = root / "chat"
    chat.mkdir(parents=True)
    (root / "a.ogg").write_bytes(b"first clip")
    (chat / "b.ogg").write_bytes(b"first clip")
    (chat / "c-invalid.ogg").write_bytes(b"invalid audio")
    (chat / "d-retry.ogg").write_bytes(b"second clip")
    (chat / "empty.ogg").touch()
    (tmp_path / "outside.ogg").write_bytes(b"do not follow")
    (chat / "escape.ogg").symlink_to(tmp_path / "outside.ogg")
    db = tmp_path / "telegram.db"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.executescript("""
            CREATE TABLE chats(chat_id TEXT PRIMARY KEY,backup_path TEXT);
            CREATE TABLE messages(chat_id TEXT,message_id INTEGER,media_path TEXT,media_sha256 TEXT,
                                  media_type TEXT,is_deleted INTEGER);
        """)
        conn.execute("INSERT INTO chats VALUES ('chat',?)", (str(chat),))
        conn.executemany("INSERT INTO messages VALUES ('chat',?,?,?,?,?)", [
            (1, "../a.ogg", None, "voice_message", 0),
            (2, str(chat / "b.ogg"), hashlib.sha256(b"first clip").hexdigest(), "voice_message", 0),
            (3, "c-invalid.ogg", None, "voice_message", 0),
            (4, "d-retry.ogg", None, "voice_message", 0),
            (5, "missing.ogg", None, "voice_message", 0),
            (6, "empty.ogg", None, "voice_message", 0),
            (7, "escape.ogg", None, "voice_message", 0),
            (8, "d-retry.ogg", None, "audio_file", 0),
            (9, "d-retry.ogg", None, "voice_message", 1),
        ])
    return db, root, tmp_path / "private.voice.sqlite3"


class FakeTranscriber:
    def __init__(self):
        self.clips = []
        self.device = "GPU"
        self.fail = set()

    def request(self, endpoint, *, audio=None, options=None):
        model = {"backend": "faster-whisper", "model": "large-v3"}
        if endpoint == "/health":
            return {**model, "endpoints": ["/transcribe_segments"]}
        assert endpoint == "/transcribe_segments"
        assert options["batched"] is False and options["task"] == "transcribe"
        self.clips.append(audio)
        if audio in self.fail:
            raise voice.VoiceError("network unavailable")
        return {**model, "text": "Copper kestrel", "segments": [{"start": 0, "end": 2, "text": "Copper kestrel"}],
                "language": "en", "device": self.device}


@pytest.fixture
def fake_probe(monkeypatch):
    monkeypatch.setattr(voice.shutil, "which", lambda _: "/test/ffprobe")

    def probe(path):
        if "invalid" in path.name:
            raise voice.BadClip("invalid audio stream")
        return 120.0 if "retry" in path.name else 2.0

    monkeypatch.setattr(voice, "probe", probe)


def test_resume_deduplicates_audio_and_continues_past_corrupt_clips(archive, fake_probe):
    source, root, output = archive
    before = source.read_bytes()
    client = FakeTranscriber()
    client.fail.add(b"second clip")
    with voice.sidecar(output, source, writable=True) as db:
        voice.inventory(db, source, root, root)
        assert voice.report(db)["status"] == {"empty": 1, "missing": 1, "ready": 5, "unresolved": 1}
        with pytest.raises(voice.VoiceError, match="network unavailable"):
            voice.transcribe(db, client)
        assert voice.report(db)["status"] == {
            "complete": 2, "empty": 1, "failed": 1, "missing": 1, "ready": 2, "unresolved": 1
        }
    assert client.clips == [b"first clip", b"second clip"]
    client.fail.clear()
    with voice.sidecar(output, source, writable=True) as db:
        voice.inventory(db, source, root, root)
        assert voice.transcribe(db, client)["performed_inferences"] == 1
        assert voice.report(db)["unique_transcribed_clips"] == 2
        assert voice.report(db)["status"]["complete"] == 4
        assert db.execute("SELECT count(*) FROM voice_fts WHERE voice_fts MATCH 'kestrel'").fetchone()[0] == 2
        assert voice.transcribe(db, client)["selected"] == 0
        with pytest.raises(voice.VoiceError, match="different ASR settings"):
            voice.transcribe(db, client, vad=False)
    assert client.clips == [b"first clip", b"second clip", b"second clip"]
    assert source.read_bytes() == before
    assert output.stat().st_mode & 0o777 == 0o600


def test_duration_limit_and_cpu_fallback_leave_jobs_queued(archive, fake_probe):
    source, root, output = archive
    client = FakeTranscriber()
    client.device = "CPU(fallback)"
    with voice.sidecar(output, source, writable=True) as db:
        voice.inventory(db, source, root, root)
        with pytest.raises(voice.VoiceError, match="CPU.*clip still queued"):
            voice.transcribe(db, client, require_gpu=True)
        assert voice.report(db)["status"]["ready"] == 5
        assert voice.report(db)["unique_transcribed_clips"] == 0
        client.device = "GPU"
        summary = voice.transcribe(db, client, max_clip_seconds=60, require_gpu=True)
        assert summary["duration_skipped"] == 2
        assert summary["reused"] == 1
        assert voice.report(db)["status"]["ready"] == 2


@pytest.mark.skipif(not shutil.which("ffprobe"), reason="requires ffprobe")
def test_installed_inventory_recognizes_audio_by_stream_and_preserves_completed_links(archive, tmp_path):
    source, root, output = archive
    chat = root / "chat"
    recording = chat / "unlabelled.bin"
    with wave.open(str(recording), "wb") as wav:
        wav.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        wav.writeframes(bytes(16000))
    (chat / "misleading.mp3").write_bytes(b"%PDF-1.7\n")
    with closing(sqlite3.connect(source)) as conn, conn:
        conn.execute("DELETE FROM messages")
        conn.executemany("INSERT INTO messages VALUES ('chat',?,?,NULL,?,?)", [
            (1, recording.name, "voice_message", 0),
            (2, recording.name, "audio_file", 0),
            (3, recording.name, "document", 0),
            (4, recording.name, "file", 1),
            (5, "misleading.mp3", "file", 0),
            (6, "escape.ogg", "file", 0),
            (7, recording.name, "video_file", 0),
            (8, None, "audio_file", 0),
        ])

    def refresh():
        result = subprocess.run(
            ["tgbackman-voice", "--db", str(source), "--output", str(output),
             "inventory", "--media-root", str(root)], cwd=tmp_path, capture_output=True, text=True, check=True,
        )
        assert recording.name not in result.stdout + result.stderr
        return json.loads(result.stdout)["status"]

    assert refresh() == {"ready": 3, "unresolved": 1}
    client = FakeTranscriber()
    with voice.sidecar(output, source, writable=True) as db:
        assert voice.transcribe(db, client)["performed_inferences"] == 1
    with closing(sqlite3.connect(source)) as conn, conn:
        conn.execute("UPDATE messages SET media_type='file' WHERE message_id=1")
    assert refresh() == {"complete": 3, "unresolved": 1}
    with voice.sidecar(output, source, writable=True) as db:
        assert [r[0] for r in db.execute(
            "SELECT message_id FROM voice_messages WHERE status='complete' ORDER BY 1"
        )] == [1, 2, 3]
        assert voice.transcribe(db, client)["selected"] == 0
    assert client.clips == [recording.read_bytes()]


def test_document_probe_excludes_video_not_attached_art_and_aborts_on_timeout(archive, monkeypatch):
    source, root, output = archive
    with closing(sqlite3.connect(source)) as conn, conn:
        conn.execute("UPDATE messages SET media_type='file' WHERE message_id IN (2,3,7,9)")
    seen = []

    def probe_file(args, *, stdin, **kwargs):
        body = stdin.read()
        seen.append(body)
        assert args[args.index("-protocol_whitelist") + 1] == "fd" and args[-1] == "fd:"
        streams = [{"codec_type": "audio", "codec_name": "aac"}, {
            "codec_type": "video", "disposition": {"attached_pic": int(body == b"first clip")},
        }]
        return subprocess.CompletedProcess(args, 0, json.dumps({"streams": streams, "format": {"duration": 3}}))

    def fail(*args, **kwargs):
        raise subprocess.TimeoutExpired("ffprobe", 15)

    monkeypatch.setattr(voice.subprocess, "run", probe_file)
    with voice.sidecar(output, source, writable=True) as db:
        voice.inventory(db, source, root, root)
        assert sorted(seen) == [b"first clip", b"invalid audio"]
        before = db.execute("SELECT * FROM voice_messages ORDER BY message_id").fetchall()
        assert [r["message_id"] for r in before] == [1, 2, 4, 5, 6, 8]
        monkeypatch.setattr(voice.subprocess, "run", fail)
        with pytest.raises(voice.VoiceError, match="not updated"):
            voice.inventory(db, source, root, root)
        assert db.execute("SELECT * FROM voice_messages ORDER BY message_id").fetchall() == before


def test_private_sidecar_refuses_other_archives_and_concurrent_writers(archive):
    source, _, output = archive
    with pytest.raises(voice.VoiceError, match="separate"), voice.sidecar(source, source, writable=True):
        pass
    with (
        voice.sidecar(output, source, writable=True),
        pytest.raises(voice.VoiceError, match="Another"),
        voice.sidecar(output, source, writable=True),
    ):
        pass
    with (
        pytest.raises(voice.VoiceError, match="another"),
        voice.sidecar(output, source.with_name("other.db"), writable=False),
    ):
        pass
    with pytest.raises(voice.VoiceError, match="loopback"):
        voice.Transcriber("http://192.0.2.20:5001")
