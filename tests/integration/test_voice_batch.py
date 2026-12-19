import hashlib
import json
import shutil
import sqlite3
import wave
from contextlib import closing

import pytest

from tgbackman import voice, voice_batch


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="requires FFmpeg")
def test_bounded_audio_preserves_original_hash_offsets_and_atomic_resume(tmp_path, monkeypatch):
    path = tmp_path / "track.bin"
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", ""))
        audio.writeframes(bytes(64000))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(voice, "MAX_BYTES", 48000)
    monkeypatch.setattr(voice_batch, "CHUNK_SECONDS", 1)

    class Worker:
        def __init__(self):
            self.calls = 0

        def send(self, pending, width):
            self.calls += 1
            assert width == 16
            ((key, clip),) = pending.items()
            assert clip.duration == 1 and len(clip.audio) < voice.MAX_BYTES
            if self.calls == 2:
                raise voice.VoiceError("interrupted")
            reply = {"language": "en", "segments": [{"start": 0.1, "end": 0.9, "text": "clip"}]}
            return {"results": {key: reply}, "gpu_widths": [1],
                    "ram_bytes": 1, "ram_peak_bytes": 1, "host_available_bytes": 99999999999}

        def committed(self, result):
            pass

    source = tmp_path / "archive.db"
    with closing(sqlite3.connect(source)) as db, db:
        db.executescript("""
            CREATE TABLE chats(chat_id TEXT,backup_path TEXT);
            CREATE TABLE messages(chat_id TEXT,message_id INTEGER,media_path TEXT,media_sha256 TEXT,
                                  media_type TEXT,is_deleted INTEGER);
        """)
        db.execute("INSERT INTO chats VALUES ('a',?)", (str(tmp_path),))
        db.executemany("INSERT INTO messages VALUES ('a',?,'track.bin',?,?,0)",
                       [(1, digest, "file"), (2, digest, "audio_file"), (3, "f" * 64, "voice_message")])
    worker = Worker()
    with voice.sidecar(tmp_path / "index", source, writable=True) as db:
        voice.inventory(db, source, tmp_path, tmp_path)
        voice.save_metadata(db, "profile", voice_batch.PROFILE)
        db.commit()
        with pytest.raises(voice.VoiceError, match="interrupted"):
            voice_batch.run(db, worker, 16, None, include_long_audio=True)
        assert voice.report(db)["status"] == {"too_large": 3}
        assert not db.execute("SELECT 1 FROM voice_transcripts").fetchall()
        voice_batch.run(db, worker, 16, None, include_long_audio=True)
        voice.inventory(db, source, tmp_path, tmp_path)
        assert voice.report(db)["status"] == {"complete": 2, "failed": 1}
        assert worker.calls == 4
        result = db.execute("SELECT * FROM voice_transcripts").fetchone()
        assert result["audio_sha256"] == digest and result["duration"] == 2
        assert [s["start"] for s in json.loads(result["segments_json"])] == [0.1, 1.1]


def test_batch_response_saves_exact_note_identity_and_shared_audio():
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(voice.SCHEMA + """
            CREATE TABLE voice_batch_provenance(audio_sha256 TEXT PRIMARY KEY,batch_size INTEGER NOT NULL);
            INSERT INTO voice_messages(chat_id,message_id,media_path,status) VALUES
            ('one',7,'a.ogg','ready'),('two',7,'a-copy.ogg','ready'),('one',8,'b.ogg','ready');
        """)
        pending = {
            "hash-a": voice_batch.Clip(b"a", 2.0, [("one", 7), ("two", 7)]),
            "hash-b": voice_batch.Clip(b"b", 3.0, [("one", 8)]),
        }
        first = {"segments": [{"start": 0.5, "end": 1.2, "text": "First note."}], "language": "en"}
        second = {"segments": [{"start": 1, "end": 2, "text": "Second note."}], "language": "en"}
        with pytest.raises(voice.VoiceError, match="correctly keyed"):
            voice_batch.save_batch(db, pending, {"results": {"hash-a": first}, "gpu_widths": [2]}, 16)
        assert db.execute("SELECT count(*) FROM voice_transcripts").fetchone() == (0,)

        # Returned note order must not affect which message receives the transcript.
        assert voice_batch.save_batch(db, pending, {
            "results": {"hash-b": second, "hash-a": first}, "gpu_widths": [2],
        }, 16) == (3, 1, 0)
        assert db.execute("""
            SELECT m.chat_id,m.message_id,t.text,p.batch_size
            FROM voice_messages m JOIN voice_transcripts t USING(audio_sha256)
            JOIN voice_batch_provenance p USING(audio_sha256)
            ORDER BY m.chat_id,m.message_id
        """).fetchall() == [("one", 7, "First note.", 16), ("one", 8, "Second note.", 16),
                            ("two", 7, "First note.", 16)]


def test_interrupted_batch_splits_and_recycles_only_after_results_are_committed():
    events = []

    class FakeWorker:
        def __init__(self, generation):
            self.unit = f"fake-{generation}"
            self.generation = generation

        def __enter__(self):
            return self

        def close(self):
            events.append(("close", self.generation))

        def send(self, pending, width):
            events.append(("send", self.generation, tuple(pending), width))
            if self.generation == 1:
                raise voice_batch.WorkerInterrupted("simulated worker OOM")
            return {"ram_bytes": voice_batch.WORKER_RAM_RECYCLE, "ram_peak_bytes": 18 * voice_batch.GIB,
                    "host_available_bytes": 28 * voice_batch.GIB}

    spawned = iter(range(1, 8))
    with voice_batch.WorkerPool(lambda: FakeWorker(next(spawned)), 32) as pool:
        responses = voice_batch.bounded_replies(pool, dict.fromkeys("abcd"), 4)
        first, _, width = next(responses)
        assert tuple(first) == ("a", "b")
        assert width == 2
        assert events == [
            ("send", 1, ("a", "b", "c", "d"), 4), ("close", 1),
            ("send", 2, ("a", "b"), 2),
        ]
        second, _, width = next(responses)
        assert tuple(second) == ("c", "d")
        assert width == 2
        assert events[-2:] == [("close", 2), ("send", 3, ("c", "d"), 2)]
        assert list(responses) == []
        assert events[-1] == ("close", 3)
        assert pool.worker is None


def test_scheduled_worker_turnover_does_not_change_the_requested_batch_size():
    closed = []

    class FakeWorker:
        unit = "fake"

        def __enter__(self):
            return self

        def close(self):
            closed.append(True)

        def send(self, pending, width):
            assert width == 16
            return {"ram_bytes": voice_batch.GIB, "ram_peak_bytes": 2 * voice_batch.GIB,
                    "host_available_bytes": 40 * voice_batch.GIB}

    with voice_batch.WorkerPool(FakeWorker, 1) as pool:
        responses = voice_batch.bounded_replies(pool, {"first": None}, 16)
        assert next(responses)[2] == 16
        assert closed == []
        assert list(responses) == []
        assert closed == [True]


def test_managed_batch_uses_aimgr_and_checks_model(monkeypatch):
    import base64

    worker = voice_batch.Worker(voice.AIMGR_URL, 12)
    audio = b"synthetic"
    digest = hashlib.sha256(audio).hexdigest()
    calls = []
    result = {"backend": "faster-whisper", "model": "large-v3", "device": "GPU"}

    def request(path, **kwargs):
        calls.append(path)
        if path == "/v1/transcription/capabilities":
            return dict(result, managed=True, endpoints=["/transcribe_batch", "/v1/transcription/batch"])
        assert json.loads(kwargs["audio"]) == {
            "batch_size": 4, "recycle_after": 12,
            "items": [{"sha256": digest, "audio": base64.b64encode(audio).decode()}],
        }
        return result

    monkeypatch.setattr(worker.client, "request", request)
    with voice_batch.WorkerPool(lambda: worker, 12) as pool:
        pending = {digest: voice_batch.Clip(audio, 2.)}
        assert pool.send(pending, 4) == result
        assert calls == ["/v1/transcription/capabilities", "/v1/transcription/batch"]
        result["device"] = "CPU"
        with pytest.raises(voice.VoiceError, match="device"):
            pool.send(pending, 4)


def test_worker_negotiates_binary_audio(monkeypatch):
    worker = voice_batch.Worker(voice.AIMGR_URL, 12)
    raw = b"test\x00\n"
    digest = hashlib.sha256(raw).hexdigest()
    reply = {"backend": "faster-whisper", "model": "large-v3", "device": "GPU"}

    def request(path, **kwargs):
        if path == "/v1/transcription/capabilities":
            return dict(reply, managed=True, audio_packet="ASR1", endpoints=["/v1/transcription/batch"])
        magic, header, data = kwargs["audio"].split(b"\n", 2)
        assert magic == b"ASR1" and data == raw
        assert json.loads(header)["items"] == [{"sha256": digest, "length": len(raw)}]
        return reply

    monkeypatch.setattr(worker.client, "request", request)
    with voice_batch.WorkerPool(lambda: worker, 12) as pool:
        assert pool.send({digest: voice_batch.Clip(raw, 2.)}, 4) == reply
