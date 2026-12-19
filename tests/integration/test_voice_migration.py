import hashlib
import json
import shutil
import sqlite3
import subprocess
from contextlib import closing

import pytest

from tgbackman import voice, voice_migration


def sha(audio):
    return hashlib.sha256(audio).hexdigest()


def archive(path, chats, messages):
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            CREATE TABLE chats(chat_id TEXT PRIMARY KEY,backup_path TEXT);
            CREATE TABLE messages(chat_id TEXT,message_id INTEGER,media_path TEXT,media_sha256 TEXT,
                                  media_type TEXT,is_deleted INTEGER,PRIMARY KEY(chat_id,message_id));
        """)
        db.executemany("INSERT INTO chats VALUES (?,?)", chats)
        db.executemany("INSERT INTO messages VALUES (?,?,?,?,?,?)", messages)
    return path


def migrate_cli(tmp_path, source, sidecar, target, root, *options):
    entry = shutil.which("tgbackman-voice")
    assert entry, "test must run with the installed project entry point on PATH"
    return subprocess.run(
        [entry, "--db", str(target), "migrate", "--source-db", str(source), "--source-sidecar", str(sidecar),
         "--media-root", str(root), *map(str, options)],
        cwd=tmp_path, capture_output=True, text=True, timeout=20, check=False,
    )


@pytest.fixture
def snapshots(tmp_path):
    old = archive(tmp_path / "old.db", [], [])
    prior = tmp_path / "old.voice.sqlite3"
    audio = b"first byte-exact audio"
    linked, orphan = sha(audio), sha(b"not present anymore")
    payloads = [
        (7, linked, "Private Copper Kestrel", '[{"start":0.0,"end":0.5,"text":"Private Copper Kestrel"}]',
         "en", 0.5, "faster-whisper", "large-v3"),
        (22, orphan, "Private Unlinked Puffin", "[]", None, 6.125, "faster-whisper", "large-v3"),
    ]
    profile = {"backend": "faster-whisper", "model": "large-v3", "options": {"task": "transcribe"}}
    history = ("old-chat", 12, "recording.ogg", linked, "/private/old-chat", "/private/old-chat/recording.ogg",
               len(audio), 123, linked, "complete", None)
    with voice.sidecar(prior, old, writable=True) as db, db:
        voice.save_metadata(db, "profile", profile)
        voice.save_metadata(db, "roots", {"media_root": "/private", "recorded_root": "/private"})
        db.execute("""CREATE TABLE voice_batch_provenance(
            audio_sha256 TEXT PRIMARY KEY REFERENCES voice_transcripts(audio_sha256), batch_size INTEGER NOT NULL)""")
        db.executemany("INSERT INTO voice_transcripts VALUES (?,?,?,?,?,?,?,?)", payloads)
        db.execute("INSERT INTO voice_batch_provenance VALUES (?,16)", (linked,))
        db.execute("INSERT INTO voice_messages VALUES (?,?,?,?,?,?,?,?,?,?,?)", history)
    return old, prior, audio, payloads, profile, history


def test_installed_migration_preserves_payloads_and_relinks_only_verified_destination_audio(tmp_path, snapshots):
    old, prior, audio, payloads, profile, history = snapshots
    linked = payloads[0][1]
    new_media = tmp_path / "Telegram Chats"
    new_media.mkdir()
    (new_media / "renamed.ogg").write_bytes(audio)
    (new_media / "recording.ogg").write_bytes(b"wrong bytes, same old name")
    (new_media / "excluded-candidate.ogg").write_bytes(audio)
    (new_media / "outside.ogg").symlink_to(tmp_path / "external.ogg")
    (tmp_path / "external.ogg").write_bytes(audio)
    recorded = tmp_path / "Recorded root"
    canonical = archive(tmp_path / "repaired.db", [("old-chat", str(recorded)), ("new-chat", str(recorded))], [
        ("old-chat", 12, "recording.ogg", None, "voice_message", 0),  # same old coordinates and name, wrong bytes
        ("new-chat", 81, str(recorded / "renamed.ogg"), linked.upper(), "voice_message", 0),
        ("new-chat", 82, "renamed.ogg", None, "voice_message", 0),  # only the bytes provide independent evidence
        ("new-chat", 83, "missing.ogg", linked, "voice_message", 0),
        ("new-chat", 84, "renamed.ogg", sha(b"disagrees"), "voice_message", 0),
        ("new-chat", 85, "outside.ogg", linked, "voice_message", 0),
        ("new-chat", 86, "renamed.ogg", linked, "voice_message", 1),
        ("new-chat", 87, "renamed.ogg", linked, "audio_file", 0),
        ("new-chat", 88, "recording.ogg", linked, "voice_message", 0),  # stale canonical hash cannot stand in for bytes
        ("new-chat", 89, "excluded-candidate.ogg", sha(b"not cached"), "voice_message", 0),
        ("new-chat", 90, "renamed.ogg", linked, "video_file", 0),
    ])
    before = [p.read_bytes() for p in (old, prior, canonical)]
    cli = migrate_cli(tmp_path, old, prior, canonical, new_media, "--recorded-root", recorded)
    assert cli.returncode == 0, cli.stderr
    output = tmp_path / "repaired.db.voice.sqlite3"
    report = json.loads(cli.stdout)
    assert report["migration"] == {"transcripts_preserved": 2, "transcripts_relinked": 1,
                                    "transcripts_unlinked": 1, "source_manifest_rows": 1,
                                    "source_associations_matched_by_audio": 1,
                                    "source_associations_unmatched": 0, "canonical_hash_mismatches": 2,
                                    "audio_paths_hashed": 2, "uncached_audio_paths_skipped": 1,
                                    "uncached_audio_messages_skipped": 1}
    assert report["status"] == {"complete": 3, "failed": 2, "missing": 1, "ready": 2, "unresolved": 1}
    assert "Private" not in cli.stdout + cli.stderr and linked not in cli.stdout + cli.stderr
    assert output.stat().st_mode & 0o777 == 0o600 and output.stat().st_nlink == 1
    assert [p.read_bytes() for p in (old, prior, canonical)] == before
    with voice.sidecar(output, canonical, writable=False) as result:
        assert voice.read_metadata(result, "profile") == profile
        assert voice.read_metadata(result, "roots") == {"media_root": str(new_media), "recorded_root": str(recorded)}
        assert [tuple(row) for row in result.execute("SELECT * FROM voice_transcripts ORDER BY id")] == payloads
        assert tuple(result.execute("SELECT * FROM voice_migration_source_messages").fetchone()) == history
        assert result.execute("SELECT batch_size FROM voice_batch_provenance").fetchone()[0] == 16
        assert result.execute("SELECT rowid FROM voice_fts WHERE voice_fts MATCH 'Puffin'").fetchone()[0] == 22
        assert [tuple(row) for row in result.execute("""
            SELECT chat_id,message_id,audio_sha256 FROM voice_messages WHERE audio_sha256 IS NOT NULL ORDER BY 2
        """)] == [("new-chat", 81, linked), ("new-chat", 82, linked), ("new-chat", 87, linked)]
        assert [tuple(row) for row in result.execute("""
            SELECT source_chat_id,source_message_id,destination_chat_id,destination_message_id
            FROM voice_migration_content_matches ORDER BY destination_message_id
        """)] == [("old-chat", 12, "new-chat", 81), ("old-chat", 12, "new-chat", 82), ("old-chat", 12, "new-chat", 87)]
        assert result.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        assert result.execute("PRAGMA foreign_key_check").fetchall() == []


def test_migration_relinks_large_transcribed_tracks_by_original_hash(tmp_path, snapshots, monkeypatch):
    old, prior, audio, _, _, _ = snapshots
    monkeypatch.setattr(voice, "MAX_BYTES", len(audio) - 1)
    root = tmp_path / "media"
    root.mkdir()
    (root / "track").write_bytes(audio)
    target = archive(tmp_path / "tracks.db", [("chat", str(root))], [
        ("chat", 1, "track", sha(audio), "audio_file", 0),
        ("chat", 2, "track", sha(b"wrong"), "audio_file", 0),
    ])
    result = voice_migration.migrate(target, tmp_path / "tracks.voice", old, prior, root, root)
    assert result["status"] == {"complete": 1, "failed": 1}
    assert result["migration"]["canonical_hash_mismatches"] == 1


def test_migration_preserves_transcripts_when_all_files_are_missing(tmp_path, snapshots):
    old, prior, _, payloads, _, _ = snapshots
    media_root = tmp_path / "empty-media"
    media_root.mkdir()
    target = archive(tmp_path / "without files.db", [("chat", str(media_root))], [
        ("chat", 1, "absent.ogg", payloads[0][1], "voice_message", 0),
    ])
    cli = migrate_cli(tmp_path, old, prior, target, media_root)
    assert cli.returncode == 0, cli.stderr
    report = json.loads(cli.stdout)
    assert report["status"] == {"missing": 1}
    assert report["migration"]["transcripts_unlinked"] == len(payloads)
    assert report["migration"]["source_associations_unmatched"] == 1


def test_migration_empty_archives_and_unmounted_or_blocked_startup(tmp_path):
    source = archive(tmp_path / "original.db", [], [])
    prior = tmp_path / "original.voice.sqlite3"
    with voice.sidecar(prior, source, writable=True):
        pass
    target = archive(tmp_path / "repaired.db", [], [])
    output = tmp_path / "repaired.db.voice.sqlite3"
    root = tmp_path / "missing-root"
    failed = migrate_cli(tmp_path, source, prior, target, root)
    assert failed.returncode == 1 and not output.exists()
    root.mkdir()
    with voice.sidecar(prior, source, writable=True):
        busy = migrate_cli(tmp_path, source, prior, target, root)
        assert busy.returncode == 1 and "Another" in busy.stderr and not output.exists()
    occupied = output.with_name(output.name + "-wal")
    occupied.write_bytes(b"preserve even an orphaned SQLite companion")
    blocked = migrate_cli(tmp_path, source, prior, target, root)
    assert blocked.returncode == 1 and not output.exists()
    assert occupied.read_bytes() == b"preserve even an orphaned SQLite companion"
    occupied.unlink()
    complete = migrate_cli(tmp_path, source, prior, target, root)
    assert complete.returncode == 0, complete.stderr
    assert json.loads(complete.stdout)["messages"] == 0
    assert json.loads(complete.stdout)["migration"]["transcripts_preserved"] == 0
    before = output.read_bytes()
    repeated = migrate_cli(tmp_path, source, prior, target, root)
    assert repeated.returncode == 1 and output.read_bytes() == before


def test_migration_invalid_source_rolls_back_and_publishes_no_partial_sidecar(tmp_path, snapshots):
    old, prior, _, _, _, _ = snapshots
    with closing(sqlite3.connect(prior)) as db, db:
        db.execute("PRAGMA foreign_keys=OFF")
        db.execute("INSERT INTO voice_batch_provenance VALUES ('not-an-existing-transcript', 16)")
    target = archive(tmp_path / "repaired.db", [], [])
    root = tmp_path / "media"
    root.mkdir()
    before = {p.name for p in tmp_path.iterdir()}
    failed = migrate_cli(tmp_path, old, prior, target, root)
    assert failed.returncode == 1 and "FOREIGN KEY constraint failed" in failed.stderr
    assert {p.name for p in tmp_path.iterdir()} == before


def test_migration_preserves_committed_transcripts_still_in_source_wal(tmp_path, snapshots):
    old, prior, _, payloads, _, _ = snapshots
    target = archive(tmp_path / "repaired.db", [], [])
    root = tmp_path / "media"
    root.mkdir()
    # Simulate committed pages not yet checkpointed, with no more changes while
    # migration runs. An immutable SQLite read would omit this transcript.
    with closing(sqlite3.connect(prior)) as source:
        assert source.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
        source.execute("""INSERT INTO voice_transcripts VALUES
                          (27,?,'Private WAL transcript','[]','en',3,'faster-whisper','large-v3')""",
                       (sha(b"audio still in WAL"),))
        source.commit()
        assert prior.with_name(prior.name + "-wal").stat().st_size > 32
        cli = migrate_cli(tmp_path, old, prior, target, root)
        assert cli.returncode == 0, cli.stderr
    assert json.loads(cli.stdout)["migration"]["transcripts_preserved"] == len(payloads) + 1
    with voice.sidecar(tmp_path / "repaired.db.voice.sqlite3", target, writable=False) as result:
        assert result.execute("SELECT text FROM voice_transcripts WHERE id=27").fetchone()[0] == "Private WAL transcript"


def test_migration_summary_scales_with_audio_hash_lookups(tmp_path):
    target = archive(tmp_path / "repaired.db", [], [])
    hashes = [sha(str(i).encode()) for i in range(1_500)]
    with voice.sidecar(tmp_path / "repaired.db.voice.sqlite3", target, writable=True) as db:
        db.executescript(voice_migration.SOURCE_SCHEMA)
        with db:
            db.executemany("""INSERT INTO voice_transcripts(audio_sha256,text,segments_json,duration,backend,model)
                              VALUES (?,'','[]',1,'test','test')""", ((digest,) for digest in hashes))
            db.executemany("""INSERT INTO voice_messages(chat_id,message_id,media_path,audio_sha256,status)
                              VALUES ('new',?,'fixture.ogg',?,'complete')""", enumerate(hashes))
            db.executemany("""INSERT INTO voice_migration_source_messages
                              (chat_id,message_id,media_path,audio_sha256,status)
                              VALUES ('old',?,'fixture.ogg',?,'complete')""", enumerate(reversed(hashes)))
        calls = 0

        def budget():
            nonlocal calls
            calls += 1
            return int(calls > 250)

        # Count VM instructions instead of wall time so slow disks and shared CI
        # runners do not penalize an indexed query with the same semantics.
        db.set_progress_handler(budget, 1_000)
        try:
            counts = voice_migration._counts(db, {})["migration"]
        finally:
            db.set_progress_handler(None, 0)
        assert counts["source_associations_matched_by_audio"] == len(hashes)
        assert counts["source_associations_unmatched"] == 0
