"""Preserve computed voice payloads and rebuild only verified content links."""

from __future__ import annotations

import hashlib
import os
import stat
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

from .voice import VoiceError, closing_fd, inventory, read_metadata, report, save_metadata, sidecar

SOURCE_SCHEMA = """
    CREATE TABLE voice_migration_source_messages(
        chat_id TEXT NOT NULL, message_id INTEGER NOT NULL,
        media_path TEXT NOT NULL, media_sha256 TEXT, backup_path TEXT,
        path TEXT, size INTEGER, mtime_ns INTEGER, audio_sha256 TEXT, status TEXT NOT NULL, error TEXT,
        PRIMARY KEY(chat_id,message_id),
        FOREIGN KEY(audio_sha256) REFERENCES voice_transcripts(audio_sha256)
    );
    CREATE INDEX voice_migration_source_audio ON voice_migration_source_messages(audio_sha256);
    CREATE VIEW voice_migration_content_matches AS
        SELECT s.chat_id AS source_chat_id, s.message_id AS source_message_id,
               d.chat_id AS destination_chat_id, d.message_id AS destination_message_id, s.audio_sha256
        FROM voice_migration_source_messages s JOIN voice_messages d USING(audio_sha256)
        WHERE s.status='complete' AND d.status='complete';
"""
BATCH_SCHEMA = """
    CREATE TABLE voice_batch_provenance(
        audio_sha256 TEXT PRIMARY KEY REFERENCES voice_transcripts(audio_sha256), batch_size INTEGER NOT NULL
    )
"""
DIR_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY


def _copy_transcripts(source, destination):
    # Explicit schema/columns keep legacy manifest rows out of the live index.
    with destination:
        destination.executemany("INSERT INTO voice_transcripts VALUES (?,?,?,?,?,?,?,?)", source.execute("""
            SELECT id,audio_sha256,text,segments_json,language,duration,backend,model FROM voice_transcripts
        """))
        destination.executemany("INSERT INTO voice_migration_source_messages VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                                source.execute("""
            SELECT chat_id,message_id,media_path,media_sha256,backup_path,path,size,mtime_ns,audio_sha256,status,error
            FROM voice_messages
        """))
        if source.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='voice_batch_provenance'").fetchone():
            destination.execute(BATCH_SCHEMA)
            destination.executemany("INSERT INTO voice_batch_provenance VALUES (?,?)",
                                    source.execute("SELECT audio_sha256,batch_size FROM voice_batch_provenance"))
        for key, value in source.execute("SELECT key,value FROM voice_metadata WHERE key='profile'"):
            destination.execute("INSERT INTO voice_metadata VALUES (?,?)", (key, value))
        save_metadata(destination, "migration_source", {
            "archive_path": read_metadata(source, "archive_path"), "roots": read_metadata(source, "roots"),
        })


def _signature(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _read_digest(path, root, root_fd, size, mtime_ns):
    """Read a stable regular file beneath the held directory, never follow a link."""
    parts = path.relative_to(root).parts
    if not parts or ".." in parts:
        return None
    try:
        with ExitStack() as handles:
            fd = root_fd
            for part in parts[:-1]:
                fd = os.open(part, DIR_FLAGS, dir_fd=fd)
                handles.callback(os.close, fd)
            file_fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
            handles.callback(os.close, file_fd)
            found = os.fstat(file_fd)
            # The worker request limit is not a file size limit. Hash in
            # bounded blocks even when inference required multiple chunks.
            if (not stat.S_ISREG(found.st_mode) or size <= 0
                    or (found.st_size, found.st_mtime_ns) != (size, mtime_ns)):
                return None
            digest = hashlib.sha256()
            remaining = size
            while remaining:
                block = os.read(file_fd, min(remaining, 1024 * 1024))
                if not block:
                    return None
                remaining -= len(block)
                digest.update(block)
            if os.read(file_fd, 1):
                return None
            if _signature(found) != _signature(os.fstat(file_fd)) or _signature(found) != _signature(
                path.stat(follow_symlinks=False)
            ):
                return None
            return digest.hexdigest()
    except OSError:
        return None


def _relink(db, root):
    transcripts = {row[0] for row in db.execute("SELECT audio_sha256 FROM voice_transcripts")}
    scan = {"audio_paths_hashed": 0, "uncached_audio_paths_skipped": 0,
            "uncached_audio_messages_skipped": 0, "canonical_hash_mismatches": 0}
    if not transcripts:
        scan["uncached_audio_paths_skipped"], scan["uncached_audio_messages_skipped"] = db.execute("""
            SELECT count(DISTINCT path),count(*) FROM voice_messages WHERE status IN ('ready','too_large')
        """).fetchone()
        return scan
    with closing_fd(root, DIR_FLAGS, 0) as root_fd, db:
        candidates = db.execute("""
            SELECT path,size,mtime_ns,chat_id,message_id,media_sha256
            FROM voice_messages WHERE status IN ('ready','too_large') ORDER BY path,size,mtime_ns
        """).fetchall()
        for (path, size, mtime_ns), rows in groupby(candidates, key=lambda row: row[:3]):
            members = list(rows)
            # A canonical checksum can rule out cache reuse, but never proves
            # file availability. A shared path is read if any member can link.
            if not any(not expected or (isinstance(expected, str) and expected.lower() in transcripts)
                       for _, _, _, _, _, expected in members):
                scan["uncached_audio_paths_skipped"] += 1
                scan["uncached_audio_messages_skipped"] += len(members)
                continue
            digest = _read_digest(Path(path), root, root_fd, size, mtime_ns)
            scan["audio_paths_hashed"] += digest is not None
            for _, _, _, chat, message, expected in members:
                if digest is None:
                    error = "Audio could not be safely read or changed during migration."
                elif expected and (not isinstance(expected, str) or digest != expected.lower()):
                    scan["canonical_hash_mismatches"] += 1
                    error = "Audio does not match the canonical SHA-256."
                elif digest in transcripts:
                    db.execute("""UPDATE voice_messages SET audio_sha256=?,status='complete',error=NULL
                                  WHERE chat_id=? AND message_id=?""", (digest, chat, message))
                    continue
                else:
                    continue
                db.execute("UPDATE voice_messages SET status='failed',error=? WHERE chat_id=? AND message_id=?",
                           (error, chat, message))
    return scan


def _counts(db, scan):
    counts = report(db)
    preserved = db.execute("SELECT count(*) FROM voice_transcripts").fetchone()[0]
    linked = counts["unique_transcribed_clips"]
    # A status-index scan per source row is quadratic for a large complete set.
    old_rows, old_associations, old_matched = db.execute("""
        SELECT count(*), count(audio_sha256) FILTER (WHERE status='complete'),
               count(*) FILTER (WHERE status='complete' AND EXISTS (
                   SELECT 1 FROM voice_messages d INDEXED BY voice_messages_audio
                   WHERE d.audio_sha256=s.audio_sha256 AND d.status='complete'
               )) FROM voice_migration_source_messages s
    """).fetchone()
    return {**counts, "migration": {
        "transcripts_preserved": preserved, "transcripts_relinked": linked, "transcripts_unlinked": preserved - linked,
        "source_manifest_rows": old_rows, "source_associations_matched_by_audio": old_matched,
        "source_associations_unmatched": old_associations - old_matched, **scan,
    }}


def _require_fresh(output):
    if any(os.path.lexists(str(output) + suffix) for suffix in ("", "-wal", "-shm", "-journal")):
        raise VoiceError("Choose a fresh output path; the voice sidecar or a SQLite companion already exists.")


def migrate(archive, output, source_archive, source_sidecar, media_root, recorded_root):
    archive = archive.resolve(strict=True)
    if archive == source_archive.resolve() or (source_archive.exists() and archive.samefile(source_archive)):
        raise VoiceError("Migrate against a separate, repaired archive, not the original Telegram database.")
    if output.resolve() == source_archive.resolve():
        raise VoiceError("Use a separate voice sidecar, not the original archive path.")
    root = media_root.resolve()
    if not root.is_dir():
        raise VoiceError("The new Telegram media root is not an accessible directory.")
    _require_fresh(output)
    with sidecar(source_sidecar, source_archive, writable=False, stable=True) as source:
        source.execute("BEGIN")
        if read_metadata(source, "archive_path") is None:
            raise VoiceError("The source sidecar does not identify its original Telegram archive.")
        with TemporaryDirectory(prefix=".tgbackman-voice-", dir=output.parent) as private:
            staged = Path(private) / "voice.sqlite3"
            with sidecar(staged, archive, writable=True) as destination:
                destination.executescript(SOURCE_SCHEMA)
                _copy_transcripts(source, destination)
                inventory(destination, archive, root, recorded_root, allow_unavailable=True)
                scan = _relink(destination, root)
                result = _counts(destination, scan)
                if destination.execute("PRAGMA quick_check").fetchone()[0] != "ok" or destination.execute(
                    "PRAGMA foreign_key_check"
                ).fetchone() is not None:
                    raise VoiceError("The new voice sidecar failed SQLite integrity checks.")
                with destination:
                    destination.execute("INSERT INTO voice_fts(voice_fts,rank) VALUES('integrity-check',1)")
                if destination.execute("PRAGMA journal_mode=DELETE").fetchone()[0] != "delete":
                    raise VoiceError("Could not close the new voice sidecar's write-ahead log safely.")
            with closing_fd(staged, os.O_RDONLY | os.O_NOFOLLOW, 0) as fd:
                os.fsync(fd)
            _require_fresh(output)
            os.link(staged, output, follow_symlinks=False)
        with closing_fd(output.parent.resolve(), DIR_FLAGS, 0) as fd:
            os.fsync(fd)
    return result
