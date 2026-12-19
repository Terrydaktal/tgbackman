"""Index Telegram voice notes, audio tracks and audio sent as documents."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import shutil
import sqlite3
import stat
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

VOICE_APPLICATION_ID = 0x54475631  # TGV1
AIMGR_URL = "http://127.0.0.1:18000"
MAX_BYTES = 32 * 1024 * 1024
MAX_SECONDS = 1800
SCHEMA = """
    CREATE TABLE IF NOT EXISTS voice_metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS voice_transcripts(
        id INTEGER PRIMARY KEY, audio_sha256 TEXT NOT NULL UNIQUE,
        text TEXT NOT NULL, segments_json TEXT NOT NULL, language TEXT, duration REAL NOT NULL,
        backend TEXT NOT NULL, model TEXT NOT NULL
    );
    CREATE VIRTUAL TABLE IF NOT EXISTS voice_fts USING fts5(
        text, content='voice_transcripts', content_rowid='id', tokenize='unicode61'
    );
    CREATE TRIGGER IF NOT EXISTS voice_transcripts_ai AFTER INSERT ON voice_transcripts BEGIN
        INSERT INTO voice_fts(rowid,text) VALUES (new.id,new.text);
    END;
    CREATE TABLE IF NOT EXISTS voice_messages(
        chat_id TEXT NOT NULL, message_id INTEGER NOT NULL,
        media_path TEXT NOT NULL, media_sha256 TEXT, backup_path TEXT,
        path TEXT, size INTEGER, mtime_ns INTEGER, audio_sha256 TEXT, status TEXT NOT NULL, error TEXT,
        PRIMARY KEY(chat_id,message_id),
        FOREIGN KEY(audio_sha256) REFERENCES voice_transcripts(audio_sha256)
    );
    CREATE INDEX IF NOT EXISTS voice_messages_audio ON voice_messages(audio_sha256);
    CREATE INDEX IF NOT EXISTS voice_messages_status ON voice_messages(status);
"""


class VoiceError(RuntimeError):
    pass


class BadClip(VoiceError):
    pass


def json_text(value):
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True)


def read_only(path, *, immutable=False):
    query = "?mode=ro&immutable=1" if immutable else "?mode=ro"
    return sqlite3.connect(path.absolute().as_uri() + query, uri=True)


@contextmanager
def sidecar(path, archive, *, writable, stable=False):
    if path == archive or path.resolve() == archive.resolve() or (
        path.exists() and archive.exists() and path.samefile(archive)
    ):
        raise VoiceError("Use a separate voice sidecar, not the Telegram database.")
    flags = os.O_RDWR | os.O_CREAT if writable else os.O_RDONLY
    with closing_fd(path, flags | os.O_NOFOLLOW, 0o600) as fd:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1 or info.st_mode & 0o077:
            raise VoiceError("The voice sidecar must be an owner-only regular file, not a link.")
        if writable or stable:
            try:
                fcntl.flock(fd, (fcntl.LOCK_EX if writable else fcntl.LOCK_SH) | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise VoiceError("Another inventory or transcription run is writing this sidecar.") from exc
        # A quiesced, checkpointed source needs no SQLite journal files. If a
        # journal exists, ordinary read-only SQLite must process it: immutable
        # mode can ignore committed data still present in the WAL.
        checkpointed = stable and not any(os.path.lexists(str(path) + suffix) for suffix in ("-wal", "-journal"))
        with closing(sqlite3.connect(path) if writable else read_only(path, immutable=checkpointed)) as db:
            db.row_factory = sqlite3.Row
            app_id = db.execute("PRAGMA application_id").fetchone()[0]
            if app_id != VOICE_APPLICATION_ID:
                if not writable or app_id or db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                    raise VoiceError("Not a Telegram voice sidecar.")
                db.executescript(SCHEMA + f"PRAGMA application_id={VOICE_APPLICATION_ID}; PRAGMA user_version=1;")
            if db.execute("PRAGMA user_version").fetchone()[0] != 1:
                raise VoiceError("Unsupported Telegram voice sidecar version.")
            db.execute("PRAGMA foreign_keys=ON")
            archive_path = str(archive.resolve())
            owner = read_metadata(db, "archive_path")
            if owner is not None and owner != archive_path:
                raise VoiceError("This voice sidecar belongs to another Telegram archive.")
            if writable:
                db.execute("PRAGMA journal_mode=WAL")
                if owner is None:
                    with db:
                        save_metadata(db, "archive_path", archive_path)
            yield db


@contextmanager
def closing_fd(path, flags, mode):
    fd = os.open(path, flags, mode)
    try:
        yield fd
    finally:
        os.close(fd)


def read_metadata(db, key):
    row = db.execute("SELECT value FROM voice_metadata WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row is not None else None


def save_metadata(db, key, value):
    db.execute("INSERT OR REPLACE INTO voice_metadata VALUES (?,?)", (key, json_text(value)))


def local_path(media_path, backup_path, recorded_root, media_root):
    if not media_path or "://" in media_path or "\0" in media_path:
        return None
    original = Path(media_path)
    if not original.is_absolute():
        if not backup_path or not Path(backup_path).is_absolute():
            return None
        original = Path(backup_path) / original
    original = Path(os.path.abspath(original))
    if not original.is_relative_to(recorded_root):
        return None
    return media_root / original.relative_to(recorded_root)


def inspect(path, root):
    try:
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(root):
            return None, None, "unresolved"
        info = resolved.stat()
    except FileNotFoundError:
        return None, None, "missing"
    except (OSError, RuntimeError):
        return None, None, "unreadable"
    if not stat.S_ISREG(info.st_mode):
        return None, None, "unreadable"
    return info.st_size, info.st_mtime_ns, (
        "empty" if not info.st_size else "too_large" if info.st_size > MAX_BYTES else "ready"
    )


def _audio_metadata(path):
    # A document can be a playlist. Give ffprobe a seekable descriptor, not
    # permission to follow references to other files or network resources.
    with path.open("rb") as handle:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-protocol_whitelist", "fd", "-show_entries",
             "format=duration:stream=codec_type,codec_name:stream_disposition=attached_pic", "-of", "json", "fd:"],
            stdin=handle, capture_output=True, timeout=15, check=False,
        )
    if result.returncode:
        if result.returncode != 1 or b"Protocol not found" in result.stderr:
            raise VoiceError("Audio detection requires a working ffprobe with fd protocol support.")
        return None
    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    if any(s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
           for s in streams):
        return None
    if any(s.get("codec_type") == "audio" and s.get("codec_name") for s in streams):
        return data.get("format", {})
    return None


def _audio_documents(paths, root, files):
    def check(path):
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(root) or inspect(resolved, root) != files[path]:
            raise VoiceError("Document changed during inventory; refresh the manifest.")
        return _audio_metadata(resolved) is not None

    # Probe each local document once. A missing/broken probe must not cause a
    # partial refresh that removes earlier message-to-transcript associations.
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            return {p for p, audio in zip(paths, pool.map(check, paths)) if audio}
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise VoiceError("Could not inspect documents with ffprobe; inventory was not updated.") from exc


def inventory(db, archive, media_root, recorded_root, *, allow_unavailable=False):
    root = media_root.resolve(strict=True)
    if not root.is_dir():
        raise VoiceError("The Telegram media root is not a mounted backup directory.")
    with closing(read_only(archive)) as source:
        source.row_factory = sqlite3.Row
        rows = source.execute("""
            SELECT m.chat_id,m.message_id,coalesce(m.media_path,'') AS media_path,m.media_sha256,c.backup_path,
                   m.media_type IN ('file','document') AS document
            FROM messages m LEFT JOIN chats c USING(chat_id)
            WHERE m.media_type IN ('voice_message','audio_file','audio','voice','music','file','document')
              AND m.is_deleted=0
        """).fetchall()
    candidates = [
        (row, local_path(row["media_path"], row["backup_path"], recorded_root, root))
        for row in rows
    ]
    files = {path: inspect(path, root) for path in sorted({path for _, path in candidates if path is not None})}
    documents = sorted({path for row, path in candidates if row["document"] and path is not None
                        and files[path][2] in {"ready", "too_large"}})
    audio = _audio_documents(documents, root, files)
    candidates = [(row[:-1], path) for row, path in candidates if not row["document"] or path in audio]
    if not candidates and not allow_unavailable:
        raise VoiceError("No audio messages found; verify the canonical Telegram database.")
    if not allow_unavailable and not any(
        path is not None and files[path][2] in {"ready", "empty", "too_large"} for _, path in candidates
    ):
        raise VoiceError("No referenced files were found. Check the mount and recorded root before refreshing the manifest.")
    same_file = ("voice_messages.path IS excluded.path AND voice_messages.size IS excluded.size "
                 "AND voice_messages.mtime_ns IS excluded.mtime_ns "
                 "AND voice_messages.media_sha256 IS excluded.media_sha256 "
                 "AND (excluded.status='ready' OR (excluded.status='too_large' "
                 "AND voice_messages.status IN ('complete','failed')))")
    with db:
        db.execute("CREATE TEMP TABLE current_voices(chat_id TEXT,message_id INTEGER,PRIMARY KEY(chat_id,message_id))")
        db.executemany("INSERT INTO current_voices VALUES (?,?)", (r[:2] for r, _ in candidates))
        db.execute("""
            DELETE FROM voice_messages WHERE NOT EXISTS (
                SELECT 1 FROM current_voices c
                WHERE c.chat_id=voice_messages.chat_id AND c.message_id=voice_messages.message_id
            )
        """)
        db.executemany(f"""
            INSERT INTO voice_messages(chat_id,message_id,media_path,media_sha256,backup_path,path,size,mtime_ns,status)
            VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(chat_id,message_id) DO UPDATE SET
                media_path=excluded.media_path,media_sha256=excluded.media_sha256,backup_path=excluded.backup_path,
                path=excluded.path,size=excluded.size,mtime_ns=excluded.mtime_ns,
                audio_sha256=CASE WHEN {same_file} THEN voice_messages.audio_sha256 END,
                error=CASE WHEN {same_file} THEN voice_messages.error END,
                status=CASE WHEN {same_file} THEN voice_messages.status ELSE excluded.status END
        """, ((*row, str(path) if path is not None else None, *files.get(path, (None, None, "unresolved")))
              for row, path in candidates))
        db.execute("DROP TABLE current_voices")
        save_metadata(db, "roots", {"media_root": str(root), "recorded_root": str(recorded_root)})


def report(db):
    counts = {row[0]: row[1] for row in db.execute(
        "SELECT status,count(*) FROM voice_messages GROUP BY status ORDER BY status"
    )}
    unique = db.execute("""
        SELECT count(*),coalesce(sum(size),0) FROM (
            SELECT DISTINCT path,size FROM voice_messages WHERE status IN ('ready','complete','failed')
        )
    """).fetchone()
    transcribed = db.execute("""
        SELECT count(*),coalesce(sum(duration),0),count(*) FILTER (WHERE trim(text)='')
        FROM voice_transcripts v WHERE EXISTS (SELECT 1 FROM voice_messages m WHERE m.audio_sha256=v.audio_sha256)
    """).fetchone()
    return {"messages": sum(counts.values()), "status": counts, "unique_candidate_paths": unique[0],
            "candidate_bytes": unique[1], "unique_transcribed_clips": transcribed[0],
            "transcribed_audio_seconds": round(transcribed[1], 2), "empty_transcripts": transcribed[2]}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class BatchMemoryError(VoiceError):
    """The managed GPU worker ran out of memory while executing a batch."""


class Transcriber:
    def __init__(self, url):
        parsed = urlsplit(url)
        if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "::1", "localhost"}
                or parsed.username or parsed.password or parsed.path not in {"", "/"}
                or parsed.query or parsed.fragment):
            raise VoiceError("Use a loopback HTTP endpoint, with an SSH tunnel for a remote server.")
        self.url = url.rstrip("/")
        self.managed = parsed.port == 18000
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def request(self, endpoint, *, audio=None, options=None):
        if endpoint == "/health" and self.managed:
            endpoint = "/v1/transcription/capabilities"
        batch = endpoint in ("/v1/transcription/batch", "/transcribe_batch")
        limit = (16 if batch else 8) * 1024 * 1024
        timeout = 780 if batch else 360 if audio is not None else 10
        headers = {}
        if batch:
            headers = {"Content-Type": "application/octet-stream" if audio and audio.startswith(b"ASR1\n") else "application/json"}
        elif audio is not None:
            headers = {"Content-Type": "application/octet-stream", "X-Transcribe-Options": json_text(options)}
        headers["X-Aimgr-Client"] = "tgbackman"
        try:
            with self.opener.open(Request(self.url + endpoint, data=audio, headers=headers), timeout=timeout) as response:
                raw = response.read(limit + 1)
                if len(raw) > limit:
                    raise VoiceError("Transcription server response exceeded its size limit.")
                result = json.loads(raw)
        except HTTPError as exc:
            with exc:
                body = exc.read(2048).decode("utf-8", "replace")
            if batch and exc.code == 507:
                raise BatchMemoryError("Whisper batch exhausted worker memory.") from exc
            if exc.code in {429, 503}:
                raise VoiceError("Transcription unavailable or waiting for GPU. Retry with the same queue.") from exc
            if audio is not None and exc.code in {400, 422, 500} and (
                "InvalidDataError" in body or "could not decode" in body.lower()
                or "invalid audio" in body.lower()
            ):
                raise BadClip("Server rejected the audio as invalid.") from exc
            raise VoiceError(f"Server returned HTTP {exc.code}; stopped without consuming queued clips.") from exc
        except (OSError, URLError, ValueError) as exc:
            raise VoiceError(f"Cannot use transcription server at {self.url}: {exc}") from exc
        if not isinstance(result, dict):
            raise VoiceError("Transcription server returned an invalid response.")
        return result


def probe(path):
    try:
        duration = float((_audio_metadata(path) or {})["duration"])
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError()
    except (subprocess.SubprocessError, ValueError, KeyError) as exc:
        raise BadClip("ffprobe did not find a decodable audio stream with a valid duration.") from exc
    return duration


def transcribe(
    db, client, *, limit=None, seed=None, chat_id=None, retry_failed=False, vad=True,
    max_clip_seconds=MAX_SECONDS, require_gpu=False,
):
    if not shutil.which("ffprobe"):
        raise VoiceError("Install ffprobe before transcribing.")
    roots = read_metadata(db, "roots")
    if roots is None or not Path(roots["media_root"]).is_dir():
        raise VoiceError("Run inventory with the backup drive mounted first.")
    health = client.request("/health")
    segments_path = next((path for path in ("/v1/transcription/segments", "/transcribe_segments")
                          if path in health.get("endpoints", ())), None)
    if not segments_path or not health.get("backend") or not health.get("model"):
        raise VoiceError("The server does not advertise segment transcription with a known model.")
    options = {"task": "transcribe", "beam_size": 4, "vad_filter": vad, "batched": False, "postprocess": False}
    profile = {"backend": health["backend"], "model": health["model"], "options": options}
    previous = read_metadata(db, "profile")
    if previous is not None and previous != profile:
        raise VoiceError("This sidecar uses different ASR settings. Use the original settings or a separate sidecar.")
    with db:
        save_metadata(db, "profile", profile)
    statuses = ("ready", "failed") if retry_failed else ("ready",)
    filters = "status IN (" + ",".join("?" for _ in statuses) + ")"
    params = list(statuses)
    if chat_id:
        filters += " AND chat_id=?"
        params.append(chat_id)
    queue = db.execute(
        f"SELECT * FROM voice_messages WHERE {filters} ORDER BY path,chat_id,message_id", params
    ).fetchall()
    available = len(queue)
    if seed is not None:
        random.Random(seed).shuffle(queue)
    if limit is not None:
        queue = queue[:limit]
    root = Path(roots["media_root"])
    began = time.monotonic()
    run = {"selected": len(queue), "queued_before": available, "performed_inferences": 0, "reused": 0,
           "failed": 0, "duration_skipped": 0, "no_speech": 0,
           "audio_seconds": 0.0, "language_counts": {}, "devices": {}}
    for index, row in enumerate(queue, 1):
        ident = row["chat_id"], row["message_id"]
        try:
            path = Path(row["path"]).resolve(strict=True)
            if not path.is_relative_to(root) or inspect(path, root) != (row["size"], row["mtime_ns"], "ready"):
                raise BadClip("Media changed since inventory; refresh the manifest.")
            with path.open("rb") as audio_file:
                audio = audio_file.read(MAX_BYTES + 1)
                info = os.fstat(audio_file.fileno())
            if len(audio) != row["size"] or info.st_mtime_ns != row["mtime_ns"]:
                raise BadClip("Media changed while reading; refresh the manifest.")
            digest = hashlib.sha256(audio).hexdigest()
            if row["media_sha256"] and digest != row["media_sha256"].lower():
                raise BadClip("Audio does not match the canonical SHA-256.")
            if db.execute("SELECT 1 FROM voice_transcripts WHERE audio_sha256=?", (digest,)).fetchone():
                run["reused"] += 1
                record = None
            else:
                duration = probe(path)
                if duration > max_clip_seconds:
                    run["duration_skipped"] += 1
                    continue
                result = client.request(segments_path, audio=audio, options=options)
                if (result.get("backend") != profile["backend"] or result.get("model") != profile["model"]
                        or not isinstance(result.get("text"), str) or not isinstance(result.get("segments"), list)):
                    raise VoiceError("Segment response is invalid or the server model changed; stopped.")
                text = result["text"].strip()
                lang = result.get("language") or "unknown"
                device = result.get("device") or "unknown"
                if (require_gpu or health.get("managed")) and device != "GPU":
                    raise VoiceError(f"Server returned device={device}; stopped with the clip still queued.")
                record = (digest, text, json_text(result["segments"]), lang, duration, profile["backend"], profile["model"])
                run["performed_inferences"] += 1
                run["audio_seconds"] += duration
                run["no_speech"] += not text
                for counts, key in ((run["language_counts"], lang), (run["devices"], device)):
                    counts[key] = counts.get(key, 0) + 1
            with db:
                if record is not None:
                    db.execute("""
                        INSERT OR IGNORE INTO voice_transcripts(audio_sha256,text,segments_json,language,duration,backend,model)
                        VALUES (?,?,?,?,?,?,?)
                    """, record)
                db.execute("""
                    UPDATE voice_messages SET audio_sha256=?,status='complete',error=NULL
                    WHERE chat_id=? AND message_id=?
                """, (digest, *ident))
        except (BadClip, OSError) as exc:
            with db:
                db.execute("UPDATE voice_messages SET status='failed',error=? WHERE chat_id=? AND message_id=?",
                           (str(exc)[:300], *ident))
            run["failed"] += 1
        if index % 25 == 0:
            print(f"[voice] {index}/{len(queue)} | {run['performed_inferences']} inferred | {run['failed']} failed",
                  file=sys.stderr, flush=True)
    run["elapsed_seconds"] = round(time.monotonic() - began, 2)
    run["audio_seconds"] = round(run["audio_seconds"], 2)
    return run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True, help="Canonical Telegram SQLite archive (read-only)")
    parser.add_argument("--output", type=Path, help="Private voice SQLite sidecar (default: <db>.voice.sqlite3)")
    actions = parser.add_subparsers(dest="action", required=True)
    scan = actions.add_parser("inventory", help="Find voice notes, tracks and audio-only documents with ffprobe")
    scan.add_argument("--media-root", type=Path, required=True, help="Mounted Telegram Backup directory")
    scan.add_argument("--recorded-root", type=Path, help="Original Telegram Backup path if media was relocated")
    migration = actions.add_parser("migrate", help="Rebuild a private sidecar from previously computed transcripts")
    migration.add_argument("--source-db", type=Path, required=True, help="Archive path recorded by the old sidecar")
    migration.add_argument("--source-sidecar", type=Path, required=True, help="Existing private voice sidecar")
    migration.add_argument("--media-root", type=Path, required=True, help="Mounted media root for the repaired archive")
    migration.add_argument("--recorded-root", type=Path, help="Media root recorded by the repaired archive, if different")
    run = actions.add_parser("run", help="Transcribe queued clips and save each result")
    run.add_argument("--server", default=AIMGR_URL, help="Loopback URL (default: shared aimgr tunnel on port 18000)")
    run.add_argument("--limit", type=int, help="Cap the selected message count for a pilot")
    run.add_argument("--seed", type=int, help="Sample from the pending queue in reproducible random order")
    run.add_argument("--chat-id")
    run.add_argument("--retry-failed", action="store_true")
    run.add_argument("--no-vad", action="store_true", help="Disable VAD; requires a separate sidecar from VAD runs")
    run.add_argument("--require-gpu", action="store_true", help="Stop instead of saving a CPU-fallback response")
    run.add_argument("--max-clip-seconds", type=int, default=MAX_SECONDS,
                     help=f"Leave longer notes queued; choose 1 to {MAX_SECONDS} seconds")
    actions.add_parser("status", help="Report manifest and transcription coverage")
    args = parser.parse_args(argv)
    archive = args.db.expanduser().absolute()
    from .archive.compact import sidecar as sidecar_path
    output = args.output.expanduser().absolute() if args.output else sidecar_path(archive, "voice")
    if args.action == "run" and ((args.limit is not None and args.limit < 1)
                                 or (args.seed is not None and args.limit is None)):
        parser.error("--limit must be positive; --seed requires --limit")
    if args.action == "run" and not 1 <= args.max_clip_seconds <= MAX_SECONDS:
        parser.error(f"--max-clip-seconds must be between 1 and {MAX_SECONDS}")
    try:
        if args.action == "migrate":
            from tgbackman.voice_migration import migrate

            root = args.media_root.expanduser().absolute()
            result = migrate(archive, output, args.source_db.expanduser().absolute(),
                             args.source_sidecar.expanduser().absolute(), root,
                             (args.recorded_root or root).expanduser().absolute())
            print(json.dumps(result, indent=2))
            return 0
        with sidecar(output, archive, writable=args.action != "status") as db:
            result = None
            if args.action == "inventory":
                root = args.media_root.expanduser().absolute()
                inventory(db, archive, root, (args.recorded_root or root).expanduser().absolute())
            elif args.action == "run":
                result = transcribe(db, Transcriber(args.server), limit=args.limit, seed=args.seed,
                                    chat_id=args.chat_id, retry_failed=args.retry_failed, vad=not args.no_vad,
                                    max_clip_seconds=args.max_clip_seconds, require_gpu=args.require_gpu)
            print(json.dumps({"sidecar": str(output), **report(db), **({"run": result} if result else {})}, indent=2))
    except (OSError, sqlite3.Error, VoiceError) as exc:
        parser.exit(1, f"tgbackman-voice: {exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "tgbackman-voice: interrupted; committed results were kept.\n")
    return 0


if __name__ == "__main__":
    # Keep the class identity shared with the migration and batch modules.
    from tgbackman.voice import main as installed_main

    raise SystemExit(installed_main())
