"""Transcribe queued Telegram audio in GPU batches through aimgr."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import os
import shutil
import subprocess
import time
import wave
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

from .voice import (
    AIMGR_URL,
    BatchMemoryError,
    Transcriber,
    MAX_BYTES,
    MAX_SECONDS,
    BadClip,
    VoiceError,
    inspect,
    json_text,
    probe,
    read_metadata,
    sidecar,
)

CHUNK_SECONDS = 600
SAMPLE_RATE = 16000
GIB = 1024**3
WORKER_RAM_RECYCLE = 16 * GIB
HOST_FREE_MIN = 8 * GIB
DEFAULT_RECYCLE_BATCHES = 32
PROFILE = {
    "backend": "faster-whisper", "model": "large-v3",
    "options": {"task": "transcribe", "beam_size": 4, "vad_filter": True, "batched": False, "postprocess": False},
}


class WorkerInterrupted(VoiceError):
    """An unfinished batch can be retried with a new, narrower worker."""


class Worker:
    """A client for one series of batches. Only aimgr owns the service lifetime."""

    unit = "aimgr/whisper"

    def __init__(self, server, recycle_after):
        self.client = Transcriber(server)
        self.recycle_after = recycle_after

    def __enter__(self):
        caps = self.client.request("/v1/transcription/capabilities")
        self.binary = caps.get("audio_packet") == "ASR1"
        self.batch_path = next((path for path in ("/v1/transcription/batch", "/transcribe_batch")
                                if path in caps.get("endpoints", ())), None)
        if (not caps.get("managed") or not self.batch_path
                or any(caps.get(key) != PROFILE[key] for key in ("model", "backend"))):
            raise VoiceError("Expected managed large-v3 batch transcription from aimgr.")
        return self

    def close(self):
        # Transcriber opens one bounded HTTP request per group. Never stop a shared worker.
        pass

    def send(self, pending, batch_size):
        header = {"batch_size": batch_size, "recycle_after": self.recycle_after}
        if self.binary:
            header["items"] = [{"sha256": key, "length": len(item.audio)} for key,item in pending.items()]
            frame = b"ASR1\n" + json_text(header).encode() + b"\n" + b"".join(item.audio for item in pending.values())
        else:
            header["items"] = [{"sha256": key, "audio": base64.b64encode(item.audio).decode("ascii")}
                               for key,item in pending.items()]
            frame = json_text(header).encode()
        try:
            result = self.client.request(self.batch_path, audio=frame)
        except BatchMemoryError as exc:
            raise WorkerInterrupted(str(exc)) from exc
        if (result.get("device") != "GPU"
                or any(result.get(key) != PROFILE[key] for key in ("model", "backend"))):
            raise VoiceError("Unexpected Whisper model or device. Unfinished notes remain queued.")
        return result


class WorkerPool:
    def __init__(self, make_worker, recycle_batches):
        self.make_worker = make_worker
        self.recycle_batches = recycle_batches
        self.worker = None
        self.groups = 0
        self.generation = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self.worker is not None:
            worker, self.worker = self.worker, None
            worker.close()

    def recycle(self, reason):
        if self.worker is not None:
            print(f"[voice-batch] recycling worker={self.generation} after {self.groups} committed groups: {reason}",
                  flush=True)
            self.close()

    def send(self, pending, batch_size):
        if self.worker is None:
            self.worker = self.make_worker().__enter__()
            self.generation += 1
            self.groups = 0
            print(f"[voice-batch] worker={self.generation} unit={self.worker.unit} RAM cap=24 GiB swap cap=0", flush=True)
        return self.worker.send(pending, batch_size)

    def committed(self, result):
        self.groups += 1
        if result["ram_bytes"] >= WORKER_RAM_RECYCLE:
            self.recycle(f"worker RAM {result['ram_bytes'] / GIB:.1f} GiB")
        elif result["host_available_bytes"] < HOST_FREE_MIN:
            self.recycle("host RAM headroom below 8 GiB")
        elif self.groups >= self.recycle_batches:
            self.recycle("scheduled turnover")


def bounded_replies(worker, pending, batch_size):
    try:
        result = worker.send(pending, batch_size)
    except WorkerInterrupted as exc:
        worker.recycle(str(exc))
        if batch_size <= 1:
            raise VoiceError("A single-note retry still failed; its notes remain queued.") from exc
        width = batch_size // 2
        items = list(pending.items())
        print(f"[voice-batch] retrying uncommitted group with GPU width {width}: {exc}", flush=True)
        for i in range(0, len(items), width):
            yield from bounded_replies(worker, dict(items[i:i + width]), width)
    else:
        for key in ("ram_bytes", "ram_peak_bytes", "host_available_bytes"):
            if type(result.get(key)) is not int or result[key] < 0:
                raise VoiceError("Batch worker did not return memory measurements.")
        yield pending, result, batch_size
        worker.committed(result)


@dataclass
class Clip:
    audio: bytes
    duration: float
    members: list[tuple[str, int]] = field(default_factory=list)


def prepare_file(row, root):
    path = Path(row["path"]).resolve(strict=True)
    if inspect(path, root) != (row["size"], row["mtime_ns"], row["status"]):
        raise BadClip("Media changed since inventory; refresh the manifest.")
    with path.open("rb") as file:
        if row["status"] == "too_large":
            audio = None
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        else:
            audio = file.read(MAX_BYTES + 1)
            digest = hashlib.sha256(audio).hexdigest()
        info = os.fstat(file.fileno())
    if (info.st_size != row["size"] or info.st_mtime_ns != row["mtime_ns"]
            or (audio is not None and len(audio) != row["size"])):
        raise BadClip("Media changed while reading; refresh the manifest.")
    if row["media_sha256"] and row["media_sha256"].lower() != digest:
        raise BadClip("Media failed its canonical content hash.")
    return path, digest, audio


def _chunk_boundary(pcm):
    # Prefer a quiet 100ms interval near the end without losing or repeating
    # samples. The wire format is mono, signed little-endian 16-bit PCM.
    window = SAMPLE_RATE // 10 * 2
    lo = max(0, len(pcm) - 5 * SAMPLE_RATE * 2)
    return min(range(len(pcm), lo, -window),
               key=lambda end: sum(map(abs, memoryview(pcm)[end-window:end].cast("h"))))


def audio_chunks(path, row):
    """Decode once, keeping at most one bounded, independently decodable WAV at a time."""
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-protocol_whitelist", "fd", "-i", "fd:",
        "-map", "0:a:0", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "pipe:1",
    ]
    bound = CHUNK_SECONDS * SAMPLE_RATE * 2
    with path.open("rb") as source:
        def check_source():
            info = os.fstat(source.fileno())
            if (info.st_size, info.st_mtime_ns) != (row["size"], row["mtime_ns"]):
                raise BadClip("Media changed while decoding; refresh the manifest.")

        check_source()
        with subprocess.Popen(command, stdin=source, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as decoder:
            try:
                remainder = b""
                while True:
                    pcm = remainder + decoder.stdout.read(bound - len(remainder))
                    if not pcm:
                        break
                    end = _chunk_boundary(pcm) if len(pcm) == bound else len(pcm)
                    remainder = pcm[end:]
                    buffer = io.BytesIO()
                    with wave.open(buffer, "wb") as wav:
                        wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", ""))
                        wav.writeframes(pcm[:end])
                    yield Clip(buffer.getvalue(), end / (SAMPLE_RATE * 2))
                if decoder.wait() != 0:
                    raise BadClip("Could not decode the entire audio file.")
                check_source()
            finally:
                if decoder.poll() is None:
                    decoder.kill()


def complete(db, key, members):
    db.executemany("""
        UPDATE voice_messages SET status='complete',audio_sha256=?,error=NULL
        WHERE chat_id=? AND message_id=?
    """, ((key, *member) for member in members))


def fail(db, members, error):
    db.executemany("""
        UPDATE voice_messages SET status='failed',error=? WHERE chat_id=? AND message_id=?
    """, ((str(error)[:300], *member) for member in members))


def checked_results(pending, result, batch_size):
    rows = result.get("results")
    widths = result.get("gpu_widths")
    if (not isinstance(rows, dict) or rows.keys() != pending.keys() or not isinstance(widths, list)
            or any(type(width) is not int or not 1 <= width <= batch_size for width in widths)):
        raise VoiceError("GPU batch did not return a complete, correctly keyed response.")
    return rows


def save_batch(db, pending, result, batch_size):
    rows = checked_results(pending, result, batch_size)
    saved = reused = errors = 0
    with db:
        for digest, clip in pending.items():
            reply = rows[digest]
            if "error" in reply:
                fail(db, clip.members, reply["error"])
                errors += len(clip.members)
                continue
            segments = reply["segments"]
            text = " ".join(segment["text"].strip() for segment in segments).strip()
            db.execute("""
                INSERT INTO voice_transcripts(audio_sha256,text,segments_json,language,duration,backend,model)
                VALUES (?,?,?,?,?,'faster-whisper','large-v3')
            """, (digest, text, json_text(segments), reply["language"], clip.duration))
            db.execute("INSERT INTO voice_batch_provenance VALUES (?,?)", (digest, batch_size))
            complete(db, digest, clip.members)
            saved += len(clip.members)
            reused += len(clip.members) - 1
    return saved, reused, errors


def transcribe_long(db, worker, batch_size, path, row, digest, member):
    """Keep the original file identity. Publish nothing until decoding and all chunks succeed."""
    offset = 0.0
    combined = {"segments": [], "language": None}
    widths = []
    with closing(audio_chunks(path, row)) as chunks:
        for index, clip in enumerate(chunks, 1):
            key = hashlib.sha256(clip.audio).hexdigest()
            for sent, response, width in bounded_replies(worker, {key: clip}, batch_size):
                reply = checked_results(sent, response, width)[key]
                if "error" in reply:
                    raise BadClip("Worker rejected an audio chunk.")
                widths.extend(response["gpu_widths"])
                combined["language"] = combined["language"] or reply["language"]
                for segment in reply["segments"]:
                    combined["segments"].append({
                        **segment, "start": round(offset + segment["start"], 3),
                        "end": round(offset + segment["end"], 3),
                    })
            offset += clip.duration
            print(f"[voice-batch] long audio chunk={index} processed_s={offset:.1f}", flush=True)
    if not offset:
        raise BadClip("Decoded audio is empty.")
    save_batch(db, {digest: Clip(b"", offset, [member])},
               {"results": {digest: combined}, "gpu_widths": widths}, batch_size)


def run(db, worker, batch_size, limit, *, include_long_audio=False):
    roots = read_metadata(db, "roots")
    if roots is None or not Path(roots["media_root"]).is_dir():
        raise VoiceError("Mount the media drive and run voice inventory first.")
    if read_metadata(db, "profile") != PROFILE:
        raise VoiceError("Batch mode resumes a Whisper large-v3, beam 4, VAD-enabled voice sidecar.")
    db.execute("""
        CREATE TABLE IF NOT EXISTS voice_batch_provenance(
            audio_sha256 TEXT PRIMARY KEY REFERENCES voice_transcripts(audio_sha256), batch_size INTEGER NOT NULL
        )
    """)
    root = Path(roots["media_root"])
    queue = db.execute("""
        SELECT * FROM voice_messages WHERE status='ready' OR (? AND status='too_large')
        ORDER BY status,path,chat_id,message_id
    """, (include_long_audio,)).fetchall()
    if limit is not None:
        queue = queue[:limit]
    pending = {}
    byte_total = audio_total = saved = failed = skipped = reused = group = 0
    began = time.monotonic()

    def flush():
        nonlocal byte_total, audio_total, saved, failed, reused, group
        if not pending:
            return
        for clips, result, width in bounded_replies(worker, pending, batch_size):
            notes, dedupe, errors = save_batch(db, clips, result, width)
            saved += notes
            failed += errors
            reused += dedupe
            group += 1
            print(f"[voice-batch] group={group} clips={len(clips)} GPU widths={result['gpu_widths']} "
                  f"gpu_pipeline_s={result['elapsed_s']} worker_ram_gib={result['ram_bytes'] / GIB:.2f} "
                  f"worker_peak_gib={result['ram_peak_bytes'] / GIB:.2f} saved={saved} reused={reused} "
                  f"failed={failed} deferred={skipped} elapsed_s={time.monotonic() - began:.1f}", flush=True)
        pending.clear()
        byte_total = audio_total = 0

    for row in queue:
        member = row["chat_id"], row["message_id"]
        try:
            path, digest, audio = prepare_file(row, root)
            if digest in pending:
                pending[digest].members.append(member)
                continue
            if db.execute("SELECT 1 FROM voice_transcripts WHERE audio_sha256=?", (digest,)).fetchone():
                with db:
                    complete(db, digest, [member])
                saved += 1
                reused += 1
                continue
            duration = probe(path)
            if audio is None or duration > MAX_SECONDS:
                if not include_long_audio:
                    skipped += 1
                    continue
                flush()
                transcribe_long(db, worker, batch_size, path, row, digest, member)
                saved += 1
                continue
        except (BadClip, OSError) as exc:
            with db:
                fail(db, [member], exc)
            failed += 1
            continue
        if pending and (byte_total + len(audio) > MAX_BYTES or audio_total + duration > 600):
            flush()
        pending[digest] = Clip(audio, duration, [member])
        byte_total += len(audio)
        audio_total += duration
        if len(pending) == batch_size:
            flush()
    flush()
    print(f"[voice-batch] finished selected={len(queue)} saved={saved} reused={reused} "
          f"failed={failed} deferred={skipped} elapsed_s={time.monotonic() - began:.1f}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--server", default=AIMGR_URL, help="Shared aimgr loopback URL")
    parser.add_argument("--ssh-host", choices=["ai"], help=argparse.SUPPRESS)
    parser.add_argument("--batch-size", type=int, choices=range(1, 17), default=16)
    parser.add_argument("--include-long-audio", action="store_true",
                        help="Stream oversized or long audio through local ffmpeg in bounded chunks")
    parser.add_argument("--worker-recycle-batches", type=int, default=DEFAULT_RECYCLE_BATCHES,
                        help=f"Recycle the worker after at most this many groups (1-{DEFAULT_RECYCLE_BATCHES})")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    if not 1 <= args.worker_recycle_batches <= DEFAULT_RECYCLE_BATCHES:
        parser.error(f"--worker-recycle-batches must be between 1 and {DEFAULT_RECYCLE_BATCHES}.")
    if not shutil.which("ffprobe"):
        parser.error("ffprobe is required.")
    if args.include_long_audio and not shutil.which("ffmpeg"):
        parser.error("--include-long-audio requires ffmpeg.")
    archive = args.db.expanduser().absolute()
    from .archive.compact import sidecar as sidecar_path
    output = args.output.expanduser().absolute() if args.output else sidecar_path(archive, "voice")
    try:
        with (
            sidecar(output, archive, writable=True) as db,
            WorkerPool(lambda: Worker(args.server, args.worker_recycle_batches),
                       args.worker_recycle_batches) as worker,
        ):
            run(db, worker, args.batch_size, args.limit, include_long_audio=args.include_long_audio)
    except (VoiceError, OSError) as exc:
        parser.exit(1, f"tgbackman-voice-batch: {exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "tgbackman-voice-batch: interrupted; committed batches were kept.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
