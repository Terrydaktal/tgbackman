from pathlib import Path


def sidecar(archive, kind):
    archive = Path(archive)
    if archive.name == "telegram.db" and (archive.parent / "compact-ready.json").is_file():
        return archive.with_name(f"{kind}.db")
    return Path(f"{archive}.{kind}.sqlite3")
