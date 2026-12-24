"""Host-only worker registry shared by the gateway and the desktop tool."""

import hashlib
import json
import re
import secrets
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import time

KEY_SECONDS = 90 * 86400
KEY_PATTERN = re.compile(r"evwk_([a-f0-9]{32})_[A-Za-z0-9_-]{43}")


@dataclass(frozen=True)
class WorkerKey:
    worker_id: str
    name: str
    issued_at: int
    expires_at: int
    verifier: str = field(repr=False)

    def valid(self, now: float) -> bool:
        return self.issued_at <= now < self.expires_at


def _path(directory: Path, worker_id: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{32}", worker_id):
        raise ValueError("Invalid worker ID")
    return directory / "auth" / "kaggle-workers" / f"{worker_id}.json"


def _name(value: str) -> str:
    value = value.strip()
    if not value.isprintable() or not 1 <= len(value) <= 48:
        raise ValueError("Use a name of 1–48 printable characters.")
    return value


def read_key(directory: Path, worker_id: str) -> WorkerKey | None:
    """Read one complete record. Missing or invalid records cannot authorize."""
    try:
        data = json.loads(_path(directory, worker_id).read_bytes())
        record = WorkerKey(**data)
        if (
            record.worker_id == worker_id
            and isinstance(record.name, str)
            and _name(record.name) == record.name
            and type(record.issued_at) is int
            and type(record.expires_at) is int
            and 0 < record.issued_at < record.expires_at < 253402214400
            and record.expires_at - record.issued_at <= KEY_SECONDS
            and re.fullmatch(r"[a-f0-9]{64}", record.verifier)
        ):
            return record
    except (OSError, TypeError, ValueError, RecursionError):
        return None
    return None


def list_keys(directory: Path) -> list[WorkerKey]:
    folder = directory / "auth" / "kaggle-workers"
    records = [read_key(directory, path.stem) for path in folder.glob("*.json")]
    return sorted((key for key in records if key), key=lambda key: key.name.casefold())


def write_json(path: Path, data: object) -> None:
    """Replace a local metadata file without exposing a partial version."""
    encoded = json.dumps(data, ensure_ascii=False).encode()
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_bytes(encoded)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def issue_key(
    directory: Path, name: str, previous: WorkerKey | None = None
) -> tuple[WorkerKey, str]:
    """Create or rotate exactly one worker key. Return plaintext only once."""
    name = _name(name)
    worker_id = previous.worker_id if previous else secrets.token_hex(16)
    path = _path(directory, worker_id)
    path.parent.mkdir(exist_ok=True)
    if previous:
        if previous.name != name or read_key(directory, worker_id) != previous:
            raise OSError("Key changed")
    elif any(key.name.casefold() == name.casefold() for key in list_keys(directory)):
        raise ValueError("Name already exists. Select the worker and rotate its key.")
    token = f"evwk_{worker_id}_{secrets.token_urlsafe(32)}"
    issued = int(time())
    record = WorkerKey(
        worker_id,
        name,
        issued,
        issued + KEY_SECONDS,
        hashlib.sha256(token.encode()).hexdigest(),
    )
    write_json(path, asdict(record))
    return record, token


def revoke_key(directory: Path, previous: WorkerKey) -> None:
    if read_key(directory, previous.worker_id) != previous:
        raise OSError("Key changed")
    _path(directory, previous.worker_id).unlink()


def worker_for(directory: Path, authorization: str, now: float) -> WorkerKey | None:
    """Resolve only the public ID; the HTTPS layer checks the bearer digest."""
    scheme, _, token = authorization.partition(" ")
    match = KEY_PATTERN.fullmatch(token)
    if not match or scheme.lower() != "bearer":
        return None
    worker = read_key(directory, match[1])
    return worker if worker and worker.valid(now) else None
