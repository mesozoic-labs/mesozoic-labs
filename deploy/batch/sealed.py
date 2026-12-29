"""Bounded GCS recovery for finished runs too large for one ZIP.

The inventory orders the files, so even a single large file can span shards.
Only the last write (the inventory itself) commits a publishable recovery point.
"""

import gzip
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from environments.shared.file_io import sha256_hex

from .archives import relative_path

# A small fraction of the boot disk, independent of the total size of the run.
_SHARD_BYTES = 256 * 1024**2
_INDEX_BYTES = 32 * 1024**2


def _groups(files, limit):
    """Use identical byte ranges to pack and unpack, independent of filesystem order."""
    if limit <= 0:
        raise ValueError("Invalid sealed shard limit")
    group = []
    free = limit
    for name, (size, _) in sorted(files.items()):
        relative_path(name)
        offset = 0
        while True:
            if not free:
                yield group
                group = []
                free = limit
            length = min(free, size - offset)
            group.append((name, offset, length))
            offset += length
            free -= length
            if offset == size:
                break
    if group:
        yield group


def _copy(source, target, length, *, hasher=None):
    while length:
        block = source.read(min(length, 1024**2))
        if not block:
            raise ValueError("Truncated sealed file")
        if hasher is not None:
            hasher.update(block)
        target.write(block)
        length -= len(block)


def inventory(files):
    return {name: [path.stat().st_size, sha256_hex(path)] for name, path in files}


def save(store, files, step, limit):
    """Upload content-addressed pieces, reusing any identical, verified prior transfers."""
    records = inventory(files)
    if store.marker not in records:
        raise ValueError("Cannot seal an unfinished run")
    prefix = store.recovery + "parts/"
    existing = {entry["name"]: entry for entry in store.client.list(store.recovery)}
    shards = []
    with TemporaryDirectory() as temp:
        path = Path(temp) / "part"
        # Leave ample room for gzip framing and incompressible data.
        shard_size = min(_SHARD_BYTES, limit // 2)
        hasher = hashlib.sha256()
        for group in _groups(records, shard_size):
            with gzip.GzipFile(path, "wb", compresslevel=1, mtime=0) as stream:
                for name, offset, length in group:
                    with (store.run / name).open("rb") as source:
                        source.seek(offset)
                        _copy(source, stream, length, hasher=hasher)
                        # A writer can replace a file between inventory and packing,
                        # including between two parts of the same file.
                        if offset + length == records[name][0]:
                            if source.read(1) or hasher.hexdigest() != records[name][1]:
                                raise ValueError("File changed while sealing GCS recovery")
                            hasher = hashlib.sha256()
            if path.stat().st_size > 2 * shard_size:
                raise ValueError("Oversized sealed shard")
            digest = sha256_hex(path)
            key = prefix + digest + ".gz"
            if key in existing:
                if not store.client.matches(existing[key], path):
                    raise ValueError("Conflicting sealed shard")
            elif digest not in shards:
                store.client.upload(key, path)
            shards.append(digest)
        record = dict(identity=store.identity, step=step, marker=store.marker, files=records, shards=shards)
        path.write_text(json.dumps(record, sort_keys=True))
        if path.stat().st_size > _INDEX_BYTES:
            raise ValueError("Oversized sealed inventory")
        key = f"{store.recovery}sealed-{sha256_hex(path)}.json"
        seals = [k for k in existing if k.startswith(store.recovery + "sealed-")]
        if not seals:
            store.client.upload(key, path)
        elif seals != [key] or not store.client.matches(existing[key], path):
            raise FileExistsError("Conflicting sealed inventory")
    print(f"Verified sealed GCS snapshot at {step:,} steps in {len(shards)} shards", flush=True)
    return records


def restore(store, entries, seal, limit):
    """Fail closed on any damaged seal, even if an older periodic save exists."""
    if int(seal["size"]) > _INDEX_BYTES:
        raise ValueError("Oversized sealed inventory")
    by_name = {entry["name"]: entry for entry in entries}
    with TemporaryDirectory(dir=store.run.parent) as temp:
        path = Path(temp) / "part"
        store.client.download(seal, path)
        if seal["name"] != f"{store.recovery}sealed-{sha256_hex(path)}.json":
            raise ValueError("Damaged sealed inventory")
        record = json.loads(path.read_bytes())
        if record["identity"] != store.identity or record["marker"] != store.marker:
            raise RuntimeError("Recovery requires the original image, tree, seed and settings")
        step, records = record["step"], record["files"]
        if type(step) is not int or step < 0 or store.marker not in records:
            raise ValueError("Invalid sealed inventory")
        folder = Path(temp) / "run"
        shard_size = min(_SHARD_BYTES, limit // 2)
        parts = []
        for digest in record["shards"]:
            part = by_name.get(f"{store.recovery}parts/{digest}.gz")
            if not part or int(part["size"]) > 2 * shard_size or part.get("metadata", {}).get("sha256") != digest:
                raise ValueError("Missing or invalid sealed shard")
            parts.append(part)
        if any(type(size) is not int or size < 0 for size, _ in records.values()):
            raise ValueError("Invalid sealed file length")
        required = sum(size for size, _ in records.values()) + max((int(p["size"]) for p in parts), default=0)
        if required > shutil.disk_usage(store.run.parent).free:
            raise OSError("Insufficient disk space to restore sealed GCS recovery")
        for part, group in zip(parts, _groups(records, shard_size), strict=True):
            path.unlink()  # Free the inventory or the last part before staging its successor.
            store.client.download(part, path)
            with gzip.open(path, "rb") as stream:
                for name, offset, length in group:
                    target = folder / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("ab" if offset else "xb") as dest:
                        _copy(stream, dest, length)
                    if offset + length == records[name][0] and sha256_hex(target) != records[name][1]:
                        raise ValueError("Damaged sealed file")
                if stream.read(1):
                    raise ValueError("Unexpected bytes in sealed shard")
        folder.rename(store.run)
        return step, records
