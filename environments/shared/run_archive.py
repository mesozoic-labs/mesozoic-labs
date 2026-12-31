"""Bounded ZIP transport of sealed training evidence for Batch, Colab and the Hub."""

import shutil
import stat
import zlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile, ZipInfo

from .run_layout import RunLayout


def write_run_archive(run: Path, output_dir: Path, manifest: dict, *, max_bytes: int) -> Path:
    """Store exactly a verified manifest and its files, without replacing a prior export."""
    paths = [run / entry["path"] for entry in manifest["files"]]
    paths.append(RunLayout(run).manifest_path)
    if any(path.resolve() != path for path in paths):
        raise ValueError("Cannot export linked files")
    if sum(path.stat().st_size for path in paths) > max_bytes:
        raise ValueError("Run export exceeds the archive size limit")

    output_dir.mkdir(exist_ok=True, parents=True)
    output = output_dir / f"{run.name}.zip"
    with output.open("xb") as stream:
        try:
            with ZipFile(stream, "w", strict_timestamps=False) as archive:
                for path in paths:
                    # A re-download of the same GCS generation has a new mtime.
                    # Keep identical evidence byte-identical across machines.
                    info = ZipInfo(path.relative_to(run).as_posix())
                    info.create_system = 3
                    info.external_attr = (stat.S_IFREG | 0o644) << 16
                    info.file_size = path.stat().st_size
                    with path.open("rb") as source, archive.open(info, "w") as target:
                        shutil.copyfileobj(source, target)
            if stream.tell() > max_bytes:
                raise ValueError("Run export exceeds the archive size limit")
        except BaseException:
            output.unlink(missing_ok=True)
            raise
    return output


def relative_path(name: str) -> Path:
    relative = Path(name)
    if (
        not relative.parts
        or relative.is_absolute()
        or name != relative.as_posix()
        or ".." in relative.parts
        or "\\" in name
        or ":" in name
        or "\0" in name
    ):
        raise ValueError("Invalid training archive member path")
    return relative


def unpack_run(path, run, *, max_bytes, stored_only=False, include=None):
    """Sealed exports are stored verbatim. Batch archives may also use deflate."""
    if path.stat().st_size > max_bytes:
        raise ValueError("Training archive exceeds the size limit")
    allowed = (ZIP_STORED,) if stored_only else (ZIP_STORED, ZIP_DEFLATED)
    try:
        with ZipFile(path) as archive:
            names = set()
            remaining = max_bytes
            for item in archive.infolist():
                name = item.filename
                relative = relative_path(name)
                remaining -= item.file_size
                if (
                    name != item.orig_filename
                    or name in names
                    or not stat.S_ISREG(item.external_attr >> 16)
                    or item.compress_type not in allowed
                    or (item.compress_type == ZIP_STORED and item.file_size != item.compress_size)
                    or item.flag_bits & 1
                    or remaining < 0
                ):
                    raise ValueError("Invalid training archive member")
                names.add(name)
                if include is not None and not include(relative):
                    continue
                dest = run / relative
                dest.parent.mkdir(exist_ok=True, parents=True)
                with archive.open(item) as source, dest.open("xb") as output:
                    shutil.copyfileobj(source, output)
    except (BadZipFile, zlib.error, EOFError, NotImplementedError, FileExistsError, NotADirectoryError) as exc:
        raise ValueError("Invalid training archive") from exc
    return names, archive.comment
