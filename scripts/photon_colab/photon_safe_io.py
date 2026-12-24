#!/usr/bin/env python3
from __future__ import annotations

import errno
import json
import os
from pathlib import Path
import stat
import sys
import uuid

type JsonScalar = str | int | float | bool | None
type JsonValue = JsonScalar | list[JsonValue] | dict[str, JsonValue]

_DARWIN_ROOT_ALIASES: frozenset[str] = frozenset({"var", "tmp", "etc"})


def _validate_output_path(path: Path) -> tuple[list[str], str]:
    raw = str(path)
    if not raw or "\x00" in raw:
        raise ValueError(f"Invalid output path: {path!r}")
    if not path.is_absolute():
        path = Path.cwd() / path
    parts = [p for p in path.parts if p != "/"]
    if not parts:
        raise ValueError(f"Output path must name a file: {path!r}")
    for part in parts:
        if part in ("", ".", ".."):
            raise ValueError(f"Refusing relative traversal component {part!r} in {path!r}")
    return parts[:-1], parts[-1]


def _open_dir_nofollow(name: str, *, dir_fd: int) -> int:
    return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dir_fd)


def _open_root_step(cur_fd: int, part: str) -> tuple[int, bool]:
    if sys.platform == "darwin" and part in _DARWIN_ROOT_ALIASES:
        try:
            target = os.readlink(part, dir_fd=cur_fd)
        except OSError:
            target = ""
        if target == f"private/{part}":
            private_fd = _open_dir_nofollow("private", dir_fd=cur_fd)
            try:
                next_fd = _open_dir_nofollow(part, dir_fd=private_fd)
            finally:
                os.close(private_fd)
            return next_fd, True
    return _open_dir_nofollow(part, dir_fd=cur_fd), False


def _validate_existing_and_create_tail(parent_parts: list[str], original: Path) -> int:
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    cur_fd = os.open("/", dir_flags)
    missing_idx: int | None = None
    try:
        for idx, part in enumerate(parent_parts):
            try:
                if idx == 0:
                    next_fd, _ = _open_root_step(cur_fd, part)
                else:
                    next_fd = _open_dir_nofollow(part, dir_fd=cur_fd)
            except FileNotFoundError:
                missing_idx = idx
                break
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise ValueError(
                        f"Refusing symlink or non-directory component {part!r} in {original}"
                    ) from exc
                raise
            os.close(cur_fd)
            cur_fd = next_fd

        if missing_idx is not None:
            for part in parent_parts[missing_idx:]:
                try:
                    os.mkdir(part, 0o755, dir_fd=cur_fd)
                except FileExistsError:
                    pass
                try:
                    next_fd = _open_dir_nofollow(part, dir_fd=cur_fd)
                except OSError as exc:
                    if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                        raise ValueError(
                            f"Refusing symlink or non-directory component {part!r} in {original}"
                        ) from exc
                    raise
                os.close(cur_fd)
                cur_fd = next_fd
        return cur_fd
    except Exception:
        os.close(cur_fd)
        raise


def safe_atomic_write_json(
    path: Path,
    payload: object,
    *,
    sort_keys: bool = False,
) -> Path:
    parent_parts, filename = _validate_output_path(path)
    encoded = (json.dumps(payload, indent=2, sort_keys=sort_keys, allow_nan=False) + "\n").encode(
        "utf-8"
    )
    dir_fd = _validate_existing_and_create_tail(parent_parts, path)
    tmp_name = f".{filename}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    created_tmp = False
    try:
        try:
            st = os.lstat(filename, dir_fd=dir_fd)
        except FileNotFoundError:
            st = None
        if st is not None and not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Refusing non-regular or symlink output target: {path}")

        file_mode = 0o600 if st is None else (stat.S_IMODE(st.st_mode) & 0o666)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        tmp_fd = os.open(tmp_name, flags, file_mode, dir_fd=dir_fd)
        created_tmp = True
        try:
            os.fchmod(tmp_fd, file_mode)
        except Exception:
            os.close(tmp_fd)
            raise
        with os.fdopen(tmp_fd, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, filename, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        created_tmp = False
        return path
    finally:
        if created_tmp:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
        os.close(dir_fd)
