"""Freeze the sources of a tree and what a run brings along into one archive, without sharing a staging tree."""
import io
import os
import re
import stat
import tarfile
from hashlib import sha256
from pathlib import Path


_ROOTS = ('rapidtt', 'config', 'tests')
_LIBRARY = 'librapidtt.so'
_NAME = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.-]*')


def _stamp(path):
    try:
        s = path.lstat()
    except FileNotFoundError:
        return None
    return stat.S_IFMT(s.st_mode), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _inventory(tree, extras, more):
    """The files of the archive by name, and what they and their directories looked like."""
    files, stamps = {}, {}

    def kind(path):
        stamp = stamps[path] = _stamp(path)
        return stamp and stamp[0]

    def walk(folder):
        for p in folder.iterdir():
            if not _NAME.fullmatch(p.name):
                raise ValueError(f'unsafe source name: {p}')
            if p.name == '__pycache__' and stat.S_ISDIR(p.lstat().st_mode):
                continue
            mode = kind(p)
            if mode == stat.S_IFDIR:
                walk(p)
            elif mode == stat.S_IFREG and not re.search(r'\.so(?:\.|$)|\.(a|dll|dylib)$', p.name):
                files[p.relative_to(tree).as_posix()] = p
            else:
                raise ValueError(f'unsupported source: {p}')

    for p in extras:
        if p.name in files or not _NAME.fullmatch(p.name) or p.name != _LIBRARY and p.suffix != '.in':
            raise ValueError(f'unsafe or duplicate extra: {p}')
        if kind(p) != stat.S_IFREG:
            raise ValueError(f'not a regular file: {p}')
        files[p.name] = p
    for name in (*_ROOTS, *more):
        if kind(tree/name) != stat.S_IFDIR:
            raise ValueError(f'expected source directory: {tree/name}')
        walk(tree/name)
    if 'rapidtt/__init__.py' not in files:
        raise ValueError(f'missing rapidtt package: {tree}')
    return files, stamps


def _read(path, stamp):
    # A replacement symlink or FIFO must not redirect or block this read.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as f:
        s = os.fstat(fd)
        if (s.st_dev, s.st_ino) != stamp[1:3] or not stat.S_ISREG(s.st_mode):
            raise ValueError(f'input replaced during snapshot: {path}')
        return f.read()


def freeze(dest: Path, tree: Path, extras=(), more=(), changed={}) -> str:
    """Write source.tar and candidate.sha256 in a fresh job directory; return the manifest digest. more: directories of the
    tree beside those of the engine. changed: other contents for files of the tree, by name, and files that it lacks."""
    if dest.is_symlink() or not dest.is_dir():
        raise ValueError(f'expected job directory: {dest}')
    paths, stamps = _inventory(tree, extras, more)
    files = {name: changed.get(name) or _read(path, stamps[path]) for name, path in paths.items()} | changed
    manifest = ''.join(f'{sha256(files[n]).hexdigest()}  {n}\n' for n in sorted(files)).encode()
    files['candidate.sha256'] = manifest
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode='w') as tar:
        for name in sorted(files):
            entry = tarfile.TarInfo(name)
            entry.size = len(files[name])
            tar.addfile(entry, io.BytesIO(files[name]))
    for path, before in stamps.items():
        if _stamp(path) != before:
            raise ValueError(f'input changed during snapshot: {path}')
    with (dest / 'source.tar').open('xb') as out:
        out.write(archive.getbuffer())
    with (dest / 'candidate.sha256').open('xb') as out:
        out.write(manifest)
    return sha256(manifest).hexdigest()
