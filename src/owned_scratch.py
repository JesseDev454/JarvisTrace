"""Process-instance ownership for private, disposable JarvisTrace files."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import stat
from tempfile import gettempdir
from threading import Lock
from uuid import uuid4

import psutil


KINDS = {'timeline', 'ffmpeg', 'worker', 'browser'}
ROOT_NAME = 'jarvistrace-scratch-v1'
OWNER_FILE = '.owner.json'
_AREAS = {}
_AREA_LOCK = Lock()


def _reparse(path):
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, 'st_file_attributes', 0) & 0x400)


def _root(root):
    path = Path(root) if root is not None else Path(gettempdir()).resolve() / ROOT_NAME
    if path.name != ROOT_NAME or not path.is_absolute():
        raise ValueError('Expected the dedicated JarvisTrace scratch directory')
    path.mkdir(exist_ok=True)
    if _reparse(path) or path.resolve() != path:
        raise ValueError('Scratch root cannot redirect to a different directory')
    return path


def identity(pid):
    return dict(pid=pid, started=psutil.Process(pid).create_time())


def _live(owner):
    try:
        proc = psutil.Process(owner['pid'])
        return proc.create_time() == owner['started'] and proc.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False
    except psutil.Error:
        return True


def read_owner(path):
    manifest = path / OWNER_FILE
    if _reparse(manifest) or manifest.stat().st_size > 4096:
        raise ValueError('Invalid scratch ownership file')
    owner = json.loads(manifest.read_text(encoding='utf8'))
    if (owner['kind'] not in KINDS or path.name != owner['kind'] + '-' + str(uuid_from(owner['instance']))
            or not _valid_identity(owner) or ('consumer' in owner and not _valid_identity(owner['consumer']))):
        raise ValueError('Invalid scratch ownership metadata')
    return owner


def uuid_from(value):
    from uuid import UUID
    return UUID(value)


def _valid_identity(owner):
    return type(owner['pid']) is int and owner['pid'] > 0 and type(owner['started']) is float and owner['started'] > 0


def write_owner(path, owner):
    pending = path / ('.owner-' + uuid4().hex)
    with pending.open('x', encoding='utf8') as output:
        json.dump(owner, output)
        output.flush()
        os.fsync(output.fileno())
    pending.replace(path / OWNER_FILE)


@contextmanager
def _recovery_lock(root):
    lock_path = root / '.recovery.lock'
    if lock_path.exists() and _reparse(lock_path):
        raise ValueError('Scratch lock cannot redirect')
    with lock_path.open('a+b') as lock:
        lock.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def allocate(kind, *, root=None):
    if kind not in KINDS:
        raise ValueError('Unsupported scratch owner')
    root = _root(root)
    instance = str(uuid4())
    path = root / (kind + '-' + instance)
    with _recovery_lock(root):
        path.mkdir(mode=0o700)
        write_owner(path, dict(kind=kind, instance=instance, **identity(os.getpid())))
    return path


def bind_consumer(path, pid):
    with _recovery_lock(path.parent):
        owner = read_owner(path)
        if not _live(owner) or owner['pid'] != os.getpid():
            raise ValueError('Only the owning process can bind a consumer')
        owner['consumer'] = identity(pid)
        write_owner(path, owner)


def process_area(kind):
    key = (os.getpid(), kind, gettempdir())
    with _AREA_LOCK:
        if key not in _AREAS:
            _AREAS[key] = allocate(kind)
        return _AREAS[key]


def _referenced(path):
    marker = os.path.normcase(str(path))
    for proc in psutil.process_iter(['cmdline']):
        if any(marker in os.path.normcase(argument) for argument in (proc.info['cmdline'] or ())):
            return True
    return False


def _inventory(path):
    files = []
    for parent, dirs, children in os.walk(path, followlinks=False, onerror=lambda error: (_ for _ in ()).throw(error)):
        for name in dirs + children:
            member = Path(parent) / name
            if _reparse(member) or not member.resolve(strict=True).is_relative_to(path):
                raise ValueError('Scratch owner contains a redirected path')
            if name in children and member != path / OWNER_FILE:
                files.append(member)
    return files


def reconcile(*, root=None, released=None):
    """Only reclaim marked, dead owners. The caller may release one of its own areas."""
    root = _root(root)
    result = dict(owners=0, files=0, bytes=0, deferred=0)
    with _recovery_lock(root):
        for path in root.iterdir():
            try:
                if not path.name.startswith(tuple(kind + '-' for kind in KINDS)) or not path.is_dir():
                    continue
                if _reparse(path) or path.resolve(strict=True).parent != root:
                    continue
                owner = read_owner(path)
                caller_release = path == released and identity(os.getpid()) == {k:owner[k] for k in ('pid','started')}
                if ((_live(owner) and not caller_release) or ('consumer' in owner and _live(owner['consumer']))
                        or _referenced(path)):
                    continue
                files = _inventory(path)
                size = sum(file.stat().st_size for file in files)
                for member in path.iterdir():
                    if member.name == OWNER_FILE:
                        continue
                    if member.is_dir():
                        shutil.rmtree(member)
                    else:
                        member.unlink()
                (path / OWNER_FILE).unlink()
                path.rmdir()
                result['owners'] += 1
                result['files'] += len(files)
                result['bytes'] += size
            except (OSError, KeyError, TypeError, ValueError, psutil.Error):
                result['deferred'] += 1
    return result
