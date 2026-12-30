"""Load only the installed package's hash-bound library;never compile at import."""
import ctypes
import hashlib
import os
import platform
import stat
import struct
import sys
import threading
from pathlib import Path
from . import MANIFEST_MAX_BYTES, check_path, decode_manifest
from .runtime import Runtime, require_gil
_LOCK=threading.RLock();_RUNTIME=None;_INFO=None
def platform_key():
    if struct.calcsize('P')!=8 or platform.machine().lower() not in ('amd64','x86_64'):raise ImportError('This native build requires64bit x86_64')
    if sys.platform=='win32':return 'win_amd64'
    if sys.platform.startswith('linux'):return 'linux_x86_64'
    raise ImportError('No qualified native artifact for this operating system')
def _asset_digest(root, path):
    check_path(root, path)
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ImportError('Native assets must be regular files')
    extra_flags = getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_NOFOLLOW', 0)
    with open(path, 'rb', opener=lambda name, flags: os.open(name, flags | extra_flags)) as handle:
        before = os.fstat(handle.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ImportError('Native asset descriptor must be a regular file')
        digest = hashlib.sha256()
        remaining = before.st_size
        while remaining:
            block = handle.read(min(remaining, 256 * 1024))
            if not block:
                raise ImportError('Native asset changed while checking integrity')
            digest.update(block)
            remaining -= len(block)
        after = os.fstat(handle.fileno())
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ImportError('Native asset changed while checking integrity')
    return digest.hexdigest()


def artifact():
    from ..persistence import read_regular_bytes

    root = Path(__file__).resolve().parent
    manifest = root / 'manifest.json'
    try:
        check_path(root, manifest)
        value = decode_manifest(read_regular_bytes(manifest, MANIFEST_MAX_BYTES), platform_key())
    except FileNotFoundError as error:
        raise ImportError('Native artifact manifest is missing from the installed package') from error
    except (OSError, ValueError) as error:
        raise ImportError('Invalid native artifact manifest') from error
    binary = root / value['library']
    try:
        if _asset_digest(root, binary) != value['binary_sha256']:
            raise ImportError('Native binary integrity failure')
    except (OSError, ValueError) as error:
        raise ImportError('Native binary integrity failure') from error
    try:
        for name, digest in value['sources'].items():
            if _asset_digest(root, root / name) != digest:
                raise ImportError('Native source integrity failure')
    except (OSError, ValueError) as error:
        raise ImportError('Native source integrity failure') from error
    return binary, value
def get_runtime():
    global _RUNTIME,_INFO
    require_gil()
    with _LOCK:
        if _RUNTIME is None:
            p,v=artifact()
            # Retain GIL;Windows lookup uses the verified DLL directory and
            # standard loader directories,never the current working directory.
            library=ctypes.PyDLL(str(p),winmode=0x1100) if sys.platform=='win32' else ctypes.PyDLL(str(p),mode=ctypes.RTLD_LOCAL)
            _RUNTIME=Runtime(library);_INFO=v
        return _RUNTIME
def runtime_info():
    get_runtime()
    return dict(platform=_INFO['platform'],binary_sha256=_INFO['binary_sha256'],ABI=_INFO['ABI'],runtime_compilation=False,cache=_RUNTIME.trees.report())
