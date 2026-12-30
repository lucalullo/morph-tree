"""MorphTree-owned native execution support;no learning rules are selected here."""

import json
import math
import re
import stat


MANIFEST_MAX_BYTES = 64 * 1024
NATIVE_PAYLOADS = {
    'win_amd64': 'bin/win_amd64/morphtree_kernels.dll',
    'linux_x86_64': 'bin/linux_x86_64/libmorphtree_kernels.so',
}
_SOURCES = {'src/histogram.c', 'src/traversal.c'}
_FIELDS = {'schema', 'ABI', 'platform', 'library', 'binary_sha256', 'sources',
           'floating_point', 'runtime_compilation', 'build_settings'}
_SHA256 = re.compile(r'[a-f0-9]{64}')


def _unique_pairs(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError('Duplicate native manifest key')
        value[key] = item
    return value


def _finite_float(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError('Nonfinite native manifest value')
    return parsed


def _check_depth(value):
    # Keep one iterator per ancestor to bound validation workspace.
    stack = [(iter((value,)), 0)]
    while stack:
        children, depth = stack[-1]
        for item in children:
            if depth > 16:
                raise ValueError('Native manifest nesting exceeds its limit')
            if isinstance(item, (dict, list)):
                stack.append((iter(item.values() if isinstance(item, dict) else item), depth + 1))
                break
        else:
            stack.pop()


def decode_manifest(raw, target_platform=None):
    """Validate the same native package metadata at review and runtime."""
    if type(raw) is not bytes or len(raw) > MANIFEST_MAX_BYTES:
        raise ValueError('Native manifest exceeds its byte limit')
    try:
        value = json.loads(raw, object_pairs_hook=_unique_pairs, parse_float=_finite_float,
                           parse_constant=_finite_float)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as error:
        raise ValueError('Malformed native manifest') from error
    _check_depth(value)
    if (type(value) is not dict or set(value) != _FIELDS or value['schema'] != 'MORPHTREE_NATIVE_ABI_1'
            or type(value['ABI']) is not int or value['ABI'] != 1
            or type(value['platform']) is not str or value['platform'] not in NATIVE_PAYLOADS
            or (target_platform is not None and value['platform'] != target_platform)
            or value['runtime_compilation'] is not False or type(value['build_settings']) is not dict
            or type(value['floating_point']) is not str or not value['floating_point']):
        raise ValueError('Native artifact capability mismatch')
    sources = value['sources']
    if (value['library'] != NATIVE_PAYLOADS[value['platform']] or type(sources) is not dict
            or set(sources) != _SOURCES
            or any(type(digest) is not str or _SHA256.fullmatch(digest) is None
                   for digest in (value['binary_sha256'], *sources.values()))):
        raise ValueError('Unexpected native artifact path or source contract')
    return value


def check_path(root, path):
    """Reject links and reparse points within the native source or package."""
    item = root
    for part in path.relative_to(root).parts:
        item = item / part
        info = item.lstat()
        if (stat.S_ISLNK(info.st_mode) or
                getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError('Native paths cannot be links or reparse points')
