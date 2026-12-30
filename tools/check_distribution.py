"""Verify distribution payloads against the reviewed source inventory."""
import argparse
import base64
import csv
import email.policy
import hashlib
import io
import json
import os
import re
import stat
import tarfile
import tomllib
import zipfile
from collections import Counter
from configparser import ConfigParser
from email.parser import BytesParser
from pathlib import Path, PurePosixPath
ROOT=Path(__file__).resolve().parents[1]
PACKAGE_PREFIX = "python/morphtree/"
RUNTIME_MANIFEST = "_experimental/manifest.json"
NATIVE_MANIFEST = "_native/manifest.json"
NATIVE_CONTRACT = PACKAGE_PREFIX + "_native/__init__.py"
PRIVATE_PATH_NAMES = frozenset({"agents.md", "private_codex", ".agents", ".codex"})

WINDOWS_RESERVED_NAMES = frozenset({
    "CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$",
    *(f"{device}{digit}" for device in ("COM", "LPT") for digit in "123456789¹²³"),
})
WINDOWS_RESERVED_CHARACTERS = frozenset('<>"|?*')
ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def digest(content):
    return hashlib.sha256(content).hexdigest()


def digest_stream(stream, buffer):
    checksum = hashlib.sha256()
    view = memoryview(buffer)
    while count := stream.readinto(buffer):
        checksum.update(view[:count])
    return checksum.hexdigest()


def portable_name(name):
    path = PurePosixPath(name)
    if str(path) != name or not path.parts or path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
        raise ValueError(f"Nonportable archive member: {name}")
    if any(part.casefold().rstrip(" .") in PRIVATE_PATH_NAMES for part in path.parts):
        raise ValueError(f"Private material in distribution: {name}")
    for part in path.parts:
        stem = part.partition(".")[0].rstrip(" ").upper()
        if (part.endswith((" ", ".")) or stem in WINDOWS_RESERVED_NAMES
                or any(ord(char) < 32 or char in WINDOWS_RESERVED_CHARACTERS for char in part)):
            raise ValueError(f"Nonportable archive member: {name}")
    return name.casefold()


def validate_portable_inventory(file_names):
    seen = {}
    for name in sorted(file_names):
        portable_name(name)
        path = PurePosixPath(name)
        for part in (path, *path.parents):
            if not part.parts:
                continue
            spelling = part.as_posix()
            entry = (spelling, part == path)
            if seen.setdefault(spelling.translate(ASCII_LOWER), entry) != entry:
                raise ValueError(f"Archive path has a case or file/directory collision: {spelling}")
    if os.name == "nt" and any(not spelling.isascii() for spelling, _ in seen.values()):
        validate_windows_inventory(seen.values())


def validate_windows_inventory(entries):
    import ctypes
    from ctypes import wintypes
    from functools import cmp_to_key
    from itertools import pairwise

    ordinal = ctypes.WinDLL("kernel32", use_last_error=True).CompareStringOrdinal
    ordinal.argtypes = (wintypes.LPCWSTR, ctypes.c_int, wintypes.LPCWSTR, ctypes.c_int, wintypes.BOOL)
    ordinal.restype = ctypes.c_int

    def compare(first, second):
        order = ordinal(first[0], -1, second[0], -1, True)
        if not order:
            raise ctypes.WinError(ctypes.get_last_error())
        return order - 2

    # Full Unicode folding would merge distinct Win32 paths such as Straße and Strasse.
    for first, second in pairwise(sorted(entries, key=cmp_to_key(compare))):
        if compare(first, second) == 0:
            raise ValueError(f"Archive path has a case or file/directory collision: {second[0]}")


def normalized(data):return data.replace(b'\r\n',b'\n')

def validate_description_contract(contract, readme):
    raw_sha = hashlib.sha256(readme).hexdigest()
    if contract.get('README_sha256') != raw_sha:
        raise ValueError('Packaged README approval differs')
    description_sha = hashlib.sha256(normalized(readme)).hexdigest()
    if contract.get('normalized_description_sha256') != description_sha:
        raise ValueError('Packaged normalized description approval differs')


def specifier_clauses(value):
    return tuple(sorted(clause.strip() for clause in value.split(",")))


def dependency_key(value):
    # Hatch may reorder the version clauses of an unconditional requirement.
    # Preserve the text of markers, extras and URLs instead of interpreting them.
    match = re.fullmatch(r"([a-zA-Z0-9][a-zA-Z0-9._-]*)(?:\s*([<>=!~].*))?", value.strip())
    if match is None or any(character in value for character in (";", "@", "[", "]")):
        return value.strip()
    name = re.sub(r"[-_.]+", "-", match[1]).lower()
    return name, specifier_clauses(match[2]) if match[2] else ()


def validate_distribution_requirements(metadata, project):
    fields = {"requires-python", "requires-dist", "provides-extra", "license-expression", "license-file"}
    if fields.intersection(value.strip().lower() for value in metadata.get_all("Dynamic", [])):
        raise ValueError("Reviewed distribution requirements must be static")
    if project.get("optional-dependencies"):
        raise ValueError("Optional dependencies need a reviewed metadata contract")
    if metadata.get_all("Provides-Extra") is not None:
        raise ValueError("Provides-Extra differs from the reviewed project")
    expected_python = project.get("requires-python")
    expected_clauses = [] if expected_python is None else [specifier_clauses(expected_python)]
    if [specifier_clauses(value) for value in metadata.get_all("Requires-Python", [])] != expected_clauses:
        raise ValueError("Requires-Python differs from the reviewed project")
    if Counter(map(dependency_key, metadata.get_all("Requires-Dist", []))) != Counter(
            map(dependency_key, project.get("dependencies", []))):
        raise ValueError("Requires-Dist differs from the reviewed project")
    license_expression = project.get("license")
    expected_license = [] if license_expression is None else [license_expression]
    if (metadata.get_all("License-Expression", []) != expected_license
            or metadata.get_all("License") is not None):
        raise ValueError("License metadata differs from the reviewed project")
    if metadata.get_all("License-File", []) != ["LICENSE"]:
        raise ValueError("License-File must identify the reviewed LICENSE exactly once")


def validate_metadata(raw, readme, project):
    metadata = BytesParser(policy=email.policy.compat32).parsebytes(raw)
    if metadata.get_all("Name") != [project["name"]] or metadata.get_all("Version") != [project["version"]]:
        raise ValueError("Distribution name/version mismatch")
    content_type = metadata.get("Description-Content-Type", "")
    if content_type.split(";", 1)[0].strip().lower() != "text/markdown":
        raise ValueError("Markdown description required")
    body = metadata.get_payload(decode=True)
    if body is None or normalized(body) != normalized(readme):
        raise ValueError("Description differs from approved README.md")
    validate_distribution_requirements(metadata, project)
    return dict(version=project["version"], description_sha256=digest(normalized(body)), content_type=content_type)

def validate_record(archive, files, record):
    seen = set()
    with io.TextIOWrapper(archive.open(record), encoding="utf-8", newline="") as stream:
        for name, checksum, size in csv.reader(stream, strict=True):
            if name in seen or name not in files:
                raise ValueError("Unexpected or duplicate wheel RECORD entry")
            seen.add(name)
            if name == record:
                if checksum or size:
                    raise ValueError("The wheel RECORD must omit its own digest and size")
                continue
            expected = base64.urlsafe_b64encode(bytes.fromhex(files[name])).decode("ascii").rstrip("=")
            if checksum != f"sha256={expected}" or size != str(archive.getinfo(name).file_size):
                raise ValueError(f"Wheel RECORD does not match {name}")
    if seen != files.keys():
        raise ValueError("Wheel RECORD does not cover every file")


def reviewed_native_contract(source):
    # Only the reviewed, local standard-library contract is executable.
    path = ROOT / NATIVE_CONTRACT
    raw = path.read_bytes()
    if digest(raw) != source[NATIVE_CONTRACT]:
        raise ValueError("Reviewed native manifest contract differs")
    module = {}
    exec(compile(raw, str(path), 'exec'), module)
    return module


def validate_wheel_payload(archive, path, source, project):
    version = project["version"]
    prefix = f"morphtree-{version}-py3-none-"
    if not path.name.startswith(prefix):
        raise ValueError("Unexpected wheel filename")
    tags = path.name.removeprefix(prefix).removesuffix(".whl").split(".")
    if tags == ["win_amd64"]:
        platform = "win_amd64"
    elif all(tag == "linux_x86_64" or tag.startswith("manylinux") and tag.endswith("_x86_64") for tag in tags):
        platform = "linux_x86_64"
    else:
        raise ValueError("Unexpected wheel platform")
    contract = reviewed_native_contract(source)
    binary = contract['NATIVE_PAYLOADS'][platform]
    original = {name.removeprefix(PACKAGE_PREFIX): checksum
                for name, checksum in source.items() if name.startswith(PACKAGE_PREFIX)}
    info = f"morphtree-{version}.dist-info"
    record = info + "/RECORD"
    license_path = info + "/licenses/LICENSE"
    metadata = {info + "/" + name for name in ("METADATA", "WHEEL", "entry_points.txt")} | {record, license_path}
    expected_names = {"morphtree/" + name for name in original.keys() | {"_native/" + binary}} | metadata
    validate_portable_inventory(expected_names)
    expected_directories = {str(parent) for name in expected_names
                            for parent in PurePosixPath(name).parents if parent.parts}
    names = set()
    regular = set()
    for member in archive.infolist():
        filename = member.filename.removesuffix("/") if member.is_dir() else member.filename
        name = portable_name(filename)
        if name in names:
            raise ValueError("Wheel member names must be unique")
        names.add(name)
        mode = stat.S_IFMT(member.external_attr >> 16)
        if member.is_dir():
            if filename not in expected_directories or member.file_size or mode not in (0, stat.S_IFDIR):
                raise ValueError("Unexpected wheel directory")
        elif mode not in (0, stat.S_IFREG):
            raise ValueError("Wheel payload must use regular files")
        else:
            regular.add(filename)
    if regular != expected_names:
        raise ValueError("Wheel membership differs from reviewed source and build metadata")
    files = {}
    buffer = bytearray(64 * 1024)
    for name in expected_names:
        with archive.open(name) as stream:
            files[name] = digest_stream(stream, buffer)
    validate_record(archive, files, record)
    if files[license_path] != source["LICENSE"]:
        raise ValueError("Wheel license differs from the reviewed source")
    package_files = {name.removeprefix("morphtree/"): checksum
                     for name, checksum in files.items() if name.startswith("morphtree/")}
    for name in original.keys() - {RUNTIME_MANIFEST, NATIVE_MANIFEST}:
        if package_files[name] != original[name]:
            raise ValueError(f"Wheel source bytes differ for {name}")
    runtime = json.loads(archive.read("morphtree/" + RUNTIME_MANIFEST))
    reviewed = (ROOT / PACKAGE_PREFIX / RUNTIME_MANIFEST).read_bytes()
    mutable = {"version", "backend", "files"}  # The build hook regenerates these fields.
    if (digest(reviewed) != original[RUNTIME_MANIFEST]
            or {k: v for k, v in runtime.items() if k not in mutable}
            != {k: v for k, v in json.loads(reviewed).items() if k not in mutable}
            or runtime.get("version") != version or runtime.get("backend") != "automatic-native"
            or runtime.get("files") != {k: v for k, v in package_files.items() if k != RUNTIME_MANIFEST}):
        raise ValueError("Wheel runtime manifest differs from the reviewed build contract")
    manifest_name = "morphtree/" + NATIVE_MANIFEST
    if archive.getinfo(manifest_name).file_size > contract['MANIFEST_MAX_BYTES']:
        raise ValueError("Wheel native manifest exceeds its byte limit")
    native = contract['decode_manifest'](archive.read(manifest_name), platform)
    expected_sources = {name.removeprefix("_native/"): original[name]
                        for name in ("_native/src/histogram.c", "_native/src/traversal.c")}
    if native["binary_sha256"] != package_files["_native/" + binary] or native["sources"] != expected_sources:
        raise ValueError("Wheel native payload disagrees with its source and ABI manifest")
    wheel = BytesParser().parsebytes(archive.read(info + "/WHEEL"))
    if (wheel.get("Root-Is-Purelib") != "false"
            or sorted(wheel.get_all("Tag", [])) != sorted("py3-none-" + tag for tag in tags)):
        raise ValueError("Wheel metadata tags disagree with its filename")
    scripts = ConfigParser(interpolation=None)
    scripts.optionxform = str
    scripts.read_string(archive.read(info + "/entry_points.txt").decode("utf-8"))
    if scripts.defaults() or scripts.sections() != ["console_scripts"] or dict(scripts["console_scripts"]) != project["scripts"]:
        raise ValueError("Wheel console scripts differ from the reviewed project")
    return archive.read(info + "/METADATA"), runtime["public_description"]


def validate_sdist_payload(archive, prefix, source, manifest):
    expected = {prefix + name: checksum for name, checksum in source.items()}
    expected[prefix + "SOURCE_MANIFEST.json"] = digest(manifest)
    validate_portable_inventory(expected.keys() | {prefix + "PKG-INFO"})
    entries = set()
    seen = set()
    metadata = None
    description = None
    buffer = bytearray(64 * 1024)
    runtime_manifest = prefix + PACKAGE_PREFIX + RUNTIME_MANIFEST
    for member in archive:
        name = portable_name(member.name)
        if name in seen or not member.isfile():
            raise ValueError("Source archive members must be unique regular files")
        seen.add(name)
        if member.name not in expected and member.name != prefix + "PKG-INFO":
            raise ValueError(f"Unexpected source archive member: {member.name}")
        with archive.extractfile(member) as stream:
            if member.name == prefix + "PKG-INFO":
                metadata = stream.read()
                continue
            if member.name == runtime_manifest:
                content = stream.read()
                checksum = digest(content)
            else:
                checksum = digest_stream(stream, buffer)
        if checksum != expected[member.name]:
            raise ValueError(f"Source archive bytes differ for {member.name}")
        entries.add(member.name)
        if member.name == runtime_manifest:
            description = json.loads(content)["public_description"]
    if entries != expected.keys() or metadata is None or description is None:
        raise ValueError("Source archive is missing reviewed files or metadata")
    return metadata, description


def check_artifact(path):
    project=tomllib.loads((ROOT/'pyproject.toml').read_text('utf8'))['project']
    if project['readme']!={'file':'README.md','content-type':'text/markdown'}:raise ValueError('README.md must be the sole description source')
    if (ROOT/'README_PYPI.md').exists():raise ValueError('Obsolete duplicate README_PYPI.md present')
    raw = (ROOT / "README.md").read_bytes()
    source_manifest = (ROOT / "SOURCE_MANIFEST.json").read_bytes()
    source = json.loads(source_manifest)["files"]
    readme_digest = digest(raw)
    if source["README.md"] != readme_digest:
        raise ValueError("README source hash mismatch")
    wheel = path.name.endswith('.whl')
    if not wheel and not path.name.endswith('.tar.gz'):
        raise ValueError('Expected wheel or sdist')
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError('Distribution artifact must be a regular file')
        if wheel:
            with zipfile.ZipFile(stream) as archive:
                meta, contract = validate_wheel_payload(archive, path, source, project)
        else:
            with tarfile.open(fileobj=stream, mode='r:gz') as archive:
                meta, contract = validate_sdist_payload(archive, f"morphtree-{project['version']}/", source, source_manifest)
        validate_description_contract(contract, raw)
        result = validate_metadata(meta, raw, project)
        # Hash the same open file whose members were reviewed.
        stream.seek(0)
        artifact_sha256 = digest_stream(stream, bytearray(64 * 1024))
        after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError('Distribution artifact changed during validation')
    result.update(status='PASS_APPROVED_README_DESCRIPTION',artifact=path.name,
                  artifact_sha256=artifact_sha256, README_sha256=readme_digest)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('artifacts',nargs='+',type=Path);a=p.parse_args();items=[]
    for item in a.artifacts:items.extend(sorted(item.glob('*.whl'))+sorted(item.glob('*.tar.gz')) if item.is_dir() else [item])
    if not items:raise ValueError('No artifacts supplied')
    for item in items:print(json.dumps(check_artifact(item),sort_keys=True))
if __name__=='__main__':main()
