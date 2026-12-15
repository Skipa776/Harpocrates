"""Build the offline release artefacts for the text model: the model archive, manifest, checksums and notes.

Usage: python scripts/build_release.py --model-dir DIR --wheel WHEEL [--wheel OTHER ...] --out OUT
"""

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
import zlib
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cli"))

from Harpocrates import __version__  # noqa: E402
from Harpocrates import identity  # noqa: E402
from Harpocrates.ml import text_store  # noqa: E402

LICENSE_SRC = ROOT / "docs" / "model" / "LICENSE-APACHE-2.0.txt"
NOTICE_SRC = ROOT / "docs" / "model" / "NOTICE-text-model.txt"
LICENSE_NAME = "LICENSE-APACHE-2.0.txt"
NOTICE_NAME = "NOTICE.txt"
ZIP_TIME = (1980, 1, 1, 0, 0, 0)
CHILD_CODE = (
    "import json, os, sys\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "import Harpocrates\n"
    "from Harpocrates import identity\n"
    "folder = os.path.abspath(sys.argv[1]) + os.sep\n"
    "assert os.path.abspath(Harpocrates.__file__).startswith(folder), 'Harpocrates is not the unpacked wheel'\n"
    "print(json.dumps(dict(identity.detector_identity(), package_version=Harpocrates.__version__)))\n"
)
IDENTITY_KEYS = ("identity", "manifest", "rules", "code")


class ReleaseError(Exception):
    """
    Description: A release input that cannot be used; the message names the file or field, never a value.
    Parameters:
        message: the reason, safe to print.
    Output: An exception carrying that message.
    """


def _sha256(data: bytes) -> str:
    """
    Description: The SHA-256 hex digest of some bytes.
    Parameters:
        data: the bytes to hash.
    Output: A 64-character lowercase hex string.
    """
    return hashlib.sha256(data).hexdigest()


def _zip_bytes(members) -> bytes:
    """
    Description: Pack members into a reproducible zip: fixed order, 1980-01-01 times, mode 0644, deflate level 6.
    Parameters:
        members: (name, data) pairs, written in the order given.
    Output: The archive's bytes; the same input always gives the same bytes.
    """
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in members:
            info = zipfile.ZipInfo(name, date_time=ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = (0o100644) << 16
            archive.writestr(info, data, compresslevel=6)
    return buffer.getvalue()


def _check_model(model_dir: Path) -> tuple[dict, float]:
    """
    Description: Read the three model files once, check their SHA-256 against the manifest and the config's pinned
        digest and threshold, all from the bytes read.
    Parameters:
        model_dir: the folder holding the three model files.
    Output: (files, threshold): the bytes of each model file by name, and the threshold both gate and commit carry.
        Raises ReleaseError naming the failed check.
    """
    files = {name: (model_dir / name).read_bytes() for name in text_store.NAMES}
    expected = text_store.expected()
    for name in text_store.NAMES:
        if _sha256(files[name]) != expected[name]:
            raise ReleaseError(f"{name} does not match the manifest in the model folder")
    config = json.loads(files[text_store.CONFIG].decode("utf-8"))
    if config.get("model_sha256") != expected[text_store.MODEL]:
        raise ReleaseError("model_sha256 in the config does not match the manifest")
    thresholds = config.get("thresholds") or {}
    gate, commit = thresholds.get("gate"), thresholds.get("commit")
    numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (gate, commit))
    if not numbers or gate != commit:
        raise ReleaseError("thresholds gate and commit do not hold the same number")
    return files, gate


def _scan_wheel(wheels) -> Path:
    """
    Description: Pick the one harpo_scan-* wheel whose detector identity the release carries.
    Parameters:
        wheels: the wheel paths given on the command line.
    Output: The harpo_scan-* wheel path. Raises ReleaseError unless exactly one such wheel is given.
    """
    scan = [Path(w) for w in wheels if Path(w).name.startswith("harpo_scan-")]
    if len(scan) != 1:
        raise ReleaseError(f"exactly one harpo_scan-* wheel must be given, found {len(scan)}")
    return scan[0]


def _unpack(wheel: Path, folder: Path) -> None:
    """
    Description: Unpack a wheel into a folder, refusing any member whose path is absolute or holds "..".
    Parameters:
        wheel: the wheel file.
        folder: an empty folder to unpack into.
    Output: None. Raises ReleaseError for an unreadable wheel or an unsafe member path.
    """
    try:
        with zipfile.ZipFile(wheel) as archive:
            for info in archive.infolist():
                parts = PurePosixPath(info.filename).parts
                if PurePosixPath(info.filename).is_absolute() or ".." in parts:
                    raise ReleaseError(f"{wheel.name} holds an unsafe member path")
                target = folder / info.filename
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(info))
    except (OSError, zipfile.BadZipFile) as exc:
        raise ReleaseError(f"{wheel.name} cannot be unpacked ({type(exc).__name__})") from exc


def _wheel_identity(wheel: Path) -> dict:
    """
    Description: Compute the detector identity of the code inside a wheel: unpack it into a temporary folder and
        import its Harpocrates package in a separate isolated child process.
    Parameters:
        wheel: the harpo_scan-* wheel file.
    Output: The identity dict the child printed (same keys as identity.detector_identity). Raises ReleaseError,
        naming only the exception type, when the child fails or times out.
    """
    with tempfile.TemporaryDirectory() as tmp:
        _unpack(wheel, Path(tmp))
        try:
            done = subprocess.run([sys.executable, "-I", "-c", CHILD_CODE, tmp], capture_output=True, text=True,
                                  timeout=120, check=False)
        except subprocess.TimeoutExpired as exc:
            raise ReleaseError(f"the wheel's identity child timed out for {wheel.name}") from exc
    if done.returncode != 0:
        last = (done.stderr.strip().splitlines() or ["unknown"])[-1]
        raise ReleaseError(f"the wheel's identity child failed for {wheel.name} ({last.split(':', 1)[0]})")
    return json.loads(done.stdout.strip().splitlines()[-1])


def _write(path: Path, data: bytes) -> str:
    """
    Description: Write a file and report its summary line.
    Parameters:
        path: the file to write.
        data: its bytes.
    Output: The summary line "name bytes first-16-hex".
    """
    path.write_bytes(data)
    return f"{path.name} {len(data)} {_sha256(data)[:16]}"


def build(model_dir: Path, wheels, out: Path) -> list:
    """
    Description: Write the model archive, the release manifest, SHA256SUMS, the wheels, INSTALL.txt and
        RELEASE-HASHES.md into the output folder.
    Parameters:
        model_dir: the folder holding the three model files and their config.
        wheels: the wheel files to ship.
        out: the output folder, created if absent.
    Output: One summary line per file written. Raises ReleaseError on any failed input.
    """
    files, threshold = _check_model(model_dir)
    scan = _scan_wheel(wheels)
    wheel_ident = _wheel_identity(scan)
    checkout = identity.detector_identity()
    differs = [key for key in IDENTITY_KEYS if wheel_ident[key] != checkout[key]]
    if differs:
        raise ReleaseError(f"the wheel's detector identity differs from the checkout's ({', '.join(differs)})")
    if wheel_ident.get("package_version") != __version__ or not scan.name.startswith(f"harpo_scan-{__version__}-"):
        raise ReleaseError(f"the wheel is not version {__version__} (file {scan.name})")
    try:
        license_bytes = LICENSE_SRC.read_bytes()
    except OSError as exc:
        raise ReleaseError(f"the Apache licence text is absent at {LICENSE_SRC} ({type(exc).__name__})") from exc
    try:
        notice_bytes = NOTICE_SRC.read_bytes()
    except OSError as exc:
        raise ReleaseError(f"the notice text is absent at {NOTICE_SRC} ({type(exc).__name__})") from exc
    members = [(name, files[name]) for name in text_store.NAMES]
    members += [(LICENSE_NAME, license_bytes), (NOTICE_NAME, notice_bytes)]
    out.mkdir(parents=True, exist_ok=True)
    asset_bytes = _zip_bytes(members)
    asset = text_store.ASSET
    lines = [_write(out / asset, asset_bytes)]
    wheel_rows = []
    for wheel in sorted(Path(w) for w in wheels):
        data = wheel.read_bytes()
        wheel_rows.append({"file": wheel.name, "sha256": _sha256(data), "bytes": len(data)})
    manifest = {
        "version": __version__,
        "identity": {k: wheel_ident[k] for k in IDENTITY_KEYS},
        "identity_source": scan.name,
        "model": {
            "asset": asset,
            "sha256": _sha256(asset_bytes),
            "bytes": len(asset_bytes),
            "files": {name: _sha256(files[name]) for name in text_store.NAMES},
            "threshold": threshold,
        },
        "selftest_sha256": _sha256(text_store.SELFTEST.read_bytes()),
        "built_with": {"zlib": zlib.ZLIB_RUNTIME_VERSION},
        "wheels": wheel_rows,
        "download_url": text_store.default_url(),
    }
    manifest_bytes = (json.dumps(manifest, sort_keys=True, indent=1) + "\n").encode("utf-8")
    lines.append(_write(out / "release-manifest.json", manifest_bytes))
    sums = [(asset, _sha256(asset_bytes))] + [(row["file"], row["sha256"]) for row in wheel_rows]
    sums_text = "".join(f"{digest}  {name}\n" for name, digest in sorted(sums))
    for wheel in sorted(Path(w) for w in wheels):
        if wheel.resolve() != (out / wheel.name).resolve():
            shutil.copyfile(wheel, out / wheel.name)
        lines.append(f"{wheel.name} {wheel.stat().st_size} {_sha256(wheel.read_bytes())[:16]}")
    lines.append(_write(out / "SHA256SUMS", sums_text.encode("utf-8")))
    install_text = (
        "Offline install of the Harpo scanner and its text model\n\n"
        f"1. python -m pip install harpo_scan-{__version__}-py3-none-any.whl\n"
        "   Optionally install the Rust wheel (harpo_native-*.whl) from this folder as well.\n"
        f"2. harpo install --model-from {asset}\n"
        "   Run this from the folder that holds the archive.\n"
        "3. harpo doctor\n"
    )
    lines.append(_write(out / "INSTALL.txt", install_text.encode("utf-8")))
    rows = [f"| {asset} | {len(asset_bytes)} | {manifest['model']['sha256']} |"]
    rows += [f"| {row['file']} | {row['bytes']} | {row['sha256']} |" for row in wheel_rows]
    notes = (
        f"# Release {__version__}\n\n| file | bytes | SHA-256 |\n| --- | --- | --- |\n" + "\n".join(rows) + "\n\n"
        f"Identity: {wheel_ident['identity']}\n"
    )
    lines.append(_write(out / "RELEASE-HASHES.md", notes.encode("utf-8")))
    return lines


def main(argv=None) -> int:
    """
    Description: Command-line entry: build the release and print one summary line per file.
    Parameters:
        argv: the arguments, or None for sys.argv.
    Output: 0 on success; 1 with the reason on stderr when an input is unusable.
    """
    parser = argparse.ArgumentParser(description="Build the text model release artefacts.")
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--wheel", required=True, action="append", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        for line in build(args.model_dir, args.wheel, args.out):
            print(line)
    except ReleaseError as exc:
        print(f"build_release: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
