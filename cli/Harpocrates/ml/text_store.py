"""Installs, checks, self-tests and removes the text model (the three files in the state folder's models/jev-vp)."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import stat
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

from Harpocrates import __version__, paths
from Harpocrates.ml import text_rows, text_verifier

MODEL, CONFIG, TOKENIZER = text_verifier.MODEL, text_verifier.CONFIG, text_verifier.TOKENIZER
NAMES = (MODEL, CONFIG, TOKENIZER)
ASSET = "harpo-model-jev-vp-" + json.loads(text_verifier.MANIFEST.read_text(encoding="utf-8"))[MODEL][:12] + ".zip"
SELFTEST = Path(__file__).parent / "models" / "text_model_selftest.json"
MAX_DOWNLOAD = 220_000_000  # bytes a download may hold
MEMBER_CAPS = {MODEL: 200_000_000, TOKENIZER: 20_000_000, CONFIG: 1_000_000}  # bytes each file may hold, archive or folder
MIN_FREE = 450_000_000  # bytes that must be free before a staging copy is made
LEFTOVER_AGE = 3600  # seconds after which an interrupted install's staging or old folder is removed
TIMEOUT = 60  # seconds of socket silence
CHUNK = 1 << 20
LOOPBACK = ("127.0.0.1", "::1", "localhost")
GITHUB_HOST = "github.com"
GITHUB_SUFFIX = ".githubusercontent.com"


class StoreError(Exception):
    """
    Description: A model install, download or check that cannot finish. Its message is safe to print: fixed words and
        file names, never file content.
    Parameters:
        message: the fixed text that says what went wrong.
    Output: The exception; the state folder is left as it was before the attempt.
    """


class _Redirects(urllib.request.HTTPRedirectHandler):
    """
    Description: Follows a redirect only to https; for the default release only, to GitHub's own hosts.
    Parameters: None: the settings are given to __init__().
    Output: An urllib redirect handler.
    """

    def __init__(self, default_only: bool) -> None:
        """
        Description: Store whether redirects are limited to GitHub's hosts.
        Parameters:
            default_only: True for the default release; False to allow any https host.
        Output: None.
        """
        self._default_only = default_only

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """
        Description: Refuse a redirect unless its target is https and, when default_only is set, its host is github.com or
            a host ending in .githubusercontent.com. Otherwise hand it to the standard handler.
        Parameters:
            req: the request being redirected (urllib's argument, passed on).
            fp: the response body (urllib's argument, passed on).
            code: the HTTP status code (urllib's argument, passed on).
            msg: the status message (urllib's argument, passed on).
            headers: the response headers (urllib's argument, passed on).
            newurl: the address the response redirects to.
        Output: The new request from the standard handler. Raises StoreError when the redirect is not allowed.
        """
        parts = urllib.parse.urlsplit(newurl)
        host = parts.hostname or ""
        allowed = parts.scheme == "https" and (
            not self._default_only or host == GITHUB_HOST or host.endswith(GITHUB_SUFFIX))
        if not allowed:
            raise StoreError("the download redirects to an address that is not allowed")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def default_url() -> str:
    """
    Description: The address of the text model's archive on the project's GitHub release for this version.
    Parameters:
        None: the version is the package's own __version__; the asset name comes from the manifest.
    Output: An https URL string. No network access.
    """
    return f"https://github.com/Skipa776/Harpocrates/releases/download/v{__version__}/{ASSET}"


def expected() -> dict[str, str]:
    """
    Description: The SHA-256 digest of each model file, from the manifest shipped with the package.
    Parameters:
        None: reads text_verifier.MANIFEST on each call.
    Output: A dict from file name to lowercase hex digest. No side effects.
    """
    manifest = json.loads(text_verifier.MANIFEST.read_text(encoding="utf-8"))
    return {name: manifest[name] for name in NAMES}


def _sha256(path: Path) -> str:
    """
    Description: The SHA-256 digest of a file, read in 1 MiB chunks.
    Parameters:
        path: the file to hash.
    Output: The digest as lowercase hex. Raises OSError when the file cannot be read.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def verify(folder: Path) -> dict[str, str]:
    """
    Description: Checks each model file in a folder against the manifest, streaming each file in 1 MiB chunks.
    Parameters:
        folder: the folder that should hold the three files.
    Output: A dict from each file name to "ok", "missing" (absent) or "changed" (not a file, or a different
        digest; a link is followed). Reads the files; loads no model.
    """
    states = {}
    for name, digest in expected().items():
        path = Path(folder) / name
        if not os.path.lexists(path):
            states[name] = "missing"
        elif not path.is_file():  # a link is followed, as the loader follows it: the bytes it reads are what is hashed
            states[name] = "changed"
        else:
            states[name] = "ok" if _sha256(path) == digest else "changed"
    return states


def install_dir() -> Path:
    """
    Description: The folder the product loads the text model from when it was installed by this module.
    Parameters:
        None: the state folder comes from paths.state_dir(); HARPO_TEXT_MODEL_DIR is never consulted here.
    Output: The path state/models/jev-vp. It may not exist. Side effects: paths.state_dir() may migrate the old folder.
    """
    return paths.state_dir() / "models" / "jev-vp"


def peek_install_dir() -> Path:
    """
    Description: The same folder as install_dir(), found without creating or migrating anything, for status questions.
    Parameters:
        None: the state folder comes from paths.peek_state_dir().
    Output: The path state/models/jev-vp. It may not exist. Touches nothing.
    """
    return paths.peek_state_dir() / "models" / "jev-vp"


def _plain_folder(path: Path) -> None:
    """
    Description: Check that a path is a real folder, not a link or a file. A missing path is accepted.
    Parameters:
        path: the path to check; its link status is read without following a link.
    Output: None. Raises StoreError ("the models folder is not a plain folder") when the path exists and is not a folder.
    """
    try:
        mode = os.lstat(path).st_mode  # never follows a link: a link is not a plain folder
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(mode):
        raise StoreError("the models folder is not a plain folder")


def _clear_leftovers(models: Path) -> None:
    """
    Description: Remove the staging and old folders of an interrupted install that are older than LEFTOVER_AGE seconds
        (by modification time). Only real folders with those name prefixes are removed; links are never followed. Errors
        are ignored, and a folder that cannot be listed is skipped.
    Parameters:
        models: the models folder of the state folder.
    Output: None.
    """
    try:
        entries = list(os.scandir(models))
    except OSError:
        return
    cutoff = time.time() - LEFTOVER_AGE
    for entry in entries:
        if not entry.name.startswith((".jev-vp-staging-", ".jev-vp-old-")):
            continue
        try:
            if entry.is_dir(follow_symlinks=False) and entry.stat(follow_symlinks=False).st_mtime < cutoff:
                shutil.rmtree(entry.path, ignore_errors=True)
        except OSError:
            pass  # an old leftover that cannot be read or removed is left alone


def _discard(staging: Path) -> None:
    """
    Description: Remove a staging folder and everything in it. Errors are ignored.
    Parameters:
        staging: the staging folder to remove.
    Output: None.
    """
    shutil.rmtree(staging, ignore_errors=True)


def _copy_capped(src, staging: Path, name: str) -> None:
    """
    Description: Copy one model file into the staging folder as a new file, counting the bytes as they stream. The count
        is checked against the file's cap in MEMBER_CAPS, whatever a header or a size check says.
    Parameters:
        src: a readable binary stream with the file's bytes.
        staging: the staging folder; the file must not exist there yet.
        name: the model file name (a key of MEMBER_CAPS).
    Output: None. Raises StoreError when the stream holds more than the cap. The partial file is left for _discard().
    """
    cap, total = MEMBER_CAPS[name], 0  # the bytes are counted as they stream, whatever a header or a size check says
    with open(staging / name, "xb") as dst:
        while chunk := src.read(CHUNK):
            total += len(chunk)
            if total > cap:
                raise StoreError(f"{name} is larger than {cap} bytes")
            dst.write(chunk)


def _from_folder(folder: Path, staging: Path) -> None:
    """
    Description: Copy each of the three model files that exists as a regular file in a folder into the staging folder.
        A missing file is left out, for verify() to report.
    Parameters:
        folder: the folder that holds the model files.
        staging: the staging folder.
    Output: None. Raises StoreError when a file is larger than its cap.
    """
    for name in NAMES:
        if (folder / name).is_file():  # a missing file is left for verify() to report
            with open(folder / name, "rb") as src:
                _copy_capped(src, staging, name)


def _from_zip(archive: Path, staging: Path) -> None:
    """
    Description: Copy the three model files from a zip archive into the staging folder. Only members named exactly as the
        model files are read; other members are never read or extracted. Each name must appear exactly once, must not be a
        link, and must not declare a size above its cap. The bytes are also counted while copying.
    Parameters:
        archive: the zip file.
        staging: the staging folder.
    Output: None. Raises StoreError for a missing, repeated, linked or oversized member, or a file over its cap.
    """
    with zipfile.ZipFile(archive) as zf:
        infos = zf.infolist()
        for name in NAMES:  # only these top-level names; other members are never read or extracted
            matches = [info for info in infos if info.filename == name]
            if len(matches) > 1:
                raise StoreError(f"{name} is listed more than once in the archive")
            if len(matches) != 1:
                raise StoreError(f"{name} is missing from the archive")
            info = matches[0]
            if stat.S_ISLNK(info.external_attr >> 16):
                raise StoreError(f"{name} is a link in the archive")
            if info.file_size > MEMBER_CAPS[name]:
                raise StoreError(f"{name} is larger than {MEMBER_CAPS[name]} bytes")
            with zf.open(info) as src:
                _copy_capped(src, staging, name)


def _download(url: str, staging: Path, default_only: bool) -> None:
    """
    Description: Download a zip archive into the staging folder, then copy its model files with _from_zip(). The download
        is limited to MAX_DOWNLOAD bytes, has a socket timeout of TIMEOUT seconds, and follows redirects under _Redirects.
        The archive is removed in every case once the attempt ends.
    Parameters:
        url: the address of the zip archive.
        staging: the staging folder.
        default_only: True to allow redirects only to GitHub's hosts (for the default release).
    Output: None. Raises StoreError when the download is too large, a redirect is refused, or the archive is invalid.
    """
    archive = staging / "download.zip"
    opener = urllib.request.build_opener(_Redirects(default_only))
    total = 0
    try:
        with opener.open(url, timeout=TIMEOUT) as response, open(archive, "xb") as out:
            while chunk := response.read(CHUNK):
                total += len(chunk)
                if total > MAX_DOWNLOAD:
                    raise StoreError(f"the download is larger than {MAX_DOWNLOAD} bytes")
                out.write(chunk)
        _from_zip(archive, staging)
    finally:
        if os.path.lexists(archive):
            os.remove(archive)


def _fill(source: Optional[str], staging: Path) -> None:
    """
    Description: Fill the staging folder from the given source. None downloads the default release, restricted to GitHub's
        hosts. An https address is downloaded. An http address is downloaded only when its host is 127.0.0.1, ::1 or
        localhost. An existing folder is copied with _from_folder(); an existing file is read as a zip with _from_zip().
    Parameters:
        source: None, an https:// or http:// URL, a folder path, or a zip file path.
        staging: the staging folder.
    Output: None. Raises StoreError for an http host that is not loopback, or a source that is none of the above.
    """
    if source is None:
        _download(default_url(), staging, default_only=True)
    elif source.startswith("https://"):
        _download(source, staging, default_only=False)
    elif source.startswith("http://"):
        if urllib.parse.urlsplit(source).hostname not in LOOPBACK:
            raise StoreError("http sources are allowed only for 127.0.0.1, ::1 or localhost")
        _download(source, staging, default_only=False)
    elif Path(source).is_dir():
        _from_folder(Path(source), staging)
    elif Path(source).is_file():
        _from_zip(Path(source), staging)
    else:
        raise StoreError("the source is not a folder, a zip file or an https address")


def _activate(staging: Path, dest: Path) -> None:
    """
    Description: Move the staged folder into place. An existing destination is first renamed aside to a .jev-vp-old- folder.
        If the move of the staged folder fails, the old folder is renamed back and the error is raised. After a successful
        move the old folder is removed, ignoring errors.
    Parameters:
        staging: the staged folder.
        dest: the install folder.
    Output: None. Raises OSError when the old folder cannot be renamed aside, when the staged folder cannot be moved
        into place, or when putting the old folder back fails (the old installation then stays under its
        .jev-vp-old- name).
    """
    old = None
    if os.path.lexists(dest):
        old = dest.parent / f".jev-vp-old-{secrets.token_hex(8)}"
        os.rename(dest, old)
    try:
        os.rename(staging, dest)
    except OSError:
        if old is not None:
            os.rename(old, dest)  # put the previous installation back
        raise
    if old is not None:
        shutil.rmtree(old, ignore_errors=True)


def install(source: Optional[str] = None, self_test: bool = True) -> str:
    """
    Description: Installs the text model into the state folder unless it is already there and intact. The files are
        staged in a private folder, verified (and self-tested when asked), then moved into place. A failure before the
        move leaves an existing installation untouched; if the move itself fails the old folder is renamed back, and
        only if that rename fails too does it stay under its .jev-vp-old- name.
    Parameters:
        source: None for the default release archive; an https:// or loopback http:// URL of a zip; a path to a zip
            file; or a path to a folder holding the three files.
        self_test: when True, the staged model must score every self-test row within tolerance.
    Output: "installed" or "already installed". Raises StoreError with a safe message on any failure.
    """
    try:
        state_folder = paths.state_dir()
        paths.require_usable(state_folder)
        models = state_folder / "models"
        _plain_folder(models)
        _plain_folder(install_dir())
        if all(state == "ok" for state in verify(install_dir()).values()):
            return "already installed"
        os.makedirs(models, mode=0o700, exist_ok=True)
        _clear_leftovers(models)
        if shutil.disk_usage(models).free < MIN_FREE:
            raise StoreError(f"less than {MIN_FREE} bytes are free for the model")
        staging = Path(tempfile.mkdtemp(prefix=".jev-vp-staging-", dir=models))
    except StoreError:
        raise
    except Exception as exc:  # the state folder, a file check, a folder or a free-space check failed: its type only
        raise StoreError(f"the model could not be installed ({type(exc).__name__})") from None
    try:
        _fill(source, staging)
        states = verify(staging)
        for name in NAMES:
            if states[name] != "ok":
                raise StoreError(f"{name} is {states[name]}")
        if self_test:
            passed, total = run_self_test(staging)
            if total == 0 or passed != total:
                raise StoreError(
                    f"the text model scores the self-test rows differently on this machine ({passed} of {total} pass)")
        for name in NAMES:
            os.chmod(staging / name, 0o600)
        _activate(staging, install_dir())
    except StoreError:
        _discard(staging)
        raise
    except Exception as exc:  # any other failure: say its type only, never its text
        _discard(staging)
        raise StoreError(f"the model could not be installed ({type(exc).__name__})") from None
    return "installed"


def remove() -> bool:
    """
    Description: Deletes the installed text model folder.
    Parameters:
        None: removes install_dir() only.
    Output: True when something was removed, False when nothing was there.
    """
    target = install_dir()
    _plain_folder(target.parent)
    _plain_folder(target)
    if not os.path.lexists(target):
        return False
    shutil.rmtree(target)
    return True


def run_self_test(folder: Optional[Path] = None) -> tuple[int, int]:
    """
    Description: Renders each self-test row as training did, checks its token IDs, and scores it with the model in the
        folder. A row passes when its tokens match, its verdict (SECRET or SAFE) equals the stored "secret" flag, and
        its probability is within the stored tolerance of the recorded fp32 score.
    Parameters:
        folder: the folder with the three model files; None for text_verifier.model_dir().
    Output: (rows that pass, rows). A model problem counts its rows as failed instead of raising.
    """
    document = json.loads(SELFTEST.read_text(encoding="utf-8"))
    rows, tolerance = document["rows"], document["tolerance"]
    try:
        where = Path(folder) if folder is not None else text_verifier.model_dir()
        tokenizer = text_rows.load_tokenizer(where / TOKENIZER)
        verifier = text_verifier.TextVerifier(folder=where)
    except Exception:
        return 0, len(rows)
    passed = 0
    for row in rows:
        try:
            lines, index, path = row["source_lines"], row["line"], row["rel"].split("/", 1)[-1]
            ids, _ = text_rows.encode_rows(lines, [index], path, tokenizer)
            if ids[0] != row["input_ids"]:
                continue
            result = verifier.score(lines, [index], path)[0]
            verdict = text_verifier.SECRET if row["secret"] else text_verifier.SAFE  # the stored flag, not the threshold again
            if result.verdict == verdict and result.probability is not None \
                    and abs(result.probability - row["p_fp32"]) <= tolerance:
                passed += 1
        except Exception:
            continue
    return passed, len(rows)


def status() -> dict:
    """
    Description: Whether the installed text model is complete and intact.
    Parameters:
        None: looks at the model folder of the state folder only.
    Output: {"folder": str, "files": verify(...) result, "installed": bool}. Loads no model and writes nothing.
    """
    folder = peek_install_dir()  # peek: a status question (a dry run) never creates or migrates the state folder
    files = verify(folder)
    return {"folder": str(folder), "files": files, "installed": all(state == "ok" for state in files.values())}
