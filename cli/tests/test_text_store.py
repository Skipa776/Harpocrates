"""The text model store (Harpocrates.ml.text_store): install, verify, self-test and remove.

Every test runs with HOME in a temp dir, so nothing touches the real ~/.harpo. Synthetic tests use made-up model bytes
and patch text_store.expected() to their digests. The loopback download test starts http.server in its own process on
127.0.0.1. The real-model test runs only when the three release files exist in the bundle folder.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import socket
import stat
import subprocess
import sys
import time
import warnings
import zipfile
from pathlib import Path

import pytest

from Harpocrates import paths
from Harpocrates.ml import text_rows, text_store, text_verifier

# the real model folder for the tests that need it: set HARPO_TEST_MODEL_DIR; they are skipped without it
BUNDLE = Path(os.environ.get("HARPO_TEST_MODEL_DIR") or "/nonexistent/harpo-test-model")
SYNTHETIC = {
    text_store.MODEL: b"synthetic model bytes",
    text_store.CONFIG: b'{"synthetic": true}\n',
    text_store.TOKENIZER: b'{"synthetic tokenizer": 1}\n',
}
SERVER = """
import functools, http.server, sys
root, port = sys.argv[1], int(sys.argv[2])
class Handler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/to-http":
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{port}/model.zip")
            self.end_headers()
            return
        super().do_GET()
    def log_message(self, *args):
        pass
server = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, directory=root))
server.serve_forever()
"""


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    for var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    monkeypatch.setattr(text_store, "expected", lambda: {name: digest(data) for name, data in SYNTHETIC.items()})
    return h


def folder_of(root: Path, files: dict[str, bytes] = SYNTHETIC) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (root / name).write_bytes(data)
    return root


def zip_of(path: Path, members: dict[str, bytes]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return path


def staging_left() -> list[str]:
    models = paths.state_dir() / "models"
    return [p.name for p in models.iterdir() if p.name.startswith(".jev-vp-staging-")] if models.exists() else []


def installed_bytes() -> dict[str, bytes]:
    return {name: (text_store.install_dir() / name).read_bytes() for name in text_store.NAMES}


@pytest.fixture
def server(tmp_path: Path):
    """Starts http.server on 127.0.0.1 in its own process, serving tmp_path/www; yields the port."""
    www = tmp_path / "www"
    www.mkdir()
    zip_of(www / "model.zip", SYNTHETIC)
    script = tmp_path / "server.py"
    script.write_text(SERVER, encoding="utf-8")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    proc = subprocess.Popen([sys.executable, "-I", str(script), str(www), str(port)])
    try:
        deadline = time.monotonic() + 15
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                if time.monotonic() > deadline or proc.poll() is not None:
                    raise RuntimeError("the loopback test server did not start")
                time.sleep(0.1)
        yield port
    finally:
        proc.kill()
        proc.wait()


def test_folder_source_installs_three_files_with_private_modes(home: Path, tmp_path: Path):
    source = folder_of(tmp_path / "source")
    assert text_store.install(str(source), self_test=False) == "installed"
    assert installed_bytes() == SYNTHETIC
    assert text_store.verify(text_store.install_dir()) == {name: "ok" for name in text_store.NAMES}
    assert {name: oct((text_store.install_dir() / name).stat().st_mode & 0o777) for name in text_store.NAMES} == {
        name: "0o600" for name in text_store.NAMES}
    assert oct((paths.state_dir() / "models").stat().st_mode & 0o777) == "0o700"


def test_zip_source_installs(home: Path, tmp_path: Path):
    archive = zip_of(tmp_path / "model.zip", SYNTHETIC)
    assert text_store.install(str(archive), self_test=False) == "installed"
    assert installed_bytes() == SYNTHETIC


def test_zip_extra_members_are_never_read_or_extracted(home: Path, tmp_path: Path):
    members = dict(SYNTHETIC, **{"../evil.txt": b"escape", "extra.txt": b"unused"})
    archive = zip_of(tmp_path / "model.zip", members)
    assert text_store.install(str(archive), self_test=False) == "installed"
    assert sorted(p.name for p in text_store.install_dir().iterdir()) == sorted(text_store.NAMES)
    assert not any(p.name in ("evil.txt", "extra.txt") for p in home.rglob("*"))
    assert not (tmp_path / "evil.txt").exists()


@pytest.mark.parametrize("members, word", [
    (lambda: {k: v for k, v in SYNTHETIC.items() if k != text_store.TOKENIZER}, "missing"),
    (lambda: dict(SYNTHETIC, **{text_store.MODEL: b"synthetic model bytez"}), "changed"),
])
def test_bad_zip_is_refused_and_nothing_is_activated(home: Path, tmp_path: Path, members, word: str):
    archive = zip_of(tmp_path / "bad.zip", members())
    with pytest.raises(text_store.StoreError, match=word):
        text_store.install(str(archive), self_test=False)
    assert not text_store.install_dir().exists()
    assert staging_left() == []


def test_folder_missing_a_file_is_refused(home: Path, tmp_path: Path):
    source = folder_of(tmp_path / "source", {k: v for k, v in SYNTHETIC.items() if k != text_store.CONFIG})
    with pytest.raises(text_store.StoreError, match=text_store.CONFIG):
        text_store.install(str(source), self_test=False)
    assert not text_store.install_dir().exists()
    assert staging_left() == []


def test_failed_install_leaves_existing_installation_untouched(home: Path, tmp_path: Path):
    text_store.install(str(folder_of(tmp_path / "good")), self_test=False)
    installed = text_store.install_dir() / text_store.MODEL
    installed.write_bytes(b"damaged")  # now the existing installation is not intact, so install proceeds
    before = installed_bytes()
    bad = zip_of(tmp_path / "bad.zip", {text_store.MODEL: SYNTHETIC[text_store.MODEL]})
    with pytest.raises(text_store.StoreError):
        text_store.install(str(bad), self_test=False)
    assert installed_bytes() == before
    assert staging_left() == []


def test_already_installed_copies_nothing(home: Path, tmp_path: Path):
    text_store.install(str(folder_of(tmp_path / "good")), self_test=False)
    stamps = {name: (text_store.install_dir() / name).stat().st_mtime_ns for name in text_store.NAMES}
    assert text_store.install(str(tmp_path / "does-not-exist"), self_test=False) == "already installed"
    assert {name: (text_store.install_dir() / name).stat().st_mtime_ns for name in text_store.NAMES} == stamps


def test_low_free_space_is_refused(home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    class Usage:
        free = text_store.MIN_FREE - 1
        total = used = free

    monkeypatch.setattr(text_store.shutil, "disk_usage", lambda path: Usage())
    with pytest.raises(text_store.StoreError, match="free"):
        text_store.install(str(folder_of(tmp_path / "source")), self_test=False)
    assert not text_store.install_dir().exists()


def test_http_source_on_another_host_is_refused_without_connecting(home: Path, monkeypatch: pytest.MonkeyPatch):
    def no_network(*args, **kwargs):
        raise AssertionError("a connection was attempted")

    monkeypatch.setattr(text_store.urllib.request, "build_opener", no_network)
    with pytest.raises(text_store.StoreError, match="127.0.0.1"):
        text_store.install("http://example.org/x.zip", self_test=False)


def test_loopback_download_installs(home: Path, server: int):
    assert text_store.install(f"http://127.0.0.1:{server}/model.zip", self_test=False) == "installed"
    assert installed_bytes() == SYNTHETIC
    assert not any(p.name == "download.zip" for p in paths.state_dir().rglob("*"))


def test_redirect_to_http_is_refused(home: Path, server: int):
    with pytest.raises(text_store.StoreError, match="redirects"):
        text_store.install(f"http://127.0.0.1:{server}/to-http", self_test=False)
    assert not text_store.install_dir().exists()
    assert staging_left() == []


def test_download_over_the_size_cap_is_refused(home: Path, server: int, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(text_store, "MAX_DOWNLOAD", 10)
    with pytest.raises(text_store.StoreError, match="larger"):
        text_store.install(f"http://127.0.0.1:{server}/model.zip", self_test=False)
    assert staging_left() == []


def test_remove_reports_then_nothing(home: Path, tmp_path: Path):
    text_store.install(str(folder_of(tmp_path / "source")), self_test=False)
    assert text_store.remove() is True
    assert not text_store.install_dir().exists()
    assert text_store.remove() is False


def test_install_dir_ignores_the_text_model_override(home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    other = tmp_path / "elsewhere"
    monkeypatch.setenv("HARPO_TEXT_MODEL_DIR", str(other))
    assert text_store.install_dir() == paths.state_dir() / "models" / "jev-vp"
    assert str(other) not in str(text_store.install_dir())


def _tree(root: Path) -> dict[str, tuple[int, int]]:
    """Every path under root with its type-independent size and mtime; links are read, not followed."""
    return {str(p.relative_to(root)): (os.lstat(p).st_size, os.lstat(p).st_mtime_ns) for p in root.rglob("*")}


def test_every_written_path_is_under_the_made_up_home(home: Path, tmp_path: Path):
    outside = folder_of(tmp_path / "outside")
    source = folder_of(tmp_path / "source")
    root_before, outside_before = sorted(p.name for p in tmp_path.iterdir()), _tree(outside)
    text_store.install(str(source), self_test=False)
    assert text_store.install_dir().is_dir()  # the install really wrote something
    assert sorted(p.name for p in tmp_path.iterdir()) == root_before
    assert _tree(outside) == outside_before
    for path in home.rglob("*"):
        assert home in path.parents


def test_models_folder_that_is_a_link_is_refused(home: Path, tmp_path: Path):
    target = tmp_path / "elsewhere"
    target.mkdir()
    paths.state_dir().mkdir(parents=True, exist_ok=True)
    (paths.state_dir() / "models").symlink_to(target, target_is_directory=True)
    with pytest.raises(text_store.StoreError, match="not a plain folder"):
        text_store.install(str(folder_of(tmp_path / "source")), self_test=False)
    assert list(target.iterdir()) == []


def test_jev_vp_that_is_a_link_is_refused_by_install_and_remove(home: Path, tmp_path: Path):
    target = folder_of(tmp_path / "elsewhere")
    models = paths.state_dir() / "models"
    models.mkdir(parents=True)
    (models / "jev-vp").symlink_to(target, target_is_directory=True)
    with pytest.raises(text_store.StoreError, match="not a plain folder"):
        text_store.install(str(folder_of(tmp_path / "source")), self_test=False)
    with pytest.raises(text_store.StoreError, match="not a plain folder"):
        text_store.remove()
    assert (models / "jev-vp").is_symlink()
    assert installed_bytes_in(target) == SYNTHETIC


def installed_bytes_in(folder: Path) -> dict[str, bytes]:
    return {name: (folder / name).read_bytes() for name in text_store.NAMES}


def test_models_entry_that_is_a_regular_file_gives_a_store_error(home: Path, tmp_path: Path):
    paths.state_dir().mkdir(parents=True, exist_ok=True)
    (paths.state_dir() / "models").write_bytes(b"not a folder")
    with pytest.raises(text_store.StoreError, match="not a plain folder"):
        text_store.install(str(folder_of(tmp_path / "source")), self_test=False)


@pytest.mark.parametrize("name", text_store.NAMES)
def test_a_file_over_its_cap_is_refused_from_a_folder_and_from_a_zip(home: Path, tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch, name: str):
    monkeypatch.setitem(text_store.MEMBER_CAPS, name, 2)  # every synthetic file is longer than 2 bytes
    with pytest.raises(text_store.StoreError, match="larger"):
        text_store.install(str(folder_of(tmp_path / "source")), self_test=False)
    with pytest.raises(text_store.StoreError, match="larger"):
        text_store.install(str(zip_of(tmp_path / "model.zip", SYNTHETIC)), self_test=False)
    assert staging_left() == []


def test_copy_counts_bytes_as_they_stream_not_from_a_header(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(text_store.MEMBER_CAPS, text_store.CONFIG, 5)
    staging = tmp_path / "stage"
    staging.mkdir()
    with pytest.raises(text_store.StoreError, match="larger"):
        text_store._copy_capped(io.BytesIO(b"x" * 20), staging, text_store.CONFIG)  # a header that said 3 would pass


def test_leftovers_older_than_an_hour_are_removed_and_links_are_not_followed(home: Path, tmp_path: Path):
    models = paths.state_dir() / "models"
    models.mkdir(parents=True)
    old = time.time() - 2 * text_store.LEFTOVER_AGE
    stale_staging = models / ".jev-vp-staging-stale"
    stale_staging.mkdir()
    (stale_staging / "partial").write_bytes(b"x")
    stale_old = models / ".jev-vp-old-stale"
    stale_old.mkdir()
    fresh = models / ".jev-vp-staging-fresh"
    fresh.mkdir()
    outside = folder_of(tmp_path / "outside", {"keep.txt": b"keep"})
    link = models / ".jev-vp-staging-link"
    link.symlink_to(outside, target_is_directory=True)
    for path in (stale_staging, stale_old, link):
        os.utime(path, (old, old), follow_symlinks=False)
    text_store.install(str(folder_of(tmp_path / "source")), self_test=False)
    assert not stale_staging.exists() and not stale_old.exists()
    assert fresh.is_dir()
    assert link.is_symlink() and (outside / "keep.txt").read_bytes() == b"keep"


def test_a_self_test_failure_blocks_activation(home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(text_store, "run_self_test", lambda folder=None: (31, 32))
    with pytest.raises(text_store.StoreError, match="31 of 32"):
        text_store.install(str(folder_of(tmp_path / "source")), self_test=True)
    assert not text_store.install_dir().exists()
    assert staging_left() == []


def test_a_failed_second_rename_puts_the_previous_installation_back(home: Path, tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch):
    text_store.install(str(folder_of(tmp_path / "good")), self_test=False)
    (text_store.install_dir() / text_store.MODEL).write_bytes(b"damaged")  # not intact, so the install proceeds
    real_rename, calls = os.rename, []

    def fail_second(src, dst, *args, **kwargs):
        calls.append(src)
        if len(calls) == 2:
            raise OSError("synthetic rename failure")
        return real_rename(src, dst, *args, **kwargs)

    monkeypatch.setattr(text_store.os, "rename", fail_second)
    with pytest.raises(text_store.StoreError, match="OSError"):
        text_store.install(str(folder_of(tmp_path / "source")), self_test=False)
    assert len(calls) == 3  # old aside, staging into place (failed), old back
    assert (text_store.install_dir() / text_store.MODEL).read_bytes() == b"damaged"
    assert staging_left() == []


def test_zip_with_a_repeated_member_name_is_refused(home: Path, tmp_path: Path):
    archive = tmp_path / "dup.zip"
    with zipfile.ZipFile(archive, "w") as zf, warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # zipfile warns about the repeated name it is told to write
        for name, data in SYNTHETIC.items():
            zf.writestr(name, data)
        zf.writestr(text_store.MODEL, SYNTHETIC[text_store.MODEL])
    with pytest.raises(text_store.StoreError, match="listed more than once"):
        text_store.install(str(archive), self_test=False)
    assert not text_store.install_dir().exists()


def test_zip_member_that_is_a_symlink_is_refused(home: Path, tmp_path: Path):
    archive = tmp_path / "link.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for name, data in SYNTHETIC.items():
            if name != text_store.MODEL:
                zf.writestr(name, data)
        info = zipfile.ZipInfo(text_store.MODEL)
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, b"/etc/passwd")
    with pytest.raises(text_store.StoreError, match="is a link in the archive"):
        text_store.install(str(archive), self_test=False)
    assert not text_store.install_dir().exists()


def test_default_release_redirect_to_another_host_is_refused():
    import urllib.request

    request = urllib.request.Request("https://github.com/Skipa776/Harpocrates/releases/download/v0/x.zip")
    redirects = text_store._Redirects(True)
    with pytest.raises(text_store.StoreError, match="not allowed"):
        redirects.redirect_request(request, None, 302, "Found", {}, "https://example.org/x.zip")
    with pytest.raises(text_store.StoreError, match="not allowed"):
        redirects.redirect_request(request, None, 302, "Found", {}, "http://github.com/x.zip")
    assert redirects.redirect_request(request, None, 302, "Found", {}, "https://objects.githubusercontent.com/x.zip")


def _one_row_self_test(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, secret: bool, verdict: str) -> tuple[int, int]:
    row = {"kind": "k", "rel": "a/b.py", "line": 0, "source_lines": ["x"], "input_ids": [1], "p_fp32": 0.5,
           "secret": secret}
    path = tmp_path / "selftest.json"
    path.write_text(json.dumps({"note": "synthetic", "tolerance": 1e-4, "rows": [row]}), encoding="utf-8")

    class OneVerdict:
        def __init__(self, folder):
            pass

        def score(self, lines, index, rel):
            return [text_verifier.RowResult(verdict, 0.5)]

    monkeypatch.setattr(text_store, "SELFTEST", path)
    monkeypatch.setattr(text_rows, "load_tokenizer", lambda where: None)
    monkeypatch.setattr(text_rows, "encode_rows", lambda lines, index, rel, tokenizer: ([[1]], None))
    monkeypatch.setattr(text_verifier, "TextVerifier", OneVerdict)
    return text_store.run_self_test(tmp_path)


@pytest.mark.parametrize("secret, verdict, expected", [
    (True, text_verifier.SAFE, (0, 1)),  # the stored flag says secret, the model says safe: a failed row
    (True, text_verifier.SECRET, (1, 1)),
    (False, text_verifier.SAFE, (1, 1)),
])
def test_a_verdict_that_differs_from_the_stored_flag_fails_the_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                   secret: bool, verdict: str, expected: tuple):
    assert _one_row_self_test(tmp_path, monkeypatch, secret, verdict) == expected


def test_status_and_install_dir_lookup_do_not_create_the_state_folder(home: Path, monkeypatch: pytest.MonkeyPatch):
    def no_state_folder():
        raise AssertionError("status used the state folder that creates and migrates")

    monkeypatch.setattr(text_store.paths, "state_dir", no_state_folder)
    assert text_store.status()["installed"] is False
    assert text_store.peek_install_dir() == paths.peek_state_dir() / "models" / "jev-vp"


@pytest.mark.skipif(not all((BUNDLE / name).exists() for name in text_store.NAMES),
                    reason="the release bundle is not present")
def test_real_model_installs_and_passes_self_test(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.delenv("HARPO_TEXT_MODEL_DIR", raising=False)
    started = time.perf_counter()
    assert text_store.install(str(BUNDLE)) == "installed"
    install_seconds = time.perf_counter() - started
    assert text_store.run_self_test() == (40, 40)
    assert text_store.install(str(BUNDLE)) == "already installed"
    print(f"\nreal model install with self-test: {install_seconds:.2f} s")
