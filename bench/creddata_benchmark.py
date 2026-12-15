#!/usr/bin/env python3
"""Run five CLIs on reconstructed CredData; score annotated line intervals.

Standard library only. No package installation, credential verification or data
download. Raw tool reports stay in a separate ignored workspace. Unannotated
findings are unjudged, never silently counted as false positives.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ("harpo", "gitleaks", "trufflehog", "credsweeper", "detect-secrets")


def project_path(path: Path) -> Path:
    path = path.resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("all input and output paths must be inside this project")
    return path


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_provenance() -> dict:
    """Distinguish materialized weights from a Git LFS pointer or hash mismatch."""
    folder = ROOT / "cli/Harpocrates/ml/models"
    weights = folder / "model.onnx"
    expected = json.loads((folder / "onnx_model_hashes.json").read_text())["model.onnx"]
    digest = file_hash(weights)
    with weights.open("rb") as stream:
        head = stream.read(512)
    pointer = head.startswith(b"version https://git-lfs.github.com/spec/v1\n")
    oid = re.search(rb"^oid sha256:([a-f0-9]{64})$", head, re.M) if pointer else None
    return {"state": "git_lfs_pointer" if pointer else "verified_weights" if digest == expected else "hash_mismatch",
            "checkout_file_sha256": digest, "expected_weights_sha256": expected,
            "weights_sha256": digest if not pointer and digest == expected else None,
            "lfs_oid_sha256": oid.group(1).decode() if oid else None,
            "config_sha256": file_hash(folder / "model_config.json")}


def relative_file(name: str, data: Path) -> str:
    candidate = Path(name)
    if not candidate.is_absolute():
        candidate = data / candidate
    candidate = candidate.resolve()
    if not candidate.is_relative_to(data.resolve()):
        raise ValueError("finding path escapes the corpus")
    return candidate.relative_to(data.resolve()).as_posix()


def labels_from_csv(dataset: Path) -> list[dict]:
    """Collapse multiple annotations on the same interval; any T makes it positive."""
    units = {}
    csvs = sorted((dataset / "meta").glob("*.csv"))
    if not csvs:
        raise ValueError("CredData meta/*.csv is missing")
    for csv_path in csvs:
        with csv_path.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                label = row["GroundTruth"]
                if label not in {"T", "F", "X"}:
                    raise ValueError("unsupported CredData label")
                name = row["FilePath"]
                if not name.startswith("data/"):
                    raise ValueError("metadata path must begin with data/")
                name = relative_file(name[5:], dataset / "data")
                start, end = int(row["LineStart"]), int(row["LineEnd"])
                if not 1 <= start <= end:
                    raise ValueError("invalid labeled line interval")
                key = (name, start, end)
                unit = units.setdefault(key, {"file": name, "start": start, "end": end,
                                               "positive": False, "categories": set(), "ground_truth": set()})
                unit["positive"] |= label == "T"
                unit["ground_truth"].add(label)
                unit["categories"].update(filter(None, row.get("Category", "").split(":")))
    return [{**u, "categories": sorted(u["categories"]), "ground_truth": sorted(u["ground_truth"])}
            for u in units.values()]


def normalize(tool: str, payload, data: Path) -> list[dict]:
    """Discard secret values; retain unique finding START lines for every tool."""
    pairs = []
    if tool == "harpo":
        pairs = [(f["file"], f["line"]) for f in payload["findings"]]
        if payload.get("errors"):
            raise ValueError("Harpo reported scan errors")
    elif tool == "gitleaks":
        pairs = [(f["File"], f["StartLine"]) for f in payload]
    elif tool == "trufflehog":
        pairs = [(f["SourceMetadata"]["Data"]["Filesystem"]["file"],
                  f["SourceMetadata"]["Data"]["Filesystem"]["line"]) for f in payload]
    elif tool == "credsweeper":
        pairs = [(ld["path"], ld["line_num"]) for f in payload for ld in f["line_data_list"]]
    elif tool == "detect-secrets":
        pairs = [(name, f["line_number"]) for name, fs in payload["results"].items() for f in fs]
    else:
        raise ValueError("unknown scanner")
    found = set()
    for name, line in pairs:
        if isinstance(line, bool) or not isinstance(line, int) or line < 1:
            raise ValueError("scanner did not provide a positive line number")
        found.add((relative_file(name, data), line))
    return [{"file": name, "line": line} for name, line in sorted(found)]


def score(units: list[dict], findings: list[dict]) -> dict:
    """Custom interval-level metrics, NOT exact token recall or official CredData scoring."""
    lines = defaultdict(set)
    for finding in findings:
        lines[finding["file"]].add(finding["line"])
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn_labeled_only": 0}
    judged = set()
    for unit in units:
        hits = {line for line in lines[unit["file"]] if unit["start"] <= line <= unit["end"]}
        judged.update((unit["file"], line) for line in hits)
        key = ("tp" if hits else "fn") if unit["positive"] else ("fp" if hits else "tn_labeled_only")
        counts[key] += 1
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    return {**counts, "precision_on_annotated_intervals": tp / (tp + fp) if tp + fp else None,
            "recall_on_annotated_intervals": tp / (tp + fn) if tp + fn else None,
            "f1_on_annotated_intervals": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            "unjudged_finding_start_lines": sum(len(v) for v in lines.values()) - len(judged)}


def inventory() -> dict:
    available = {tool: shutil.which(tool) for tool in TOOLS}
    # Source CLI invocation needs these packages; never substitute a regex-only scan.
    missing = [name for name in ("typer", "rich", "numpy", "onnxruntime")
               if importlib.util.find_spec(name) is None]
    model = model_provenance()
    available["harpo"] = None if missing or model["state"] != "verified_weights" else sys.executable
    return {"executables": available, "harpo_missing_dependencies": missing, "model": model}


def commands(tool: str, executable: str, data: Path, report: Path) -> list[str]:
    if tool == "harpo":
        return [executable, "-m", "Harpocrates.cli", "scan", str(data), "--json", "--engine", "python", "--fail-on", "none"]
    if tool == "gitleaks":
        return [executable, "dir", str(data), "--report-format", "json", "--report-path", str(report),
                "--no-banner", "--exit-code", "0", "--log-level", "error"]
    if tool == "trufflehog":
        return [executable, "filesystem", str(data), "--json", "--no-verification", "--no-update",
                "--fail-on-scan-errors"]
    if tool == "credsweeper":
        return [executable, "--path", str(data), "--save-json", str(report)]
    return [executable, "scan", "--all-files", "--no-verify", "."]


def run(args) -> tuple[dict, int]:
    output = project_path(args.out)
    output.mkdir(parents=True, exist_ok=False)  # preserve every earlier run
    inv = inventory()
    result = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
              "status": "preflight_only" if args.check else "incomplete", "inventory": inv,
              "platform": platform.platform(), "python": platform.python_version(),
              "cpu_count": os.cpu_count(), "scanners": {},
              "protocol": "custom annotated-interval start-line matching; T positive, F/X negative; unjudged excluded",
              "timing": "startup-inclusive; sequential repeated scans; OS cache not flushed; no warmup",
              "model": inv["model"]}
    if args.check:
        for tool in TOOLS:
            result["scanners"][tool] = {"status": "not_run", "available": bool(inv["executables"][tool])}
        return result, 0
    if args.dataset is None:
        raise ValueError("--dataset is required without --check")
    dataset = project_path(args.dataset)
    data = dataset / "data"
    units = labels_from_csv(dataset)
    if not data.is_dir() or not units:
        raise ValueError("reconstructed data or nonempty metadata is missing")
    missing_files = sorted({u["file"] for u in units if not (data / u["file"]).is_file()})
    if missing_files:
        raise ValueError(f"incomplete reconstruction: {len(missing_files)} labeled files missing")
    manifest = []
    for path in sorted(data.rglob("*")):
        if path.is_symlink():
            raise ValueError("corpus must not contain symlinks")
        if path.is_file():
            manifest.append({"file": path.relative_to(data).as_posix(), "bytes": path.stat().st_size,
                             "sha256": file_hash(path)})
    result["corpus"] = {"files": len(manifest), "bytes": sum(f["bytes"] for f in manifest),
                        "annotated_intervals": len(units),
                        "positive_intervals": sum(u["positive"] for u in units)}
    (output / "corpus-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    raw = ROOT / "bench/.creddata-work" / output.name
    raw.mkdir(parents=True, exist_ok=False)
    # Strip ambient scanner settings, proxy/auth variables and user baselines.
    env = {"PATH": os.environ.get("PATH", ""), "LANG": "C.UTF-8", "PYTHONPATH": str(ROOT / "cli")}
    for tool in TOOLS:
        executable = inv["executables"][tool]
        if not executable:
            result["scanners"][tool] = {"status": "unavailable"}
            continue
        samples, normalized = [], []
        try:
            version_cmd = ([executable, "-m", "Harpocrates.cli", "--version"] if tool == "harpo"
                           else [executable, "version" if tool == "gitleaks" else "--version"])
            version = subprocess.run(version_cmd, cwd=data, env=env, capture_output=True,
                                     text=True, timeout=30, check=True).stdout.strip()
            for iteration in range(args.repeats):
                report = raw / f"{tool}-{iteration}.json"
                stdout, stderr, rss = (raw / f"{tool}-{iteration}.{suffix}" for suffix in ("stdout", "stderr", "rss"))
                command = commands(tool, executable, data, report)
                timed = ["/usr/bin/time", "-f", "%M", "-o", str(rss), *command] if Path("/usr/bin/time").is_file() else command
                with stdout.open("wb") as out, stderr.open("wb") as err:
                    start = time.perf_counter()
                    proc = subprocess.Popen(timed, cwd=data, env=env, stdout=out, stderr=err, start_new_session=True)
                    try:
                        proc.wait(timeout=args.timeout)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                        raise
                    elapsed = time.perf_counter() - start
                if proc.returncode != 0:
                    raise ValueError(f"scan exited {proc.returncode}; see ignored raw workspace")
                source = report if tool in {"gitleaks", "credsweeper"} else stdout
                content = source.read_text()
                payload = ([json.loads(line) for line in content.splitlines() if line.strip()]
                           if tool == "trufflehog" else json.loads(content))
                found = normalize(tool, payload, data)
                if iteration and found != normalized:
                    raise ValueError("findings changed across timing repetitions")
                normalized = found
                samples.append({"seconds": elapsed, "peak_rss_kib": int(rss.read_text().strip()) if rss.exists() else None,
                                "reported_scanned_files": payload.get("scanned_files") if tool == "harpo" else None})
                (output / f"{tool}-progress.json").write_text(json.dumps(
                    {"tool": tool, "samples": samples, "finding_start_lines": len(normalized)}, indent=2) + "\n")
                print(json.dumps({"tool": tool, "sample": iteration + 1, "seconds": elapsed,
                                  "finding_start_lines": len(normalized)}), flush=True)
            (output / f"{tool}-locations.json").write_text(json.dumps(normalized, indent=2) + "\n")
            result["scanners"][tool] = {"status": "measured", "version": version, "command": command,
                "coverage": "default traversal, not audited; intended corpus manifest is not proof of files scanned",
                "samples": samples, "median_seconds": statistics.median(s["seconds"] for s in samples),
                "range_seconds": [min(s["seconds"] for s in samples), max(s["seconds"] for s in samples)],
                "overall": score(units, normalized),
                "x_only_intervals_excluded": score([u for u in units if u["ground_truth"] != ["X"]], normalized),
                "by_category": {category: {k: v for k, v in score(
                                    [u for u in units if category in u["categories"]], normalized).items()
                                    if k != "unjudged_finding_start_lines"}
                                for category in sorted({c for u in units for c in u["categories"]})}}
        except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError) as error:
            result["scanners"][tool] = {"status": "failed", "error_type": type(error).__name__,
                                         "completed_samples": samples}
        (output / f"{tool}-summary.json").write_text(json.dumps(result["scanners"][tool], indent=2) + "\n")
        (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    complete = all(v["status"] == "measured" for v in result["scanners"].values())
    result["status"] = "measured_default_traversal_coverage_unaudited" if complete else "incomplete"
    return result, 0 if complete else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="new project-owned result directory")
    parser.add_argument("--check", action="store_true", help="inventory only; never runs scanners")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=1800)
    args = parser.parse_args()
    if args.repeats < 1 or args.timeout <= 0:
        parser.error("repeats and timeout must be positive")
    try:
        result, code = run(args)
        (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({"status": result["status"], "summary": str(args.out / "summary.json")}))
        return code
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        print(f"Benchmark refused: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
