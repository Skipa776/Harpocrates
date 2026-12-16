#!/usr/bin/env python3
"""Record baseline and filtered fresh-socket behavior, without making a connection."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROBE = '''import json,socket
observations={}
for name,family in [("ipv4",socket.AF_INET),("ipv6",socket.AF_INET6),("unix",socket.AF_UNIX)]:
 try:
  stream=socket.socket(family,socket.SOCK_STREAM)
  stream.close()
  observations[name]={"created":True}
 except OSError as error:
  observations[name]={"created":False,"errno":error.errno}
print(json.dumps(observations))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    output = args.out.resolve()
    if not output.is_relative_to(ROOT):
        parser.error("output must be project-owned")
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    for name, prefix in (("baseline", [sys.executable]),
                         ("filtered", [sys.executable, str(ROOT / "scripts/offline_exec.py"), sys.executable])):
        process = subprocess.run([*prefix, "-c", PROBE], capture_output=True, text=True, timeout=15)
        results[name] = {"command": [*prefix, "-c", "<PROBE in bench/check_offline_render.py>"],
                         "exit_code": process.returncode,
                         "observations": json.loads(process.stdout) if process.returncode == 0 else None,
                         "stderr": process.stderr}
    observations = results["filtered"]["observations"] or {}
    results["effective_restriction_passed"] = (
        all(observations.get(family) == {"created": False, "errno": 1} for family in ("ipv4", "ipv6"))
        and observations.get("unix") == {"created": True})
    results["causal_limitation"] = "A baseline that already denies network sockets cannot isolate the wrapper's causal effect. Inherited descriptors and alternate kernel interfaces are not tested."
    (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    return 0 if results["effective_restriction_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
