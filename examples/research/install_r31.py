"""One-time R31 cutover; never starts a market analysis or touches an account."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "docs/releases/les-r31"
RECORD = ROOT / "data/upgrades/les-r31-20261120"
STAMP_FILE = "domain/les_v7/policy_r31.py"
STAMP = "DAILY_ACTIVATED_AT = None  # stamped under the deployment lock"
SCOPES = ("application", "domain", "infrastructure", "interface", "config", "twse", "tests")


def sha(value):
    return hashlib.sha256(value).hexdigest()


def tree(directory, exclude):
    paths = {p.relative_to(directory).as_posix() for k in SCOPES for p in (directory/k).rglob("*.py")}
    paths.update(("requirements.txt", "main.py", "pyproject.toml", "stockdataanalysis.sh"))
    return sha(json.dumps([(p,sha((directory/p).read_bytes())) for p in sorted(paths-set(exclude))],
                          separators=(",", ":")).encode())


def hash_at(path):
    if path.is_symlink():
        raise ValueError("Unexpected symlink: " + str(path))
    return sha(path.read_bytes()) if path.exists() else None


def workers_for(entry):
    procs = subprocess.check_output(["ps", "-Aww", "-o", "pid=,command="], text=True)
    return {int(fields[0]) for row in procs.splitlines() if (fields := row.split()) and str(entry) in fields[1:4]}


BANK_ENTRY = ROOT.parent / "BankEmulator/simulation_worker.py"
DAILY_ENTRY = ROOT / "main.py"


def active_workers():
    return workers_for(BANK_ENTRY) | workers_for(DAILY_ENTRY)


def wait_for_worker(pid, entry=BANK_ENTRY):
    if pid not in workers_for(entry):
        return
    print(f"Waiting for {entry.name} PID {pid} to finish naturally.",flush=True)
    if hasattr(select, "kqueue"):
        try:
            with closing(select.kqueue()) as queue:
                event = select.kevent(pid, filter=select.KQ_FILTER_PROC,
                    flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT, fflags=select.KQ_NOTE_EXIT)
                result = queue.control([event], 1, None)
                if result and not result[0].flags & select.KQ_EV_ERROR:
                    return
        except (ProcessLookupError, PermissionError):
            pass
    while True:
        proc = subprocess.run(["ps","-ww","-p",str(pid),"-o","command="], capture_output=True,text=True)
        if proc.returncode == 1:
            return
        proc.check_returncode()
        if str(entry) not in proc.stdout.split()[:3]:
            return
        time.sleep(30)


def write_receipt(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent) as f:
        json.dump(content, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)  # exclusive, after complete bytes are on disk


def verify_elec_config(release_id, activated_at):
    command = [str(ROOT/"stockdataanalysis.sh"), "--profile", "elec", "--check", "--no-mail"]
    lines = subprocess.check_output(command, cwd=ROOT, text=True).splitlines()
    # The profile helper prints its selection before the CLI emits a JSON object.
    start = next((i for i, line in enumerate(lines) if line.lstrip().startswith("{")), None)
    if start is None:
        raise ValueError("R31_PREFLIGHT_JSON_MISSING")
    result = json.loads("\n".join(lines[start:]))
    readiness = result["les_v7_readiness"]
    if not (result["status"] == "OK" and result["symbol_count"] == 436 and result["mail_enabled"] is False
            and readiness["state"] == "READY" and readiness["formal_entry_enabled"] is True
            and readiness["rule_baseline_policy"]["policy_version"] == "V7_RULE_BASED_BASELINE_R31"):
        raise ValueError("R31_DEPLOYED_BUT_ELEC_PREFLIGHT_FAILED")
    saved = dict(release_id=release_id, activated_at=activated_at, symbols=result["symbol_count"],
                 policy_id=readiness["rule_baseline_policy_id"], mail_enabled=False, status=result["status"])
    path = RECORD/"elec-preflight.json"
    if not path.exists():
        write_receipt(path, saved)
    elif json.loads(path.read_bytes()) != saved:
        raise ValueError("R31_ELEC_PREFLIGHT_RECEIPT_MISMATCH")


def apply(release, release_id, *, dry):
    spec = json.loads(release)
    patch = (RELEASE/"deploy.patch").read_bytes()
    if sha(patch) != spec["patch_sha256"] or hash_at(RECORD/"verification.json") != spec["verification_sha256"]:
        raise ValueError("R31_UNSIGNED_OR_CHANGED_RELEASE")
    receipt = RECORD/"installed.json"
    if receipt.exists():
        saved = json.loads(receipt.read_bytes())
        if (saved["release_id"] != release_id or saved["hashes"].keys() != spec["before"].keys()
                or any(hash_at(ROOT/p) != h for p,h in saved["hashes"].items())):
            raise ValueError("R31_INSTALLED_RECEIPT_MISMATCH")
        print("R31 already installed:",saved["activated_at"],flush=True)
        if not dry:
            verify_elec_config(release_id, saved["activated_at"])
        return
    if tree(ROOT,spec["before"]) != spec["unchanged_tree"]:
        raise ValueError("R31_UNTESTED_SOURCE_TREE")
    if any(hash_at(ROOT/p) != h for p,h in spec["before"].items()):
        raise ValueError("R31_BASELINE_CHANGED_NO_OVERWRITE")
    now = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    if now < "2026-11-21T10:21:00":
        raise ValueError("R31_CLOCK_PRECEDES_POLICY")
    replacement = f'DAILY_ACTIVATED_AT = "{now}"  # stamped under the deployment lock'
    marker = ("+" + STAMP + "\n").encode()
    if patch.count(marker) != 1:
        raise ValueError("R31_RELEASE_STAMP_MISMATCH")
    patch = patch.replace(marker, ("+"+replacement+"\n").encode())
    git = ["git","apply","--whitespace=error"]
    subprocess.run(git+["--check","-"], input=patch, cwd=ROOT, check=True)
    if dry:
        print("R31 preflight OK; no files installed.",flush=True)
        return
    if active_workers():
        raise RuntimeError("Bank or daily worker still active; no cutover")
    subprocess.run(git+["-"], input=patch, cwd=ROOT, check=True)
    for p,h in spec["after"].items():
        actual = (ROOT/p).read_bytes()
        if p == STAMP_FILE:
            actual = actual.replace(replacement.encode(), STAMP.encode())
        if sha(actual) != h:
            raise ValueError("R31_POSTINSTALL_HASH_MISMATCH:"+p)
    subprocess.run([sys.executable,"-B","-c",
        "from domain.les_v7.rule_baseline import daily_source_baseline_version as select;"
        "from domain.les_v7.policy_r31 import BASELINE_VERSION as v, DAILY_ACTIVATED_AT as at;"
        "assert select(at, market='TWSE', profile='ELEC') == v"], cwd=ROOT, check=True)
    write_receipt(receipt,dict(release_id=release_id,activated_at=now,
        hashes={p:hash_at(ROOT/p) for p in spec["before"]}, verification_sha256=spec["verification_sha256"]))
    print("R31 installed:",now,flush=True)
    verify_elec_config(release_id, now)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    wait = p.add_mutually_exclusive_group()
    wait.add_argument("--after-bank",type=int,help="Wait only for this existing Bank worker; no recurring job.")
    wait.add_argument("--after-daily",type=int,help="Wait only for this existing native daily CLI to exit.")
    p.add_argument("--check",action="store_true",help="Verify release bytes and applicability without installing.")
    a = p.parse_args()
    path = RELEASE/"manifest.json"
    release = path.read_bytes()
    if a.after_bank:
        wait_for_worker(a.after_bank)
    elif a.after_daily:
        wait_for_worker(a.after_daily, DAILY_ENTRY)
    with (ROOT/"data/stockdataanalysis.lock").open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.read_bytes() != release or active_workers():
            raise RuntimeError("Release changed or Bank/daily worker active: no cutover")
        apply(release,sha(release), dry=a.check)


if __name__ == "__main__":
    main()
