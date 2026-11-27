"""Check the production R31 scorer against an independent arm on a pinned R30 daily report."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from application.replay_contracts import digest
from domain.les_v7.contracts import identity
from examples.research.compare_r30_selloff import policy as study_policy
from infrastructure.storage.report_evidence import SCHEMA
from infrastructure.research_archive import write_once


def bind(manifest, paired, *, manifest_id, paired_id, count):
    if (manifest["storage_schema"] != "daily-reports/v2" or digest(manifest) != manifest_id
            or digest(paired) != paired_id or paired["manifest_id"] != manifest_id
            or paired["schema"] != "verified-selloff-study/v1"
            or paired["policy"] != study_policy() or paired["policy_id"] != identity(study_policy())):
        raise ValueError("R31_SESSION_EVIDENCE_MISMATCH")
    refs = manifest["reports"] + manifest.get("stale_reports", [])
    idx = {r["symbol"]: r for r in paired["rows"]}
    if not (count > 0 and len(refs) == len(idx) == paired["population"] == len(paired["rows"]) == count
            and idx.keys() == {r["symbol"] for r in refs}):
        raise ValueError("R31_SESSION_UNIVERSE_MISMATCH")
    for ref in refs:
        row = idx[ref["symbol"]]
        if (ref["schema"] != SCHEMA or ref["signal_date"] != row["signal_date"]
                or ref["report_sha256"] != row["report_sha256"]):
            raise ValueError("R31_SESSION_REFERENCE_MISMATCH")
    return [(ref,idx[ref["symbol"]]) for ref in refs]


def main():
    from domain.les_v7.policy_r31 import BASELINE_VERSION
    from domain.les_v7.rule_baseline import baseline_policy
    from examples.research.verify_r31_release import block
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest", "paired", "output"):
        p.add_argument(k,type=Path)
    p.add_argument("--store",type=Path, help="Directory of the matching report evidence database")
    p.add_argument("--manifest-id",required=True)
    p.add_argument("--paired-id",required=True)
    p.add_argument("--count",type=int,required=True)
    p.add_argument("--workers",type=int,choices=range(1,5),default=2)
    a = p.parse_args()
    manifest, paired = (json.loads(f.read_bytes()) for f in (a.manifest, a.paired))
    pairs = bind(manifest,paired,manifest_id=a.manifest_id,paired_id=a.paired_id,count=a.count)
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for group in pool.map(partial(block,root=a.store or a.manifest.parent),
                              (pairs[i:i+12] for i in range(0,len(pairs),12))):
            rows.extend(group)
    counts = {k:dict(Counter(r[k] for r in rows)) for k in ("r30","r31")}
    write_once(a.output,dict(schema="les-r31-session-comparison/v1", retrospective=True,
        fills_observed=False,new_authorizations=False,source_id=a.manifest_id,paired_id=a.paired_id,
        policy_id=identity(baseline_policy(version=BASELINE_VERSION)),population=len(rows),decisions=counts,rows=rows))
    print(counts)


if __name__ == "__main__":
    main()
