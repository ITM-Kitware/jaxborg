"""Audit Blue recovery choices in authenticated stock-FSM traces."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def paths(private, source, archive, protocols):
    if source == "width":
        audit = read(private / "verification.json")
        assert audit["expected_and_actual_identical"]
        attempt = Path(audit["attempt"])
        yield "512-wide / 49.968M", attempt, list(audit["scores"].values())
    else:
        audit = read(protocols / "analysis/summary.json")
        for selection in audit["selection"]:
            name = selection["cell"]
            if not name.endswith("-fsm"):
                continue
            receipt = protocols / "cells" / name / "receipt.json"
            assert digest(receipt) == selection["receipt_sha256"]
            result = read(receipt)
            assert result["canonical_parity"]
            attempt = archive / "evidence/attempts" / result["evaluation_id"].split(":")[-1]
            yield name, attempt, [r["canonical_return"] for r in result["episodes"]]


def check_episode(step):
    count = Counter()
    stale = {}
    n = len(step["blue_actions"])
    assert n == 500
    assert all(len(obs) == 450 for row in step["blue_observations"] for obs in row)

    def session(s, host):
        return sum(row[host] for row in s)

    def signals(t, agent, slot):
        o = step["blue_observations"][t][agent]
        assert o[210 + slot] != 0
        b = 1 + 59 * (slot // 16) + 27 + slot % 16
        channel = [o[b], o[b + 16], *(o[210 + plane * 48 + slot] for plane in range(1, 5))]
        return any(channel), bool(channel[2]), bool(channel[-1])

    def positions(t, a):
        subnets = step["blue_observed_subnets"][t][a]
        return [
            step["observation_host_map"][t][subnet][x] if subnet >= 0 else -1 for subnet in subnets for x in range(16)
        ]

    for t in range(n):
        pr = step["pre_host_compromised"][t]
        po = step["post_host_compromised"][t]
        sn0 = step["pre_red_session_count"][t]
        sn1 = step["post_red_session_count"][t]
        for a in range(5):
            k = step["blue_submitted_type"][t][a]
            h = step["blue_submitted_host"][t][a]
            if step["blue_busy"][t][a]:
                continue
            action = step["blue_actions"][t][a]
            count["idle_decisions"] += 1
            if not step["blue_action_masks"][t][a][action]:
                count["illegal_idle_choices"] += 1
            if k in (2, 4):
                stale.pop((a, h), None)
            if k != 3:
                continue
            count["remove_starts"] += 1
            slot = action - 50
            assert positions(t, a)[slot] == h and step["blue_owned_hosts"][t][a][h]
            seen, file_seen, ioc_seen = signals(t, a, slot)
            if pr[h] == 2 and session(sn0, h) > 0:
                count["remove_starts_on_privileged_host"] += 1
                count["privileged_start_any_visible_evidence"] += seen
                count["privileged_start_file_evidence"] += file_seen
                count["privileged_start_ioc"] += ioc_seen
            if (a, h) in stale:
                count["repeat_remove_after_unchanged_privileged_completion"] += 1
                count["repeat_with_no_visible_host_evidence"] += not seen
                count["repeat_with_file_evidence"] += file_seen
                count["repeat_with_Analyse_legal"] += bool(step["blue_action_masks"][t][a][2 + slot])
                count["repeat_with_Restore_legal"] += bool(step["blue_action_masks"][t][a][98 + slot])

        for identity, old_sessions in list(stale.items()):
            _, host = identity
            if not (pr[host] == po[host] == 2 and session(sn0, host) == session(sn1, host) == old_sessions):
                del stale[identity]

        for a in range(5):
            if not step["blue_effective_completes"][t][a]:
                continue
            k = step["blue_effective_type"][t][a]
            if k not in (3, 4):
                continue
            h = step["blue_effective_host"][t][a]
            if not 0 <= h < len(pr):
                continue
            before, after = session(sn0, h), session(sn1, h)
            action = "remove" if k == 3 else "restore"
            count[action + "_completions"] += 1
            if before == 0 and pr[h] == 0:
                count[action + "_completed_on_uncompromised_no_sessions"] += 1
            if before > 0 and pr[h] == 2:
                count[action + "_privileged_completions"] += 1
                if before == after and po[h] == 2:
                    count[action + "_privileged_completions_unchanged"] += 1
                    if k == 3:
                        stale[a, h] = before
                        slot = step["blue_effective_action"][t][a] - 50
                        assert positions(t, a)[slot] == h
                        if t + 1 < n and signals(t, a, slot)[0]:
                            count["unchanged_privileged_remove_with_visible_evidence_before"] += 1
                            if not signals(t + 1, a, slot)[0]:
                                count["unchanged_privileged_remove_loses_all_visible_evidence"] += 1
    return count


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path, help="Retained recovery evidence")
parser.add_argument("source", choices=("width", "archive"))
parser.add_argument("--archive", type=Path, help="Retained FSM competence evidence")
parser.add_argument("--archive-panel", type=Path, help="Archived case and receipt panel")
parser.add_argument("--output", type=Path)
args = parser.parse_args()
if args.source == "archive" and (args.archive is None or args.archive_panel is None):
    parser.error("archive analysis requires --archive and --archive-panel")
report = []
for name, location, old_returns in paths(args.root, args.source, args.archive, args.archive_panel):
    rows = []
    totals = Counter()
    records = read(location / "terminal.json")
    for id, expected in enumerate(old_returns):
        trace = location / "artifacts/trajectories" / f"{id}.json"
        record = next(
            record for record in records if record.get("uri", "").endswith(f"artifacts/trajectories/{id}.json")
        )
        assert digest(trace) == record["sha256"]
        step = read(trace)["steps"]
        actual = sum(step["blue_reward"])
        assert abs(actual - expected) < 1e-5, (actual, expected)
        values = check_episode(step)
        totals.update(values)
        rows.append(
            {
                "trace": str(trace),
                "sha256": record["sha256"],
                "expected_and_actual_return": actual,
                "counts": dict(values),
            }
        )
    report.append({"cell": name, "episodes": rows, "totals": dict(totals)})
output = args.output or args.root / f"{args.source}-recovery-diagnostics.json"
with output.open("x") as handle:
    json.dump(report, handle, indent=2, sort_keys=True)
    handle.write("\n")
for row in report:
    print(row["cell"], json.dumps(row["totals"], sort_keys=True))
