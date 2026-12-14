#!/usr/bin/env python3
"""
Compare two checkpoint eval files written by run_checkpoint_analysis.py.

Usage:
    python pipeline_runs/compare_checkpoints.py BEFORE.json AFTER.json [--out diff.json]

If both files have "scenario_results", every scenario is compared exactly
(regressed / improved / kept_pass / kept_fail). Older files only have
"max_speeds", so the comparison falls back to the layout level, which is
approximate because pass/fail is not always monotonic in speed.
"""
import argparse
import json
import sys


def sort_key(key):
    """Sort "lane_obs[_speed]" keys numerically, e.g. 13_4 before 13_10."""
    return tuple(int(part) for part in key.split("_"))


def check_keys(before, after, what):
    """Both files must cover exactly the same scenarios or layouts."""
    if set(before) != set(after):
        only_before = sorted(set(before) - set(after), key=sort_key)
        only_after = sorted(set(after) - set(before), key=sort_key)
        raise ValueError(
            f"{what} keys do not match: "
            f"only in BEFORE: {only_before[:10]}, only in AFTER: {only_after[:10]}"
        )


def compare_scenarios(before, after):
    """Exact per-scenario comparison of two {"lane_obs_speed": bool} dicts."""
    check_keys(before, after, "Scenario")
    groups = {"regressed": [], "improved": [], "kept_pass": [], "kept_fail": []}
    for key in sorted(before, key=sort_key):
        was, now = before[key], after[key]
        if was and not now:
            groups["regressed"].append(key)
        elif now and not was:
            groups["improved"].append(key)
        elif was:
            groups["kept_pass"].append(key)
        else:
            groups["kept_fail"].append(key)

    passed_before = sum(before.values())
    passed_after = sum(after.values())
    n_reg = len(groups["regressed"])
    n_imp = len(groups["improved"])
    return {
        "mode": "scenario",
        "passed_before": passed_before,
        "passed_after": passed_after,
        "n_regressed": n_reg,
        "n_improved": n_imp,
        # Share of previously passing scenarios that now fail.
        "forgetting_rate": n_reg / passed_before if passed_before else None,
        # Learn/forget ratio, same as LF in the paper.
        "learn_forget_ratio": n_imp / (n_reg + 0.5),
        **groups,
    }


def compare_layouts(before, after):
    """Approximate per-layout comparison of two {"lane_obs": max_speed} dicts."""
    check_keys(before, after, "Layout")
    dropped, raised, unchanged = [], [], []
    for key in sorted(before, key=sort_key):
        entry = {"layout": key, "before": before[key], "after": after[key]}
        if after[key] < before[key]:
            dropped.append(entry)
        elif after[key] > before[key]:
            raised.append(entry)
        else:
            unchanged.append(key)
    return {
        "mode": "layout",
        "approximate": True,
        "dropped": dropped,
        "raised": raised,
        "unchanged": unchanged,
    }


def compare(before, after):
    """Compare two eval dicts, using per-scenario data when both have it."""
    if "scenario_results" in before and "scenario_results" in after:
        diff = compare_scenarios(before["scenario_results"], after["scenario_results"])
    else:
        diff = compare_layouts(before["max_speeds"], after["max_speeds"])
        diff["passed_before"] = before.get("passed")
        diff["passed_after"] = after.get("passed")
    diff["seed_before"] = before.get("seed")
    diff["seed_after"] = after.get("seed")
    return diff


def print_report(diff):
    print(f"Passed: {diff['passed_before']} -> {diff['passed_after']}")

    if diff["mode"] == "scenario":
        fr = diff["forgetting_rate"]
        print(f"Regressed: {diff['n_regressed']}")
        print(f"Improved:  {diff['n_improved']}")
        print(f"Forgetting rate: {'n/a' if fr is None else f'{fr:.3f}'}")
        print(f"Learn/forget ratio: {diff['learn_forget_ratio']:.3f}")
        for name in ("regressed", "improved"):
            if diff[name]:
                print(f"\n{name.capitalize()} scenarios (lane_obs_speed):")
                for key in diff[name]:
                    print(f"  {key}")
        return

    print("Note: no per-scenario data, comparing max speed per layout (approximate).")
    print(f"Dropped:   {len(diff['dropped'])}")
    print(f"Raised:    {len(diff['raised'])}")
    print(f"Unchanged: {len(diff['unchanged'])}")
    for name in ("dropped", "raised"):
        if diff[name]:
            print(f"\n{name.capitalize()} layouts:")
            for e in diff[name]:
                print(f"  {e['layout']}: max speed {e['before']} -> {e['after']}")


def main():
    parser = argparse.ArgumentParser(description="Compare two checkpoint eval files.")
    parser.add_argument("before", help="eval JSON of the earlier checkpoint")
    parser.add_argument("after", help="eval JSON of the later checkpoint")
    parser.add_argument("--out", help="save the full diff as JSON")
    args = parser.parse_args()

    with open(args.before) as f:
        before = json.load(f)
    with open(args.after) as f:
        after = json.load(f)

    if before.get("seed") != after.get("seed"):
        print(
            f"Warning: seeds differ ({before.get('seed')} vs {after.get('seed')}), "
            "so the results may not be comparable.",
            file=sys.stderr,
        )

    diff = compare(before, after)
    print_report(diff)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(diff, f, indent=2)
        print(f"\nSaved diff to {args.out}")


if __name__ == "__main__":
    main()
