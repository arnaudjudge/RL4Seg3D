#!/usr/bin/env python
"""Report how far a prediction sweep has got, per case list.

Progress lives in the claim directory <output_path>/csv, keyed by case id: a non-empty file
means the case completed, an empty one means a task holds it (or died holding it). Which cases
belong to which subset is only knowable from the case lists, so this intersects the two.

Usage:
    python rl4seg3d/scripts/predict_progress.py ~/scratch/preds/cheated25k \
        ~/scratch/data/maple_norm/csv_split
    python rl4seg3d/scripts/predict_progress.py <output> a.csv b.csv     # explicit lists
    python rl4seg3d/scripts/predict_progress.py <output> <lists> --failures
"""
import argparse
import os
import subprocess
from pathlib import Path

import pandas as pd

ID_COLUMNS = ("dicom_uuid", "case_identifier", "case_id")


def case_ids(csv):
    df = pd.read_csv(csv, low_memory=False)
    for c in ID_COLUMNS:
        if c in df.columns:
            return set(df[c].dropna().astype(str))
    raise SystemExit(f"no id column in {csv}; looked for {list(ID_COLUMNS)}")


def retired_claims(claims):
    """Case ids whose claim holds a failure row, i.e. cases that will not be retried.

    A failure row's second field is the literal True, where a result row's is the view id. Two
    shapes have to be recognised: with a header (`case_id,failed,...`) and without, because
    claims written before append_csv_row treated an empty file as new have no header at all.

    One grep pass over the directory rather than opening tens of thousands of files; a python
    scan is the fallback where grep is absent.
    """
    if not claims.is_dir():
        return set()
    pattern = r"^(case_id,failed|[^,]*,True),"
    try:
        out = subprocess.run(["grep", "-rlE", pattern, str(claims)],
                             capture_output=True, text=True, check=False)
        return {Path(f).stem for f in out.stdout.split()}
    except FileNotFoundError:
        import re
        rx = re.compile(pattern)
        return {f.stem for f in claims.glob("*.csv")
                if rx.match(open(f).readline(40))}


def read_failures(out):
    """All recorded failure attempts, or an empty frame. One file per task, so concatenate."""
    fdir = out / "failures"
    rows = [pd.read_csv(f) for f in sorted(fdir.glob("*.csv"))] if fdir.is_dir() else []
    if not rows:
        return pd.DataFrame(columns=["case_id", "error_type", "error", "retryable"])
    df = pd.concat(rows, ignore_index=True)
    # older runs predate the time/job columns, and a mix of old and new files leaves NaN in
    # them, which will not compare against the strings from the newer rows
    for c in ("time", "job"):
        df[c] = df[c].fillna("").astype(str) if c in df.columns else ""
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("output", help="output_path of the sweep (the dir holding csv/)")
    p.add_argument("lists", nargs="+", help="case list csv(s), or a directory of them")
    p.add_argument("--todo", action="store_true",
                   help="list the cases that are neither completed nor failed, marking which "
                        "are held by a task and which have not been started")
    p.add_argument("--todo-list", metavar="OUT.csv", default=None,
                   help="write those outstanding cases as a case list, to run them directly")
    p.add_argument("--retry-list", metavar="OUT.csv", default=None,
                   help="write a case list of just the cases that failed for a reason a bigger "
                        "allocation could fix (OOM, walltime), for a targeted retry tier")
    p.add_argument("--limit", type=int, default=30,
                   help="how many ids to print with --todo (default: 30)")
    p.add_argument("--failures", action="store_true",
                   help="also summarise <output>/failures/*.csv by error type")
    args = p.parse_args()

    out = Path(args.output)
    claims = out / "csv"
    files = os.listdir(claims) if claims.is_dir() else []
    # A non-empty claim means the case is settled, but that covers two outcomes: a real result,
    # or a failure row written for a non-retryable error (which is how such a case is marked
    # never to be retried). Separate them, or a growing pile of broken cases reads as progress.
    settled = {f[:-4] for f in files if (claims / f).stat().st_size}
    held = {f[:-4] for f in files if not (claims / f).stat().st_size}

    # Which cases are retired has to come from the claims, not from the failures log: the log
    # is append-only history, so a case that was retired, released by hand and then succeeded
    # still has its retryable=False row and would be counted as failed forever.
    failures = read_failures(out)
    failed = retired_claims(claims)
    done = settled - failed

    csvs = []
    for item in args.lists:
        item = Path(item)
        csvs += sorted(item.glob("*.csv")) if item.is_dir() else [item]
    if not csvs:
        raise SystemExit("no case lists found")

    print(f"{'case list':<28}{'done':>16}{'':>8}{'failed':>8}{'held':>8}{'left':>10}")
    tot = [0, 0, 0, 0, 0]
    for csv in csvs:
        ids = case_ids(csv)
        dn, fl, hl = len(ids & done), len(ids & failed), len(ids & held)
        left = len(ids) - dn - fl - hl
        print(f"  {csv.name:<26}{dn:>6}/{len(ids):<7}{100 * dn / len(ids):>7.1f}%"
              f"{fl:>8}{hl:>8}{left:>10}")
        tot = [a + b for a, b in zip(tot, (dn, fl, hl, left, len(ids)))]
    dn, fl, hl, left, n = tot
    print(f"  {'TOTAL':<26}{dn:>6}/{n:<7}{100 * dn / n:>7.1f}%{fl:>8}{hl:>8}{left:>10}")

    # claims present but belonging to no listed case list -- usually a different subset
    unlisted = (settled | held) - set().union(*(case_ids(c) for c in csvs))
    if unlisted:
        print(f"\n{len(unlisted)} claim(s) not in any listed case list")

    if args.todo or args.todo_list:
        # settled covers done AND failed, so what it does not cover is exactly the work still
        # owed: an empty claim means a task holds it, no claim at all means nobody has taken it
        outstanding, parts = [], []
        for csv in csvs:
            df = pd.read_csv(csv, low_memory=False)
            col = next(c for c in ID_COLUMNS if c in df.columns)
            todo = df[~df[col].astype(str).isin(settled)]
            parts.append(todo)
            outstanding += [(csv.name, str(v)) for v in todo[col]]
        if args.todo:
            print(f"\n{len(outstanding)} case(s) neither completed nor failed:")
            for name, cid in outstanding[:args.limit]:
                state = "held (claimed, unfinished)" if cid in held else "not started"
                print(f"  {cid:<24}{state:<28}{name}")
            if len(outstanding) > args.limit:
                print(f"  ... {len(outstanding) - args.limit} more "
                      f"(raise --limit to see them)")
        if args.todo_list:
            todo = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
            Path(args.todo_list).parent.mkdir(parents=True, exist_ok=True)
            todo.to_csv(args.todo_list, index=False)
            print(f"\nwrote {len(todo)} outstanding case(s) to {args.todo_list}")

    if args.retry_list:
        # Only the failures a larger allocation could fix. Cases never attempted are deliberately
        # excluded: a retry tier exists to spend a bigger GPU on the hard cases, not to redo the
        # backlog on it. Rows are carried over whole, so the retry list keeps every column the
        # predict config needs.
        want = set(failures[failures.retryable]["case_id"].astype(str)) - done - failed
        parts = []
        for csv in csvs:
            df = pd.read_csv(csv, low_memory=False)
            col = next(c for c in ID_COLUMNS if c in df.columns)
            parts.append(df[df[col].astype(str).isin(want)])
        retry = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        Path(args.retry_list).parent.mkdir(parents=True, exist_ok=True)
        retry.to_csv(args.retry_list, index=False)
        missing = len(want) - len(retry)
        print(f"\nwrote {len(retry)} case(s) to {args.retry_list}"
              + (f"  ({missing} failed id(s) not in any listed case list)" if missing else ""))

    if args.failures:
        if not len(failures):
            print("\nno failures recorded")
            return
        # The log is append-only history, so an attempt recorded here says nothing about where
        # the case stands now: reconcile against the claims rather than let the counts imply it.
        seen = set(failures["case_id"].astype(str))
        print(f"\nfailures ({len(failures)} recorded attempts over "
              f"{len(seen)} distinct case(s)):")
        for (etype, retry), grp in failures.groupby(["error_type", "retryable"]):
            last = grp["time"].max()
            print(f"  {etype:<24}{len(grp):>6}   (logged retryable={bool(retry)})"
                  + (f"   last {last}" if last else ""))
        print("  where those cases stand now:"
              f"  done {len(seen & done)},"
              f"  retired {len(seen & failed)},"
              f"  held {len(seen & held)},"
              f"  awaiting {len(seen - settled - held)}")

        # a failures dir accumulates across submissions, so break it down per run
        if failures["job"].astype(bool).any():
            per_job = failures.assign(array=failures["job"].astype(str).str.split("-").str[0])
            print("\nby submission (array job id, newest last):")
            for arr, grp in per_job.groupby("array", sort=False):
                if not arr:
                    continue
                print(f"  {arr:<14}{len(grp):>6} failure(s)   "
                      f"{grp['time'].min()} .. {grp['time'].max()}")


if __name__ == "__main__":
    main()
