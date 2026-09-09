#!/usr/bin/env python3
"""Merge per-case prediction csvs into one table, aligning on column NAMES.

    python merge_case_csvs.py <output_path>/csv -o all.csv               # one sweep
    python merge_case_csvs.py all_cedar.csv all_narval.csv -o all.csv    # several clusters

Arguments may be directories (every non-empty *.csv below them is read) or csv files, so the
same command does both stages: merge each cluster's <output_path>/csv, copy the results to one
machine, then merge those.

Why not `tail -q -n +2`, which the config used to suggest:

  * A case that FAILED fills its claim with case_id,failed,error_type,error while a successful
    one writes case_id,view_id,n_frames,... Concatenating bodies under a single header puts
    "ValueError" in n_frames and parses without complaint. Runs with different reward nets
    differ the same way. Columns are matched by name here, and a column a row does not have is
    left empty.
  * Claims written before 48e10e6 have NO header at all: append_csv_row tested `not
    path.exists()`, but claim_case creates the file empty first, so the header was never
    written. `tail -n +2` drops the only data row of every such file. They are recognised and
    given the right column names, so an old sweep and a new one merge into one table.
"""
import argparse
import csv
import sys
from pathlib import Path

# The shape of a failure row, for headerless files when nothing else in the set declares it.
# Written by RLmodule_3D._record_case_failure.
FAILURE_COLUMNS = ["case_id", "failed", "error_type", "error"]


def csv_files(targets):
    for t in targets:
        p = Path(t)
        if p.is_dir():
            yield from sorted(f for f in p.rglob("*.csv") if f.stat().st_size > 0)
        elif p.is_file():
            yield p
        else:
            sys.exit(f"no such file or directory: {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="+", help="directories of per-case csvs, and/or csv files")
    ap.add_argument("-o", "--out", required=True, help="table to write")
    ap.add_argument("--id-column", default="case_id")
    ap.add_argument("--columns-from", metavar="CSV",
                    help="take the column names for headerless files from this file's header, "
                         "instead of inferring them from the headed files in the set")
    ap.add_argument("--keep-duplicates", action="store_true",
                    help="keep every row; by default the first row seen per case id wins")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    headed, bare = [], []            # (fields, path) for rows read with / without a header
    templates = {}                   # n_fields -> column names, learned from the headed files
    n_files = n_bare_files = 0

    if args.columns_from:
        with open(args.columns_from, newline="") as fh:
            cols = next(csv.reader(fh))
        templates[len(cols)] = cols

    for f in csv_files(targets=args.targets):
        if f.resolve() == out:       # never read the table into itself
            continue
        n_files += 1
        with open(f, newline="") as fh:
            rows = list(csv.reader(fh))
        if not rows:
            continue
        # A header's first field is the literal 'case_id'; a data row's is the case id itself.
        # Same test predict_progress.retired_claims uses to read both shapes.
        if rows[0] and rows[0][0] == args.id_column:
            header, body = rows[0], rows[1:]
            templates.setdefault(len(header), header)
            headed += [(header, r) for r in body if r]
        else:
            n_bare_files += 1
            bare += [r for r in rows if r]

    columns, records, seen, n_dupes, n_unnamed = [], [], set(), 0, 0

    def add(header, fields):
        nonlocal n_dupes
        for c in header:
            if c not in columns:
                columns.append(c)
        rec = dict(zip(header, fields))
        key = rec.get(args.id_column)
        if not args.keep_duplicates and key is not None:
            if key in seen:
                n_dupes += 1
                return
            seen.add(key)
        records.append(rec)

    for header, fields in headed:
        add(header, fields)

    for fields in bare:
        # a failure row's second field is the literal True, where a result row's is the view id
        if len(fields) == len(FAILURE_COLUMNS) and len(fields) > 1 and fields[1] in ("True", "False"):
            header = FAILURE_COLUMNS
        elif len(fields) in templates:
            header = templates[len(fields)]
        else:
            n_unnamed += 1
            header = [args.id_column] + [f"col_{i}" for i in range(1, len(fields))]
        add(header, fields)

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows(records)

    print(f"read {n_files} file(s) -> {len(records)} row(s), {len(columns)} column(s) -> {out}")
    if n_bare_files:
        print(f"  {n_bare_files} file(s) had no header row (pre-48e10e6); "
              f"columns inferred from the headed files")
    if n_dupes:
        print(f"  {n_dupes} duplicate {args.id_column}(s) dropped (first seen kept); "
              f"--keep-duplicates to keep them")
    if n_unnamed:
        print(f"  !! {n_unnamed} headerless row(s) matched no known column count and were named "
              f"col_1..col_n -- pass --columns-from a csv with the right header", file=sys.stderr)


if __name__ == "__main__":
    main()
