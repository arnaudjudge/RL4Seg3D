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
    given the right column names, so an old sweep and a new one merge into one table. When the
    whole set is headerless the names come from a headed csv found in the surrounding
    directories, or failing that from the known _write_inference_row shapes -- in both cases
    only when the column count matches unambiguously.
"""
import argparse
import csv
import sys
from pathlib import Path

# The shape of a failure row, for headerless files when nothing else in the set declares it.
# Written by RLmodule_3D._record_case_failure.
FAILURE_COLUMNS = ["case_id", "failed", "error_type", "error"]

# A result row's shape, mirroring RLmodule_3D._write_inference_row: seven fixed fields, then
# reward_stats of the merged map, then of each net in the reward function's order, then of each
# fusion subset whose nets are all present. Reproduced here so a fully headerless sweep can
# still be named when no headed csv exists anywhere to copy from.
RESULT_FIXED = ["case_id", "view_id", "n_frames", "anat_valid_frac", "anat_valid_all",
                "temporal_valid", "validated"]
FUSION_SUBSETS = [("anatomical", "landmarks")]          # RLmodule_3D._FUSION_SUBSETS
KNOWN_NET_SETS = [("anatomical", "landmarks", "apex"),  # config/reward/rewardunets_3d.yaml
                  ("anatomical", "landmarks"),          # landmarks_rewardunets_3d.yaml
                  ("landmarks",),                       # lm_only_{film,plain}.yaml
                  ("apex",)]                            # apex_only_film.yaml


def net_names(cols):
    """The reward nets a header describes: one _worst_frame column each, merged aside."""
    return [c[: -len("_worst_frame")] for c in cols
            if c.endswith("_worst_frame") and c != "merged_worst_frame"]


def _stats(prefix):
    return [f"{prefix}_mean", f"{prefix}_min_frame_mean", f"{prefix}_worst_frame"]


def result_columns(nets, fusion=True):
    cols = list(RESULT_FIXED) + _stats("merged")
    for n in nets:
        cols += _stats(n)
    if fusion:
        for sub in FUSION_SUBSETS:
            if all(n in nets for n in sub):
                cols += _stats("+".join(sub))
    return cols


def known_columns_by_width():
    """Known result headers keyed by column count, best candidate first.

    Widths collide: three nets without the fusion columns is as wide as two nets with them, and
    a landmarks-only run is as wide as an apex-only one. Candidates are ordered so the likelier
    reading of a HEADERLESS file comes first -- those predate 48e10e6 (2026-09-03) while the
    fusion columns arrived in c638f57 (2026-08-31), so most of them cannot have fusion columns
    at all -- and more nets before fewer. A collision is reported rather than hidden, since the
    two readings label the reward columns differently.
    """
    by_width = {}
    for fusion in (False, True):                 # no-fusion is the older, likelier shape
        for nets in KNOWN_NET_SETS:              # most nets first
            cols = tuple(result_columns(nets, fusion))
            candidates = by_width.setdefault(len(cols), [])
            if cols not in candidates:
                candidates.append(cols)
    return {w: [list(c) for c in cands] for w, cands in by_width.items()}


def header_of(path, id_column):
    """The header line of `path` as a list of names, or None if the file has no header."""
    try:
        with open(path, newline="") as fh:
            first = next(csv.reader(fh), None)
    except (OSError, UnicodeDecodeError, csv.Error):
        return None
    return first if first and first[0] == id_column else None


def find_template(widths, roots, exclude, id_column, budget=20000):
    """Search `roots` for a headed csv whose column count is one of `widths`.

    Only ever called when the set being merged is entirely headerless, so there is nothing in
    it to learn from. Other sweeps' output normally sits in sibling directories, which is why
    the search starts at the targets' parents and walks up. `budget` caps how many files are
    opened: a headerless output directory holds tens of thousands of them and is exactly what
    we are searching past.
    """
    seen_files = 0
    for root in roots:
        for f in root.rglob("*.csv"):
            if seen_files >= budget:
                return None, None
            if f in exclude or not f.is_file() or f.stat().st_size == 0:
                continue
            seen_files += 1
            header = header_of(f, id_column)
            if header and len(header) in widths:
                return header, f
    return None, None


def search_roots(targets):
    """Directories to look in, nearest first: each target's own parents, up two levels."""
    roots, seen = [], set()
    for t in targets:
        p = Path(t).resolve()
        base = p if p.is_dir() else p.parent
        for up in (base.parent, base.parent.parent):
            if up not in seen and up.is_dir():
                seen.add(up)
                roots.append(up)
    return roots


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
    headed, bare, read_paths = [], [], []            # (fields, path) for rows read with / without a header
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
        read_paths.append(f)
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

    def is_failure_row(fields):
        # a failure row's second field is the literal True, where a result row's is the view id
        return (len(fields) == len(FAILURE_COLUMNS) and len(fields) > 1
                and fields[1] in ("True", "False"))

    # Nothing in the set declares the columns for these rows; look outside it before giving up.
    unnamed_widths = {len(f) for f in bare
                      if not is_failure_row(f) and len(f) not in templates}
    if unnamed_widths and not args.columns_from:
        header, src = find_template(unnamed_widths, search_roots(args.targets),
                                    exclude=set(read_paths), id_column=args.id_column)
        if header:
            templates[len(header)] = header
            print(f"  column names for {len(header)}-field headerless rows taken from {src}")

    # Last resort: the shapes _write_inference_row is known to produce.
    still_unnamed = {w for w in unnamed_widths if w not in templates}
    if still_unnamed:
        for width, cands in known_columns_by_width().items():
            if width not in still_unnamed:
                continue
            templates[width] = cands[0]
            nets = ", ".join(net_names(cands[0]))
            print(f"  column names for {width}-field headerless rows taken from the known "
                  f"_write_inference_row shape: nets [{nets}]")
            if len(cands) > 1:
                other = ", ".join(net_names(cands[1]))
                print(f"  !! {width} fields is also the width of nets [{other}]; if that is what "
                      f"this run used, pass --columns-from instead", file=sys.stderr)

    for fields in bare:
        if is_failure_row(fields):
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
        print(f"  {n_bare_files} file(s) had no header row (pre-48e10e6)")
    if n_dupes:
        print(f"  {n_dupes} duplicate {args.id_column}(s) dropped (first seen kept); "
              f"--keep-duplicates to keep them")
    if n_unnamed:
        print(f"  !! {n_unnamed} headerless row(s) matched no known column count, and no "
              f"headed csv of that width was found nearby; they were named col_1..col_n -- "
              f"pass --columns-from a csv with the right header", file=sys.stderr)


if __name__ == "__main__":
    main()
