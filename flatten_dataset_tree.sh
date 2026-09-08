#!/bin/bash
# Flatten <root>/<study>/<view>/<dicom>(_suffix).nii.gz into fewer inodes by folding the
# study and view directories into the file name. Dry-run by default; --go does the moves.
#
#   ./flatten_dataset_tree.sh /project/.../data              # preview every root found below
#   ./flatten_dataset_tree.sh /project/.../data --go         # <study>_<view>_<dicom>.nii.gz
#   ./flatten_dataset_tree.sh /project/.../data --go --half  # <study>/<study>_<view>_<dicom>.nii.gz
#
# The argument may be a single root (the dir DIRECTLY holding the study dirs) or any dir
# above one: every <dataset>/img, <dataset>/segmentation, <dataset>/approx_gt... below it is
# found and done in one pass, and the dataset dirs themselves are left in place. The dry run
# lists the roots it picked, so check that list before passing --go.
#
# --half keeps the study dir, giving up some of the saving but avoiding 100k+ files in a
# single Lustre directory. Renames are metadata-only within a filesystem, so this is cheap,
# but it is one mv per file: on a large dataset run it in a job, not on a login node.

set -uo pipefail

top="" ; go=0 ; half=0
for arg in "$@"; do
    case "$arg" in
        --go)   go=1 ;;
        --half) half=1 ;;
        -h|--help) sed -n '2,17p' "$0" | sed 's/^# \?//'; exit 0 ;;
        -*)     echo "unknown option: $arg" >&2; exit 1 ;;
        *)      top="${arg%/}" ;;
    esac
done
[ -n "$top" ] || { echo "usage: $0 <dir> [--go] [--half]" >&2; exit 1; }
[ -d "$top" ] || { echo "no such dir: $top" >&2; exit 1; }

# A root is any dir with *.nii.gz at exactly <study>/<view>/<file>. That depth is what
# identifies the level unambiguously: from <dataset> the files sit one deeper, from <top>
# two deeper, so neither can be mistaken for a root.
# One find pass over the files, not a probe per directory: a tree with tens of thousands of
# study dirs would otherwise cost that many process spawns just to decide where to start.
roots=()
while IFS= read -r cand; do
    case "$cand" in "$top"|"$top"/*) ;; *) continue ;; esac   # a stray .nii.gz above the roots
    [ -n "$(find "$cand" -mindepth 3 -maxdepth 3 -name '*.nii.gz' -print -quit)" ] && roots+=("$cand")
done < <(find "$top" -type f -name '*.nii.gz' -printf '%h\n' | sed 's|/[^/]*/[^/]*$||' | sort -u)
[ "${#roots[@]}" -gt 0 ] || { echo "no <study>/<view>/*.nii.gz found under $top" >&2; exit 1; }

flatten_root() {
    local root="$1" map="$1.flatten_map.csv"
    local files_before to_move dirs_before files_after dirs_after moved=0 skipped=0
    local study view file new

    files_before=$(find "$root" -type f -name '*.nii.gz' | wc -l)
    to_move=$(find "$root" -mindepth 3 -maxdepth 3 -name '*.nii.gz' | wc -l)
    dirs_before=$(find "$root" -mindepth 1 -type d | wc -l)

    if [ "$go" = 1 ] && [ -e "$map" ]; then
        echo "!! map already exists, skipping root: $map" >&2; return 1
    fi
    [ "$go" = 1 ] && echo "old,new" > "$map"

    while IFS=/ read -r study view file; do
        if [ "$half" = 1 ]; then new="$study/${study}_${view}_${file}"
        else                     new="${study}_${view}_${file}"; fi
        if [ "$go" = 1 ]; then
            # -n so a name collision is skipped rather than silently clobbering a case
            if mv -n -- "$root/$study/$view/$file" "$root/$new" 2>/dev/null &&
               [ -e "$root/$new" ] && [ ! -e "$root/$study/$view/$file" ]; then
                printf '%s,%s\n' "$study/$view/$file" "$new" >> "$map"
                moved=$((moved + 1))
            else
                echo "   SKIPPED (collision?): $study/$view/$file" >&2
                skipped=$((skipped + 1))
            fi
        else
            [ "$moved" -lt 5 ] && printf '   %s/%s/%s  ->  %s\n' "$study" "$view" "$file" "$new"
            moved=$((moved + 1))
        fi
    done < <(find "$root" -mindepth 3 -maxdepth 3 -name '*.nii.gz' -printf '%P\n')

    if [ "$go" = 0 ]; then
        local dirs_kept=0
        [ "$half" = 1 ] && dirs_kept=$(find "$root" -mindepth 1 -maxdepth 1 -type d | wc -l)
        [ "$moved" -gt 5 ] && echo "   ... and $((moved - 5)) more"
        echo "   $to_move files, $dirs_before dirs -> $to_move files, $dirs_kept dirs"
        TOTAL_BEFORE=$((TOTAL_BEFORE + files_before + dirs_before))
        TOTAL_AFTER=$((TOTAL_AFTER + files_before + dirs_kept))
        return 0
    fi

    # The renames alone free nothing: the emptied dirs are what the inodes were spent on.
    # -delete implies depth-first, so view dirs go before the study dirs that then empty.
    if [ "$skipped" = 0 ]; then
        find "$root" -mindepth $([ "$half" = 1 ] && echo 2 || echo 1) -type d -empty -delete
    else
        echo "   !! $skipped skipped, dirs left in place; resolve them before cleanup" >&2
    fi

    files_after=$(find "$root" -type f -name '*.nii.gz' | wc -l)
    dirs_after=$(find "$root" -mindepth 1 -type d | wc -l)
    echo "   moved $moved (skipped $skipped) | files $files_before -> $files_after | dirs $dirs_before -> $dirs_after"
    [ "$files_after" = "$files_before" ] || echo "   !! file count changed, check $map" >&2
    TOTAL_BEFORE=$((TOTAL_BEFORE + files_before + dirs_before))
    TOTAL_AFTER=$((TOTAL_AFTER + files_after + dirs_after))
}

TOTAL_BEFORE=0 ; TOTAL_AFTER=0
[ "$go" = 0 ] && echo "--- dry run, pass --go to apply ---"
echo "${#roots[@]} root(s) under $top:"
for root in "${roots[@]}"; do
    echo "== ${root#"$top"/}"
    flatten_root "$root"
done
echo "inodes: $TOTAL_BEFORE -> $TOTAL_AFTER  ($(( (TOTAL_BEFORE - TOTAL_AFTER) * 100 / (TOTAL_BEFORE > 0 ? TOTAL_BEFORE : 1) ))% saved)"
