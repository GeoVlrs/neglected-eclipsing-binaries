#!/usr/bin/env python3
"""
sync_from_working_tree.py — publish-mirror updater for the TESS binary modelling pipeline.

Copies the CODE + DOCS of the working tree (the numbered scripts, the audit
scripts, the notes, and the sample-definition CSVs) into this repository's
published `src/`, `audits/` and `data/targets/` layout, so a maintainer
can then review and `git add / commit / push`.

It DELIBERATELY never copies the private or heavy artefacts — the running
Pipeline_Log.txt, per-target results_*.csv, run logs, PHOEBE bundles (*.phoebe),
or FITS light curves (*.fits). Those stay on the working machine.

Run it from anywhere; all paths are resolved relative to this file:

    python tools/sync_from_working_tree.py

Layout assumption (post-2026-09 reorg — every script lives once in Code/):
    <CODE>/neglected-eclipsing-binaries/tools/sync_from_working_tree.py   (this file)
    <CODE>/paths.py, 01TargetSelection.py ... 06Visualization.py,
           GenerateThesisTables.py, SchematicRocheGeometry.py
    <CODE>/Audits/*.py, Targets/neglected_targets.csv and the current target tables
    (Notes/*.txt and the batch catalogues stay local since 10 Nov 2026)
    <CODE>/data/  (products, typed; never published)
"""
from __future__ import annotations

import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent   # neglected-eclipsing-binaries/
CODE = REPO.parent                               # Code/
# After the 2026-09 folder reorg, every script (and the shared paths.py) lives once in
# Code/; products moved to Code/data/<type>/ and are never published (guards below).

# Working scripts -> published names under src/. Numbered stages drop their number;
# paths.py keeps its name (every stage does `import paths`).
SCRIPTS: list[tuple[Path, Path]] = [
    (CODE / "paths.py",                REPO / "src" / "paths.py"),
    # Run timing / provenance / statistics; every stage and audit does `import runstats`.
    (CODE / "runstats.py",             REPO / "src" / "runstats.py"),
    # Contact / detached / semi-detached routing shared by 04, 05 and 06 (Entry 76).
    (CODE / "morphology.py",           REPO / "src" / "morphology.py"),
    # Stage-05 early-warning checks and parking (Entry 85); 05 imports it.
    (CODE / "earlywarn.py",            REPO / "src" / "earlywarn.py"),
    # Surface physics shared by 04, 05 and the audits: the limb-darkening tables
    # (Claret 2017) and the gravity-darkening rule by model type (Entry 93).
    (CODE / "limbdark.py",             REPO / "src" / "limbdark.py"),
    (CODE / "gravdark.py",             REPO / "src" / "gravdark.py"),
    # Stage between 04 and 05 for contact stars: the fixed-q search and the adopted
    # mass ratio (Entries 90, 92).
    (CODE / "ContactQSearch.py",       REPO / "src" / "ContactQSearch.py"),
    (CODE / "01TargetSelection.py",    REPO / "src" / "TargetSelection.py"),
    (CODE / "02DataAcquisition.py",    REPO / "src" / "DataAcquisition.py"),
    (CODE / "03OCAnalysis.py",         REPO / "src" / "OCAnalysis.py"),
    (CODE / "04Modeling.py",           REPO / "src" / "Modeling.py"),
    (CODE / "05Optimization.py",       REPO / "src" / "Optimization.py"),
    (CODE / "06Visualization.py",      REPO / "src" / "Visualization.py"),
    (CODE / "GenerateThesisTables.py", REPO / "src" / "GenerateThesisTables.py"),
    # Runtime prediction for stage 05: calibrate on the machine, predict before 05, update from the logs
    # (29 Nov 2026). Reads paths.py and runstats' Runs/run_stats records only.
    (CODE / "predict_runtime.py",      REPO / "src" / "predict_runtime.py"),
    # Standalone illustration utilities, not numbered pipeline stages.
    (CODE / "SchematicRocheGeometry.py", REPO / "src" / "SchematicRocheGeometry.py"),
    (CODE / "SchematicRocheEquipotentials.py", REPO / "src" / "SchematicRocheEquipotentials.py"),
    # The operating manual (HOW_TO.md) is copied through REDACTED below: unpublished
    # test-fit values are removed from the published copy (5 Dec 2026).
]

# Files copied with unpublished values removed. Each (old, new) pair MUST match
# exactly once, or the sync stops: a changed sentence must not leak its values.
# Line endings are kept as in the working tree.
REDACTED: list[tuple[Path, Path, list[tuple[str, str]]]] = [
    # The operating manual. Written with working-tree names; its section 9 maps them
    # to the published layout. Test-fit results stay private until publication.
    (CODE / "HOW_TO.md", REPO / "HOW_TO.md", [
        (" (RT Hyi q 3.5009, chi2 x9.3; RZ UMi q 2.59, chi2 x8.9, i pinned at 89.7)", ""),
        (" (core x14.8 against its photometric minimum)", ""),
        ("; IV Dra T2 +4.6 K is the only one outside the envelope", ""),
    ]),
]

# Files whose text names a working-tree script that is RENAMED on publication. They
# are copied with each (old, new) substitution applied, so the published copy calls
# the published script (e.g. the Stage-05 launcher runs Optimization.py, not
# 05Optimization.py). The privacy guard applies as for every other file.
TRANSLATED: list[tuple[Path, Path, list[tuple[str, str]]]] = [
    (CODE / "run_05_autorestart.sh", REPO / "src" / "run_05_autorestart.sh",
     [("05Optimization.py", "Optimization.py")]),
    (CODE / "smoke_05.sh",           REPO / "src" / "smoke_05.sh",
     [("05Optimization.py", "Optimization.py")]),
]

# (source_dir, glob_pattern, destination_dir)
GLOBS: list[tuple[Path, str, Path]] = [
    (CODE / "Audits",  "*.py",                    REPO / "audits"),
    (CODE / "Targets", "neglected_targets.csv",   REPO / "data" / "targets"),
    (CODE / "Targets", "triage_*.csv",            REPO / "data" / "targets"),
    # Published inputs of the contact-star stage: literature mass ratios and the
    # third-light table (references only; no pipeline products).
    (CODE / "Targets", "contact_q_literature.csv", REPO / "data" / "targets"),
    (CODE / "Targets", "third_light.csv",          REPO / "data" / "targets"),
    # Per-star prior bounds read by morphology.py / Optimization.py, and the
    # 60-star production queue that several audits take as their default (10 Nov 2026).
    (CODE / "Targets", "star_priors.csv",          REPO / "data" / "targets"),
    (CODE / "Targets", "phaseF_queue.csv",         REPO / "data" / "targets"),
    # Known variable neighbours inside a star's aperture, read by Modeling.py 5A2 (12 Nov 2026).
    (CODE / "Targets", "variable_neighbours.csv",  REPO / "data" / "targets"),
]

# Hard guard: never publish these, whatever a pattern might match.
_FORBIDDEN_NAMES = {"Pipeline_Log.txt"}
_FORBIDDEN_SUFFIXES = {".phoebe", ".fits"}
_FORBIDDEN_PREFIXES = ("results_",)


def _is_private(p: Path) -> bool:
    return (
        p.name in _FORBIDDEN_NAMES
        or p.suffix in _FORBIDDEN_SUFFIXES
        or p.name.startswith(_FORBIDDEN_PREFIXES)
    )


def _copy(src: Path, dst: Path) -> None:
    if not src.exists():
        print(f"  SKIP (missing): {src}")
        return
    if _is_private(src):
        print(f"  REFUSED (private): {src.name}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"  {src.name}  ->  {dst.relative_to(REPO)}")


def _copy_translated(src: Path, dst: Path, substitutions: list[tuple[str, str]]) -> None:
    """Copy a text file applying literal (old, new) substitutions; keep LF endings."""
    if not src.exists():
        print(f"  SKIP (missing): {src}")
        return
    if _is_private(src):
        print(f"  REFUSED (private): {src.name}")
        return
    text = src.read_text(encoding="utf-8")
    for old, new in substitutions:
        text = text.replace(old, new)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    shutil.copystat(src, dst)
    subs = ", ".join(f"{o} -> {n}" for o, n in substitutions)
    print(f"  {src.name}  ->  {dst.relative_to(REPO)}  [translated: {subs}]")


def _copy_redacted(src: Path, dst: Path, removals: list[tuple[str, str]]) -> None:
    """Copy a text file with each (old, new) replaced; every old must occur exactly once."""
    if _is_private(src):
        print(f"  REFUSED (private): {src.name}")
        return
    if not src.exists():
        raise SystemExit(f"  MISSING redacted source: {src} (sync stopped)")
    with open(src, encoding="utf-8", newline="") as fh:
        text = fh.read()
    for old, new in removals:
        n = text.count(old)
        if n != 1:
            raise SystemExit(f"  REDACTION FAILED in {src.name}: {n} matches for {old!r} (sync stopped; "
                             "update REDACTED to the new wording)")
        text = text.replace(old, new)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)
    shutil.copystat(src, dst)
    print(f"  {src.name}  ->  {dst.relative_to(REPO)}  [redacted: {len(removals)} passages]")


def main() -> int:
    print(f"Syncing working tree -> repo\n  CODE: {CODE}\n  REPO: {REPO}\n")
    print("Scripts:")
    for src, dst in SCRIPTS:
        _copy(src, dst)
    for src, dst, subs in TRANSLATED:
        _copy_translated(src, dst, subs)
    for src, dst, removals in REDACTED:
        _copy_redacted(src, dst, removals)
    for src_dir, pattern, dst_dir in GLOBS:
        print(f"\n{src_dir.name}/{pattern}:")
        for src in sorted(src_dir.glob(pattern)):
            _copy(src, dst_dir / src.name)
    print("\nDone. Review `git status` / `git diff`, then commit & push.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
