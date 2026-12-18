"""Command line interface: ``icu-leakage-check <command> ...``."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

import pandas as pd


def _csv_list(value: Optional[str]) -> Optional[List[str]]:
    if not value:
        return None
    return [v.strip() for v in value.split(",") if v.strip()]


def _print_frame(df: pd.DataFrame) -> None:
    with pd.option_context("display.max_rows", 500, "display.max_columns", 50, "display.width", 220, "display.max_colwidth", 70):
        print(df.to_string(index=False))


def _load_json(path: Optional[str]):
    if not path:
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _write_outputs(result, args) -> None:
    if getattr(args, "html", None):
        result.to_html(args.html)
        print(f"\nHTML report: {args.html}")
    if getattr(args, "json", None):
        result.to_json(args.json)
        print(f"JSON report: {args.json}")
    if getattr(args, "markdown", None):
        result.to_markdown(args.markdown)
        print(f"Markdown report: {args.markdown}")
    if getattr(args, "card", None):
        fmt = "html" if args.card.lower().endswith((".html", ".htm")) else "markdown"
        result.to_card(args.card, fmt=fmt)
        print(f"Audit card: {args.card}")


def _exit(result, fail_on: Optional[str], basis: Optional[str]) -> int:
    fail_on = (fail_on or "high").lower()
    if fail_on == "never":
        return 0
    return result.exit_code(fail_on, basis=basis if basis and basis != "any" else None)


def _cmd_audit(args) -> int:
    from .audit import LeakageAudit, _read_any

    kwargs = {}
    cfg = _load_json(args.config) or {}
    args.html = args.html or cfg.get("html")
    args.json = args.json or cfg.get("json")
    args.markdown = args.markdown or cfg.get("markdown")
    args.card = args.card or cfg.get("card")
    args.fail_on = args.fail_on or cfg.get("fail_on")
    args.fail_basis = args.fail_basis or cfg.get("fail_basis")
    direct = {
        "label": args.label, "split": args.split, "dataset": args.dataset, "patient_id": args.patient_id,
        "encounter_id": args.encounter_id, "stay_id": args.stay_id, "site_id": args.site_id,
        "index_time": args.index_time, "outcome_time": args.outcome_time,
        "eligibility_time": args.eligibility_time, "calendar_time": args.calendar_time,
        "split_strategy": args.split_strategy, "scores": args.scores, "threshold": args.threshold,
        "followup_end": args.followup_end, "outcome_horizon": args.outcome_horizon,
        "ascertainment": args.ascertainment, "mode": args.mode, "ruleset": args.ruleset,
    }
    kwargs.update({k: v for k, v in direct.items() if v is not None})
    if args.features:
        kwargs["feature_columns"] = _csv_list(args.features)
    if args.exclude:
        kwargs["exclude_columns"] = _csv_list(args.exclude)
    if args.sources:
        kwargs["feature_sources"] = _load_json(args.sources)
    if args.declarations:
        kwargs["declarations"] = _load_json(args.declarations)
    if args.events:
        kwargs["events"] = _read_any(args.events)
    if args.tuning_log:
        kwargs["tuning_log"] = _read_any(args.tuning_log)

    if args.config:
        data = _read_any(args.data) if args.data else None
        audit = LeakageAudit.from_config(args.config, data=data, **kwargs)
    else:
        if not args.data:
            print("error: --data or --config is required", file=sys.stderr)
            return 2
        audit = LeakageAudit(_read_any(args.data), **kwargs)

    result = audit.run(skip=_csv_list(args.skip) or ())
    print(result.summary())
    _write_outputs(result, args)
    return _exit(result, args.fail_on, args.fail_basis)


def _cmd_locate(args) -> int:
    from .io import list_tables

    df = list_tables(args.root, args.dataset)
    _print_frame(df)
    missing = df.loc[~df["found"], "table"].tolist()
    print(f"\n{int(df['found'].sum())} of {len(df)} tables found.")
    if missing:
        print("Missing: " + ", ".join(missing))
    return 0


def _cmd_schema_check(args) -> int:
    from .io import check_schema

    df = check_schema(args.root, args.dataset, tables=_csv_list(args.tables))
    _print_frame(df)
    absent = df[df["found"] & ~df["present"]]
    print(f"\n{int(df['present'].sum())} of {int(df['found'].sum())} registry columns present in the tables found.")
    if len(absent):
        print("Columns not found (check names or pass overrides): "
              + ", ".join(f"{r.table}.{r.column}" for r in absent.itertuples()))
    return 0


def _cmd_convert(args) -> int:
    from .io import convert_to_parquet

    df = convert_to_parquet(
        args.root, args.dataset, args.out, tables=_csv_list(args.tables), overwrite=args.overwrite,
        memory_limit=args.memory_limit, temp_directory=args.temp_dir, threads=args.threads,
    )
    _print_frame(df)
    return 0


def _cmd_datasets(args) -> int:
    from .schemas import list_datasets

    _print_frame(list_datasets())
    return 0


def _cmd_schema(args) -> int:
    from .schemas import clock_atlas, get_schema

    if args.atlas:
        df = clock_atlas([args.dataset] if args.dataset else None)
        if args.out:
            df.to_csv(args.out, index=False)
            print(f"Clock atlas written to {args.out}")
        else:
            _print_frame(df.drop(columns=["availability_note"]))
        return 0
    if not args.dataset:
        print("error: --dataset is required unless --atlas is given", file=sys.stderr)
        return 2
    schema = get_schema(args.dataset)
    if args.out:
        schema.to_json(args.out)
        print(f"Registry written to {args.out}")
        return 0
    if args.table:
        print(json.dumps(schema.table(args.table).to_dict(), indent=2, default=list))
        return 0
    print(f"{schema.title or schema.name} ({schema.version}); verification: {schema.verification}; time: "
          f"{schema.time_kind}; dates: {schema.date_shift}\n{schema.notes}\n")
    _print_frame(schema.summary().drop(columns=["notes"]))
    return 0


def _cmd_scan(args) -> int:
    from .audit import LeakageAudit, _read_any

    if args.data:
        df = _read_any(args.data)
        if args.nrows:
            df = df.head(args.nrows)
    elif args.columns:
        df = pd.DataFrame(columns=_csv_list(args.columns))
    else:
        print("error: --data or --columns is required", file=sys.stderr)
        return 2
    kwargs = {}
    if args.sources:
        kwargs["feature_sources"] = _load_json(args.sources)
    result = LeakageAudit(df, dataset=args.dataset, exclude_columns=_csv_list(args.exclude) or (), **kwargs).run(
        checks=["hindsight_features", "outcome_proxies"]
    )
    print(result.summary())
    return _exit(result, args.fail_on, None)


def _cmd_taxonomy(args) -> int:
    from .taxonomy import taxonomy_table

    df = taxonomy_table()
    _print_frame(df[["code", "family", "name"]] if not args.full else df)
    return 0


def _cmd_checks(args) -> int:
    from .checks import list_checks

    _print_frame(list_checks()[["check_id", "family", "covers", "basis", "inputs"]])
    return 0


def _cmd_rules(args) -> int:
    from .rules import RULESET_VERSION, ruleset_hash, rules_table

    v = getattr(args, "ruleset", None) or RULESET_VERSION
    print(f"Rule set {v}  sha256:{ruleset_hash(version=v)}\n")
    _print_frame(rules_table(v))
    return 0


def _cmd_mechanisms(args) -> int:
    from .mechanisms import mechanism_table

    df = mechanism_table()
    _print_frame(df if args.full else df[["id", "mechanism", "family", "leakage_types", "checks", "least_evidence"]])
    return 0


def _cmd_checklist(args) -> int:
    from .checklist import checklist, checklist_markdown

    if args.out:
        if args.out.lower().endswith(".csv"):
            checklist().to_csv(args.out, index=False)
        else:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(checklist_markdown())
        print(f"Checklist written to {args.out}")
        return 0
    _print_frame(checklist()[["item", "question", "verified_by", "least_evidence"]])
    return 0


def _cmd_demo(args) -> int:
    import warnings

    from .demo import run_demo

    warnings.filterwarnings("ignore")
    out = run_demo(n_patients=args.patients, seed=args.seed, html_path=args.html)
    print("LEAKY PIPELINE\n")
    print(out["leaky"].summary())
    print("\n\nCLEAN PIPELINE\n")
    print(out["clean"].summary())
    print("\n\nTest-set performance as each pipeline would report it\n")
    print(out["reported_performance"].round(3).to_string())
    print("\n\nInflation on identical test patients (leaky minus clean, patient-level bootstrap)\n")
    cols = ["metric", "clean", "leaky", "difference", "diff_lower", "diff_upper"]
    print(out["impact"][cols].round(3).to_string(index=False))
    if args.html:
        print(f"\nHTML report of the leaky pipeline: {args.html}")
    return 0


def _cmd_benchmark(args) -> int:
    import warnings

    from .benchmark import run_suite, summarise_suite

    warnings.filterwarnings("ignore")
    seeds = [int(s) for s in _csv_list(args.seeds)]
    res = run_suite(seeds=seeds, n_patients=args.patients, modes=_csv_list(args.modes))
    print("Clean pipelines (negative controls)\n")
    _print_frame(res["clean"])
    print("\nDetection by mechanism and mode\n")
    _print_frame(summarise_suite(res))
    if args.out:
        res["detection"].to_csv(args.out, index=False)
        print(f"\nCase-level results written to {args.out}")
    return 0


def _cmd_meds(args) -> int:
    from .adapters.meds import meds_task_table, read_meds_data, read_meds_labels, read_meds_splits
    from .audit import LeakageAudit

    labels = read_meds_labels(args.labels)
    try:
        splits = read_meds_splits(args.root)
    except FileNotFoundError:
        splits = None
    data = read_meds_data(args.root, subjects=labels["subject_id"].unique())
    if splits is None and data["shard_split"].notna().any():
        splits = data[["subject_id", "shard_split"]].drop_duplicates("subject_id").rename(columns={"shard_split": "split"})
    table, prov = meds_task_table(data, labels, splits, window_hours=args.window_hours, top_codes=args.top_codes)
    feats = [c for c in table.columns if "__" in c]
    res = LeakageAudit(
        table, label="label", split="split" if "split" in table.columns else None, dataset="meds",
        patient_id="subject_id", stay_id="instance_id", index_time="index_time", feature_columns=feats, events=prov,
        split_strategy="patient",
    ).run()
    print(res.summary())
    _write_outputs(res, args)
    return _exit(res, args.fail_on, None)


def build_parser() -> argparse.ArgumentParser:
    from ._version import __version__

    p = argparse.ArgumentParser(
        prog="icu-leakage-check",
        description="Detect, explain and quantify data leakage in clinical prediction pipelines.",
    )
    p.add_argument("--version", action="version", version=f"icu-leakage-check {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    a = sub.add_parser("audit", help="Audit a prediction dataset (CSV or Parquet) and write reports.")
    a.add_argument("--config", help="JSON file with audit settings (keys mirror the Python arguments).")
    a.add_argument("--data", help="Prediction dataset, one row per prediction instance.")
    a.add_argument("--label")
    a.add_argument("--split", help="Column assigning rows to train/valid/test.")
    a.add_argument("--dataset", help="Registry name (see 'datasets'), a JSON schema file, or omit for generic data.")
    a.add_argument("--patient-id")
    a.add_argument("--encounter-id")
    a.add_argument("--stay-id")
    a.add_argument("--site-id")
    a.add_argument("--index-time")
    a.add_argument("--outcome-time")
    a.add_argument("--eligibility-time")
    a.add_argument("--calendar-time")
    a.add_argument("--followup-end")
    a.add_argument("--outcome-horizon", type=float, help="Outcome window after the prediction time, in hours.")
    a.add_argument("--ascertainment", help="Column of label ascertainment statuses.")
    a.add_argument("--split-strategy", choices=["random", "patient", "temporal", "site", "external", "cross_validation"])
    a.add_argument("--scores", help="Column with model scores.")
    a.add_argument("--threshold", type=float)
    a.add_argument("--features", help="Comma-separated feature columns (default: all non-identifier columns).")
    a.add_argument("--exclude", help="Comma-separated columns to exclude from the features.")
    a.add_argument("--sources", help="JSON file mapping feature -> 'table.column[:prior|:at_index]'.")
    a.add_argument("--declarations", help="JSON file of declared practices {item: true/false}.")
    a.add_argument("--events", help="Provenance event file (CSV or Parquet).")
    a.add_argument("--tuning-log", help="Tuning log (CSV or Parquet) with valid_score, test_score, selected.")
    a.add_argument("--mode", choices=["auto", "table", "provenance", "full"])
    a.add_argument("--ruleset", choices=["2.0", "2.1"], help="Rule set version (default: the current rule set).")
    a.add_argument("--skip", help="Comma-separated check ids to skip.")
    a.add_argument("--html")
    a.add_argument("--json")
    a.add_argument("--markdown")
    a.add_argument("--card", help="Write a one-page audit card (.md or .html).")
    a.add_argument("--fail-on", help="info, low, medium, high (default), critical or never.")
    a.add_argument("--fail-basis", choices=["any", "verified", "data", "provenance", "declaration"],
                   help="Only findings with this evidence basis set the exit code (default: any).")
    a.set_defaults(func=_cmd_audit)

    loc = sub.add_parser("locate", help="Show which tables of a dataset are found under a folder.")
    loc.add_argument("--dataset", required=True)
    loc.add_argument("--root", required=True)
    loc.set_defaults(func=_cmd_locate)

    sc = sub.add_parser("schema-check", help="Compare a local copy of a database with its registry, column by column.")
    sc.add_argument("--dataset", required=True)
    sc.add_argument("--root", required=True)
    sc.add_argument("--tables")
    sc.set_defaults(func=_cmd_schema_check)

    conv = sub.add_parser("convert", help="Convert dataset CSV files to Parquet (needs duckdb).")
    conv.add_argument("--dataset", required=True)
    conv.add_argument("--root", required=True)
    conv.add_argument("--out", required=True)
    conv.add_argument("--tables", help="Comma-separated subset of tables.")
    conv.add_argument("--overwrite", action="store_true")
    conv.add_argument("--memory-limit", default="4GB")
    conv.add_argument("--temp-dir")
    conv.add_argument("--threads", type=int)
    conv.set_defaults(func=_cmd_convert)

    ds = sub.add_parser("datasets", help="List the built-in registries and their verification status.")
    ds.set_defaults(func=_cmd_datasets)

    sch = sub.add_parser("schema", help="Show a registry, a table, or the two-clock atlas of all registries.")
    sch.add_argument("--dataset")
    sch.add_argument("--table")
    sch.add_argument("--atlas", action="store_true", help="Clinical and availability clock of every table.")
    sch.add_argument("--out", help="Write the registry (JSON) or the atlas (CSV) to a file.")
    sch.set_defaults(func=_cmd_schema)

    s = sub.add_parser("scan", help="Screen feature names for hindsight, outcome and proxy variables.")
    s.add_argument("--dataset")
    s.add_argument("--data")
    s.add_argument("--columns")
    s.add_argument("--sources")
    s.add_argument("--exclude")
    s.add_argument("--nrows", type=int, default=5000)
    s.add_argument("--fail-on")
    s.set_defaults(func=_cmd_scan)

    t = sub.add_parser("taxonomy", help="List the leakage types the package recognises.")
    t.add_argument("--full", action="store_true")
    t.set_defaults(func=_cmd_taxonomy)

    c = sub.add_parser("checks", help="List the checks with the types they cover, their evidence basis and inputs.")
    c.set_defaults(func=_cmd_checks)

    r = sub.add_parser("rules", help="Show a frozen rule set and its hash.")
    r.add_argument("--ruleset", choices=["2.0", "2.1"])
    r.set_defaults(func=_cmd_rules)

    m = sub.add_parser("mechanisms", help="List leakage mechanisms with expected types, checks and clean/leaky order.")
    m.add_argument("--full", action="store_true")
    m.set_defaults(func=_cmd_mechanisms)

    cl = sub.add_parser("checklist", help="Print or write the ICU-LEAK checklist.")
    cl.add_argument("--out", help="Write to .md or .csv")
    cl.set_defaults(func=_cmd_checklist)

    d = sub.add_parser("demo", help="Audit a leaky and a clean pipeline on synthetic ICU data.")
    d.add_argument("--patients", type=int, default=1500)
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--html", help="Write the HTML report of the leaky pipeline here.")
    d.set_defaults(func=_cmd_demo)

    b = sub.add_parser("benchmark", help="Run the synthetic leakage injection suite.")
    b.add_argument("--seeds", default="101,102,103")
    b.add_argument("--patients", type=int, default=1200)
    b.add_argument("--modes", default="table,full")
    b.add_argument("--out", help="Write case-level results to CSV.")
    b.set_defaults(func=_cmd_benchmark)

    md = sub.add_parser("meds", help="Audit a prediction task on a MEDS dataset with a reference featurisation.")
    md.add_argument("--root", required=True, help="MEDS dataset folder (with data/ and metadata/).")
    md.add_argument("--labels", required=True, help="Label file or folder of the task.")
    md.add_argument("--window-hours", type=float)
    md.add_argument("--top-codes", type=int, default=50)
    md.add_argument("--html")
    md.add_argument("--json")
    md.add_argument("--markdown")
    md.add_argument("--card")
    md.add_argument("--fail-on")
    md.set_defaults(func=_cmd_meds)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
