import csv
import json
import argparse
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass

import pandas as pd
import stanza
from stanza.pipeline.core import DownloadMethod
from tqdm import tqdm
from sklearn.metrics import precision_recall_fscore_support


@dataclass
class PredictionResult:
    """Document-level prediction with address-form evidence."""
    label: str
    has_t_sg: bool
    has_t_pl: bool
    has_sie: bool


def normalize_gold_label(
    label,
    informal_labels,
    formal_labels,
    none_labels=None,
    catch_all_none=True,
):
    """Map a raw gold label to one of: informal, formal, none, unknown.

    By default, labels not explicitly mapped to informal or formal are mapped
    to none. If catch_all_none is False, only labels listed in none_labels are
    mapped to none, and all other labels become unknown.
    """
    if label is None:
        return "none" if catch_all_none else "unknown"

    value = str(label).strip().lower()

    if value in informal_labels:
        return "informal"

    if value in formal_labels:
        return "formal"

    if none_labels is not None and value in none_labels:
        return "none"

    if catch_all_none:
        return "none"

    return "unknown"


def predict_document_label(
    doc,
    formal_surface_forms,
    informal_surface_forms,
    require_pron_type_prs=True,
    accept_person2_for_formal=True,
    accept_person3_for_formal=True,
    address_conflict_strategy="mixed",
):
    """Predict document-level address label from a parsed Stanza document."""
    has_t_sg = False
    has_t_pl = False
    has_sie = False

    formal_surface_forms_lower = {
        form.strip().lower()
        for form in formal_surface_forms
    }
    informal_surface_forms_lower = {
        form.strip().lower()
        for form in informal_surface_forms
    }

    t_sg_surface_forms = {
        "du",
        "dich",
        "dir",
        "dein",
        "deine",
        "deinem",
        "deinen",
        "deiner",
        "deines",
    }

    t_pl_surface_forms = {
        "ihr",
        "euch",
        "euer",
        "eure",
        "eurem",
        "euren",
        "eurer",
        "eures",
    }

    for sentence in doc.sentences:
        for word in sentence.words:
            feats = {}
            if word.feats:
                feats = dict(
                    f.split("=", 1)
                    for f in word.feats.split("|")
                    if "=" in f
                )

            surface = word.text.strip()
            surface_lower = surface.lower()

            person = feats.get("Person")
            number = feats.get("Number")

            pron_type_ok = True
            if require_pron_type_prs:
                pron_type_ok = feats.get("PronType") == "Prs"

            if not pron_type_ok:
                continue

            if person == "2" and number == "Sing":
                has_t_sg = True

            if person == "2" and number == "Plur":
                has_t_pl = True

            if surface_lower in t_sg_surface_forms:
                has_t_sg = True

            if surface_lower in t_pl_surface_forms:
                has_t_pl = True

            if surface_lower in informal_surface_forms_lower:
                if surface_lower in t_sg_surface_forms:
                    has_t_sg = True
                elif surface_lower in t_pl_surface_forms:
                    has_t_pl = True
                elif person == "2" and number == "Sing":
                    has_t_sg = True
                elif person == "2" and number == "Plur":
                    has_t_pl = True

            if surface_lower in formal_surface_forms_lower:
                is_capitalized_formal_candidate = surface[:1].isupper()

                has_formal_morphology = (
                    (accept_person2_for_formal and person == "2")
                    or (
                        accept_person3_for_formal
                        and person == "3"
                        and surface[:1].isupper()
                    )
                )

                if is_capitalized_formal_candidate or has_formal_morphology:
                    has_sie = True

    has_informal = has_t_sg or has_t_pl
    has_formal = has_sie

    if has_informal and has_formal:
        if address_conflict_strategy == "formal":
            label = "formal"
        elif address_conflict_strategy == "informal":
            label = "informal"
        elif address_conflict_strategy == "none":
            label = "none"
        else:
            label = "mixed"
    elif has_informal:
        label = "informal"
    elif has_formal:
        label = "formal"
    else:
        label = "none"

    return PredictionResult(
        label=label,
        has_t_sg=has_t_sg,
        has_t_pl=has_t_pl,
        has_sie=has_sie,
    )


def compute_classification_metrics(y_true, y_pred, labels=("none", "informal", "formal")):
    """Compute per-label precision, recall, F1 and macro-averaged scores.

    Evaluation is restricted to rows whose gold label is one of the evaluated labels.
    Predictions outside labels are retained as-is. They count as errors.
    """
    valid_rows = [(yt, yp) for yt, yp in zip(y_true, y_pred) if yt in labels]

    if not valid_rows:
        return {
            "n_eval_docs": 0,
            "per_label": {},
            "overall": {
                "precision": None,
                "recall": None,
                "macro_f1": None,
            },
        }

    y_true_eval = [yt for yt, _ in valid_rows]
    y_pred_eval = [yp for _, yp in valid_rows]

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_eval,
        y_pred_eval,
        labels=list(labels),
        average=None,
        zero_division=0,
    )

    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true_eval,
        y_pred_eval,
        labels=list(labels),
        average="macro",
        zero_division=0,
    )

    per_label = {}
    for i, label in enumerate(labels):
        per_label[label] = {
            "precision": round(float(precision[i]), 4),
            "recall": round(float(recall[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(support[i]),
        }

    return {
        "n_eval_docs": len(y_true_eval),
        "per_label": per_label,
        "overall": {
            "precision": round(float(macro_precision), 4),
            "recall": round(float(macro_recall), 4),
            "macro_f1": round(float(macro_f1), 4),
        },
    }


def metrics_to_long_rows(metrics, group_name):
    """Convert metric dict to long-format rows for easy table use."""
    rows = []

    for label in ["none", "informal", "formal"]:
        if label in metrics["per_label"]:
            rows.extend(
                [
                    {
                        "group": group_name,
                        "form": label,
                        "metric": "precision",
                        "score": metrics["per_label"][label]["precision"],
                    },
                    {
                        "group": group_name,
                        "form": label,
                        "metric": "recall",
                        "score": metrics["per_label"][label]["recall"],
                    },
                    {
                        "group": group_name,
                        "form": label,
                        "metric": "f1",
                        "score": metrics["per_label"][label]["f1"],
                    },
                ]
            )

    rows.extend(
        [
            {
                "group": group_name,
                "form": "overall",
                "metric": "precision",
                "score": metrics["overall"]["precision"],
            },
            {
                "group": group_name,
                "form": "overall",
                "metric": "recall",
                "score": metrics["overall"]["recall"],
            },
            {
                "group": group_name,
                "form": "overall",
                "metric": "macro_f1",
                "score": metrics["overall"]["macro_f1"],
            },
        ]
    )

    return rows


def build_variant_summary(predictions_df):
    """Create a variant-level summary of predicted address forms."""
    summary = (
        predictions_df.groupby("variant", dropna=False)
        .agg(
            n_docs=("doc_id", "count"),
            n_docs_address=("has_address", "sum"),
            n_docs_t_sg=("has_t_sg", "sum"),
            n_docs_t_pl=("has_t_pl", "sum"),
            n_docs_sie=("has_sie", "sum"),
        )
        .reset_index()
    )

    summary["pct_docs_address"] = summary["n_docs_address"] / summary["n_docs"]
    summary["pct_docs_t_sg"] = summary["n_docs_t_sg"] / summary["n_docs"]
    summary["pct_docs_t_pl"] = summary["n_docs_t_pl"] / summary["n_docs"]
    summary["pct_docs_sie"] = summary["n_docs_sie"] / summary["n_docs"]

    return summary


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--language",
        "-l",
        default="de",
        help="Language to use for the Stanza pipeline.",
    )
    parser.add_argument(
        "--use_gpu",
        action="store_true",
        help="Use GPU for Stanza if available.",
    )
    parser.add_argument(
        "--input_folder",
        "-i",
        default="data/input",
        help="Folder containing input CSV files. Each CSV is treated as one subcorpus.",
    )
    parser.add_argument(
        "--output_folder",
        "-o",
        default="data",
        help="Folder for output files.",
    )
    parser.add_argument(
        "--simple_text_col",
        default="simple_text",
        help="Column containing Easy Language text.",
    )
    parser.add_argument(
        "--normal_text_col",
        default=None,
        help="Column containing Standard German text.",
    )
    parser.add_argument(
        "--simple_url_col",
        default="simple_url",
        help="Column containing Easy Language URL.",
    )
    parser.add_argument(
        "--normal_url_col",
        default=None,
        help="Column containing Standard German URL.",
    )
    parser.add_argument(
        "--simple_gold_col",
        default=None,
        help=(
            "Column containing the gold address label for the simple text. "
            "If no gold-label columns are provided, the script runs in prediction-only mode."
        ),
    )
    parser.add_argument(
        "--normal_gold_col",
        default=None,
        help=(
            "Column containing the gold address label for the normal text. "
            "If no gold-label columns are provided, the script runs in prediction-only mode."
        ),
    )
    parser.add_argument(
        "--scraping_date_col",
        default="scraping_date",
        help="Column containing scraping date.",
    )
    parser.add_argument(
        "--formal_surface_forms",
        nargs="+",
        default=[
            "sie",
            "ihnen",
            "ihre",
            "ihrem",
            "ihren",
            "ihrer",
            "ihres",
        ],
        help="Surface forms treated as formal address candidates.",
    )
    parser.add_argument(
        "--informal_surface_forms",
        nargs="+",
        default=[
            "du",
            "dich",
            "dir",
            "dein",
            "deine",
            "deinem",
            "deinen",
            "deiner",
            "deines",
            "ihr",
            "euch",
            "euer",
            "eure",
            "eurem",
            "euren",
            "eurer",
            "eures",
        ],
        help="Surface forms treated as informal address candidates.",
    )
    parser.add_argument(
        "--informal_labels",
        nargs="+",
        default=["informal", "informal (plural)"],
        help="Gold labels mapped to informal.",
    )
    parser.add_argument(
        "--formal_labels",
        nargs="+",
        default=["formal"],
        help="Gold labels mapped to formal.",
    )
    parser.add_argument(
        "--none_labels",
        nargs="+",
        default=None,
        help=(
            "Gold labels mapped to none. If omitted, all labels not mapped to "
            "informal or formal are mapped to none."
        ),
    )
    parser.add_argument(
        "--disable_catch_all_none",
        action="store_true",
        help=(
            "Disable catch-all behavior for none. If set, only labels listed in "
            "--none_labels are mapped to none; all other labels become unknown."
        ),
    )
    parser.add_argument(
        "--require_pron_type_prs",
        action="store_true",
        default=False,
        help="Require PronType=Prs for candidate pronouns.",
    )
    parser.add_argument(
        "--accept_person2_for_formal",
        action="store_true",
        default=True,
        help="Treat Person=2 analyses of formal address forms as valid formal candidates.",
    )
    parser.add_argument(
        "--accept_person3_for_formal",
        action="store_true",
        default=True,
        help="Treat Person=3 analyses of formal address forms as valid formal candidates.",
    )
    parser.add_argument(
        "--single_text_variant_name",
        default="simple",
        help="Variant name to use when only one text column is analyzed.",
    )
    parser.add_argument(
        "--address_conflict_strategy",
        choices=["mixed", "formal", "informal", "none"],
        default="formal",
        help=(
            "How to label documents where both formal and informal evidence is found. "
            "mixed keeps a separate mixed label; formal prioritizes formal; "
            "informal prioritizes informal; none treats conflicts as no usable "
            "direct-address classification."
        ),
    )

    args = parser.parse_args()

    prediction_only = (
        args.simple_gold_col is None
        and args.normal_gold_col is None
    )

    if prediction_only:
        print("Running in prediction-only mode because no gold-label columns were provided.")
    else:
        print("Running in evaluation mode.")

    informal_labels = {x.strip().lower() for x in args.informal_labels}
    formal_labels = {x.strip().lower() for x in args.formal_labels}
    none_labels = (
        {x.strip().lower() for x in args.none_labels}
        if args.none_labels is not None
        else None
    )
    catch_all_none = not args.disable_catch_all_none

    output_dir = Path(args.output_folder)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_predictions_csv = output_dir / "document_predictions.csv"
    output_variant_summary_csv = output_dir / "variant_address_summary.csv"
    output_summary_json = output_dir / "evaluation_summary.json"
    output_subcorpus_csv = output_dir / "evaluation_by_subcorpus.csv"
    output_overall_csv = output_dir / "evaluation_overall.csv"
    output_metrics_long_csv = output_dir / "evaluation_metrics_long.csv"

    nlp = stanza.Pipeline(
        lang=args.language,
        processors="tokenize,mwt,pos",
        use_gpu=args.use_gpu,
        download_method=DownloadMethod.REUSE_RESOURCES,
    )

    input_dir = Path(args.input_folder)

    prediction_rows = []
    by_subcorpus = defaultdict(list)
    overall_rows = []

    for csv_file in sorted(input_dir.glob("*.csv")):
        subcorpus_id = csv_file.stem

        with csv_file.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)

            for row_index, row in enumerate(
                tqdm(reader, desc=f"Processing {csv_file.name}"),
                start=1,
            ):
                scraping_date = row.get(args.scraping_date_col)

                variants = [
                    {
                        "variant": args.single_text_variant_name,
                        "text_col": args.simple_text_col,
                        "url_col": args.simple_url_col,
                        "gold_col": args.simple_gold_col,
                    }
                ]

                if args.normal_text_col:
                    variants.append(
                        {
                            "variant": "normal",
                            "text_col": args.normal_text_col,
                            "url_col": args.normal_url_col,
                            "gold_col": args.normal_gold_col,
                        }
                    )

                for variant_cfg in variants:
                    text = row.get(variant_cfg["text_col"])
                    url = row.get(variant_cfg["url_col"])
                    gold_col = variant_cfg["gold_col"]
                    gold_raw = row.get(gold_col) if gold_col is not None else None
                    variant = variant_cfg["variant"]

                    if not text:
                        continue

                    gold_label = None
                    if not prediction_only:
                        gold_label = normalize_gold_label(
                            gold_raw,
                            informal_labels=informal_labels,
                            formal_labels=formal_labels,
                            none_labels=none_labels,
                            catch_all_none=catch_all_none,
                        )

                    doc = nlp(text)
                    prediction = predict_document_label(
                        doc=doc,
                        formal_surface_forms=set(args.formal_surface_forms),
                        informal_surface_forms=set(args.informal_surface_forms),
                        require_pron_type_prs=args.require_pron_type_prs,
                        accept_person2_for_formal=args.accept_person2_for_formal,
                        accept_person3_for_formal=args.accept_person3_for_formal,
                        address_conflict_strategy=args.address_conflict_strategy,
                    )

                    pred_label = prediction.label
                    doc_id = (
                        f"{url}#{variant}"
                        if url
                        else f"{subcorpus_id}#row-{row_index}#{variant}"
                    )

                    record = {
                        "doc_id": doc_id,
                        "subcorpus_id": subcorpus_id,
                        "row_index": row_index,
                        "variant": variant,
                        "scraping_date": scraping_date,
                        "text": text,
                        "gold_raw": gold_raw,
                        "gold_label": gold_label,
                        "pred_label": pred_label,
                        "has_address": int(pred_label != "none"),
                        "has_t_sg": int(prediction.has_t_sg),
                        "has_t_pl": int(prediction.has_t_pl),
                        "has_sie": int(prediction.has_sie),
                        "is_correct": (
                            None
                            if prediction_only
                            else int(gold_label == pred_label)
                        ),
                    }

                    prediction_rows.append(record)
                    by_subcorpus[subcorpus_id].append(record)
                    overall_rows.append(record)

    predictions_df = pd.DataFrame(prediction_rows)

    predictions_df.to_csv(
        output_predictions_csv,
        index=False,
        encoding="utf-8-sig",
    )

    variant_summary = build_variant_summary(predictions_df)
    variant_summary.to_csv(
        output_variant_summary_csv,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nVariant summary:")
    print(variant_summary.to_string(index=False))
    print(f"\nSaved predictions to: {output_predictions_csv}")
    print(f"Saved variant summary to: {output_variant_summary_csv}")

    if prediction_only:
        return

    summary_json = {
        "subcorpus_ids": sorted(list(by_subcorpus.keys())),
        "subcorpora": {},
        "overall": {},
    }

    subcorpus_summary_rows = []
    long_metric_rows = []

    for subcorpus_id in sorted(by_subcorpus.keys()):
        rows = by_subcorpus[subcorpus_id]
        y_true = [r["gold_label"] for r in rows]
        y_pred = [r["pred_label"] for r in rows]

        metrics = compute_classification_metrics(
            y_true,
            y_pred,
            labels=("none", "informal", "formal"),
        )

        summary_json["subcorpora"][subcorpus_id] = {
            "n_docs_total": len(rows),
            **metrics,
        }

        subcorpus_summary_rows.append(
            {
                "subcorpus_id": subcorpus_id,
                "n_docs_total": len(rows),
                "n_eval_docs": metrics["n_eval_docs"],
                "none_precision": metrics["per_label"].get("none", {}).get("precision"),
                "none_recall": metrics["per_label"].get("none", {}).get("recall"),
                "none_f1": metrics["per_label"].get("none", {}).get("f1"),
                "informal_precision": metrics["per_label"].get("informal", {}).get("precision"),
                "informal_recall": metrics["per_label"].get("informal", {}).get("recall"),
                "informal_f1": metrics["per_label"].get("informal", {}).get("f1"),
                "formal_precision": metrics["per_label"].get("formal", {}).get("precision"),
                "formal_recall": metrics["per_label"].get("formal", {}).get("recall"),
                "formal_f1": metrics["per_label"].get("formal", {}).get("f1"),
                "overall_precision": metrics["overall"]["precision"],
                "overall_recall": metrics["overall"]["recall"],
                "overall_macro_f1": metrics["overall"]["macro_f1"],
            }
        )

        long_metric_rows.extend(metrics_to_long_rows(metrics, subcorpus_id))

    pd.DataFrame(subcorpus_summary_rows).to_csv(
        output_subcorpus_csv,
        index=False,
        encoding="utf-8-sig",
    )

    overall_true = [r["gold_label"] for r in overall_rows]
    overall_pred = [r["pred_label"] for r in overall_rows]
    overall_metrics = compute_classification_metrics(
        overall_true,
        overall_pred,
        labels=("none", "informal", "formal"),
    )

    summary_json["overall"] = {
        "n_docs_total": len(overall_rows),
        **overall_metrics,
    }

    pd.DataFrame(
        [
            {
                "n_docs_total": len(overall_rows),
                "n_eval_docs": overall_metrics["n_eval_docs"],
                "none_precision": overall_metrics["per_label"].get("none", {}).get("precision"),
                "none_recall": overall_metrics["per_label"].get("none", {}).get("recall"),
                "none_f1": overall_metrics["per_label"].get("none", {}).get("f1"),
                "informal_precision": overall_metrics["per_label"].get("informal", {}).get("precision"),
                "informal_recall": overall_metrics["per_label"].get("informal", {}).get("recall"),
                "informal_f1": overall_metrics["per_label"].get("informal", {}).get("f1"),
                "formal_precision": overall_metrics["per_label"].get("formal", {}).get("precision"),
                "formal_recall": overall_metrics["per_label"].get("formal", {}).get("recall"),
                "formal_f1": overall_metrics["per_label"].get("formal", {}).get("f1"),
                "overall_precision": overall_metrics["overall"]["precision"],
                "overall_recall": overall_metrics["overall"]["recall"],
                "overall_macro_f1": overall_metrics["overall"]["macro_f1"],
            }
        ]
    ).to_csv(
        output_overall_csv,
        index=False,
        encoding="utf-8-sig",
    )

    long_metric_rows.extend(metrics_to_long_rows(overall_metrics, "overall"))
    pd.DataFrame(long_metric_rows).to_csv(
        output_metrics_long_csv,
        index=False,
        encoding="utf-8-sig",
    )

    with output_summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary_json, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()