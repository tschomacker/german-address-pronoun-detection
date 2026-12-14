from __future__ import annotations

import argparse
from pathlib import Path
from typing import Final

import matplotlib.pyplot as plt
import pandas as pd


OUTPUT_GROUPED_SUMMARY_CSV: Final[str] = "form_of_address_summary_grouped.csv"
OUTPUT_UNFOLDED_SUMMARY_CSV: Final[str] = "form_of_address_summary_unfolded.csv"
OUTPUT_STACKED_BAR_COLOR: Final[str] = "form_of_address_stacked_bar_color.png"
OUTPUT_STACKED_BAR_BW: Final[str] = "form_of_address_stacked_bar_bw.png"

COLUMN: Final[str] = "Form of address"

CATEGORY_MAP: Final[dict[str, str]] = {
    "none": "No direct address",
    "uncertain": "No direct address",
    "informal": "Informal",
    "informal (plural)": "Informal",
    "formal": "Formal",
    "formal (indirect)": "Formal",
    "(formal)": "Formal",
    "(formal) indirect": "Formal",
}

GROUP_ORDER: Final[list[str]] = [
    "No direct address",
    "Informal",
    "Formal",
    "Unmapped / missing",
]


def normalize_raw_value(value: object) -> str:
    """Normalize raw annotation values for stable counting and display."""
    if pd.isna(value) or str(value).strip() == "":
        return "Unmapped / missing"

    return str(value).strip().lower()


def normalize_group(value: object) -> str:
    """Map a raw annotation value to the desired grouped category."""
    raw_value = normalize_raw_value(value)

    if raw_value == "Unmapped / missing":
        return "Unmapped / missing"

    return CATEGORY_MAP.get(raw_value, f"Unmapped: {raw_value}")


def read_csv_files(input_dir: Path) -> pd.DataFrame:
    """Read and concatenate all CSV files from input_dir."""
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")

    csv_files = sorted(input_dir.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in directory: {input_dir}")

    frames: list[pd.DataFrame] = []
    skipped_files: list[Path] = []

    for csv_file in csv_files:
        df = pd.read_csv(csv_file, encoding="utf-8-sig")

        if COLUMN not in df.columns:
            skipped_files.append(csv_file)
            continue

        df = df.copy()
        df["source_file"] = csv_file.name
        frames.append(df)

    if not frames:
        skipped = "\n".join(f"- {path.name}" for path in skipped_files)
        raise ValueError(
            f"None of the CSV files contains the required column '{COLUMN}'.\n"
            f"Skipped files:\n{skipped}"
        )

    if skipped_files:
        print("Skipped CSV files without the required column:")
        for path in skipped_files:
            print(f"- {path.name}")
        print()

    return pd.concat(frames, ignore_index=True)


def prepare_address_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add normalized raw and grouped address columns."""
    if COLUMN not in df.columns:
        available = ", ".join(df.columns)
        raise ValueError(f"Column '{COLUMN}' not found. Available columns: {available}")

    result = df.copy()
    result["form_of_address_raw"] = result[COLUMN].apply(normalize_raw_value)
    result["form_of_address_grouped"] = result[COLUMN].apply(normalize_group)

    return result


def sort_grouped_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """Sort grouped categories in a stable, readable order."""
    order = {category: index for index, category in enumerate(GROUP_ORDER)}

    return summary.sort_values(
        by="category",
        key=lambda s: s.map(lambda value: order.get(value, len(order))),
    ).reset_index(drop=True)


def build_grouped_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Create count and percentage summary for grouped address categories."""
    counts = df["form_of_address_grouped"].value_counts(dropna=False)
    total = int(counts.sum())

    summary = (
        counts.rename_axis("category")
        .reset_index(name="count")
        .assign(percentage=lambda x: (x["count"] / total * 100).round(2))
    )

    return sort_grouped_summary(summary)


def build_unfolded_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Create count and percentage summary for raw values nested under grouped categories."""
    total = len(df)

    summary = (
        df.groupby(["form_of_address_grouped", "form_of_address_raw"], dropna=False)
        .size()
        .reset_index(name="count")
        .rename(
            columns={
                "form_of_address_grouped": "category",
                "form_of_address_raw": "raw_value",
            }
        )
        .assign(percentage=lambda x: (x["count"] / total * 100).round(2))
    )

    group_order = {category: index for index, category in enumerate(GROUP_ORDER)}

    summary = summary.sort_values(
        by=["category", "count", "raw_value"],
        ascending=[True, False, True],
        key=lambda s: (
            s.map(lambda value: group_order.get(value, len(group_order)))
            if s.name == "category"
            else s
        ),
    ).reset_index(drop=True)

    return summary


def build_plot_table(unfolded_summary: pd.DataFrame) -> pd.DataFrame:
    """Create a wide table for stacked horizontal bar plotting."""
    plot_table = unfolded_summary.pivot_table(
        index="category",
        columns="raw_value",
        values="count",
        aggfunc="sum",
        fill_value=0,
    )

    available_groups = [group for group in GROUP_ORDER if group in plot_table.index]
    remaining_groups = [
        group for group in plot_table.index
        if group not in available_groups
    ]
    plot_table = plot_table.loc[available_groups + remaining_groups]

    column_order = (
        unfolded_summary.sort_values(
            by=["category", "count", "raw_value"],
            ascending=[True, False, True],
        )["raw_value"]
        .drop_duplicates()
        .tolist()
    )

    return plot_table[column_order]


def make_stacked_bar_chart(
    unfolded_summary: pd.DataFrame,
    grouped_summary: pd.DataFrame,
    output_path: Path,
    *,
    black_and_white: bool,
) -> None:
    """Save a stacked horizontal bar chart with grouped and unfolded values."""
    plot_table = build_plot_table(unfolded_summary)
    total = int(grouped_summary["count"].sum())

    raw_label_stats = unfolded_summary.groupby("raw_value", as_index=True).agg(
    count=("count", "sum")
    )
    raw_label_stats["percentage"] = (
        raw_label_stats["count"] / total * 100
    ).round(2)

    fig_height = max(4.8, 0.65 * len(plot_table.index) + 2.2)
    fig, ax = plt.subplots(figsize=(10, fig_height))

    left = pd.Series(0, index=plot_table.index, dtype=float)

    color_cycle = list(plt.rcParams["axes.prop_cycle"].by_key()["color"])
    hatch_cycle = ["", "///", "\\\\\\", "...", "xxx", "++", "oo", "**", "--", "||"]
    #gray_values = ["0.15", "0.35", "0.55", "0.75", "0.90"]
    gray_values = ["1", "1", "1", "1", "1"]

    for index, raw_value in enumerate(plot_table.columns):
        counts = plot_table[raw_value]

        if black_and_white:
            color = gray_values[index % len(gray_values)]
            hatch = hatch_cycle[index % len(hatch_cycle)]
            edgecolor = "black"
        else:
            color = color_cycle[index % len(color_cycle)]
            hatch = None
            edgecolor = "white"

        raw_count = int(raw_label_stats.loc[raw_value, "count"])
        raw_percentage = float(raw_label_stats.loc[raw_value, "percentage"])
        legend_label = f"{raw_value}: {raw_count} ({raw_percentage:.2f}%)"

        ax.barh(
            y=plot_table.index,
            width=counts,
            left=left,
            label=legend_label,
            color=color,
            edgecolor=edgecolor,
            linewidth=0.8,
            hatch=hatch,
        )

        left = left + counts

    group_counts = grouped_summary.set_index("category")["count"].to_dict()
    group_percentages = grouped_summary.set_index("category")["percentage"].to_dict()

    for y_position, category in enumerate(plot_table.index):
        count = int(group_counts.get(category, 0))
        percentage = float(group_percentages.get(category, 0.0))

        ax.text(
            count + max(total * 0.01, 0.5),
            y_position,
            f"{count} ({percentage:.2f}%)",
            va="center",
            fontsize=9,
        )

    ax.set_title(f"n = {total}")
    ax.set_xlabel("Number of documents")
    ax.set_ylabel("")
    ax.set_xlim(0, max(total, int(plot_table.sum(axis=1).max())) * 1.18)
    ax.invert_yaxis()

    ax.legend(
        loc="center right",
        #bbox_to_anchor=(0.5, -1.1),
        ncol=3,
        frameon=True,
    )

    ax.grid(axis="x", linestyle=":", linewidth=0.8, alpha=0.7)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read all CSV files from a directory, summarize the 'Form of address' "
            "column, and save grouped and unfolded summaries plus stacked bar charts."
        )
    )
    parser.add_argument(
        "input_dir",
        type=Path,
        help="Directory containing the CSV files to analyze.",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default=None,
        help="Directory for output files. Defaults to the input directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_dir = args.input_dir.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else input_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    df = read_csv_files(input_dir)
    df = prepare_address_columns(df)

    grouped_summary = build_grouped_summary(df)
    unfolded_summary = build_unfolded_summary(df)

    output_grouped_summary_csv = output_dir / OUTPUT_GROUPED_SUMMARY_CSV
    output_unfolded_summary_csv = output_dir / OUTPUT_UNFOLDED_SUMMARY_CSV
    output_stacked_bar_color = output_dir / OUTPUT_STACKED_BAR_COLOR
    output_stacked_bar_bw = output_dir / OUTPUT_STACKED_BAR_BW

    grouped_summary.to_csv(
        output_grouped_summary_csv,
        index=False,
        encoding="utf-8-sig",
    )
    unfolded_summary.to_csv(
        output_unfolded_summary_csv,
        index=False,
        encoding="utf-8-sig",
    )

    make_stacked_bar_chart(
        unfolded_summary=unfolded_summary,
        grouped_summary=grouped_summary,
        output_path=output_stacked_bar_color,
        black_and_white=False,
    )
    make_stacked_bar_chart(
        unfolded_summary=unfolded_summary,
        grouped_summary=grouped_summary,
        output_path=output_stacked_bar_bw,
        black_and_white=True,
    )

    print("Grouped summary:")
    print(grouped_summary.to_string(index=False))

    print("\nUnfolded summary:")
    print(unfolded_summary.to_string(index=False))

    print(f"\nRead rows from CSV files in: {input_dir}")
    print(f"Saved grouped summary to: {output_grouped_summary_csv}")
    print(f"Saved unfolded summary to: {output_unfolded_summary_csv}")
    print(f"Saved colored stacked bar chart to: {output_stacked_bar_color}")
    print(f"Saved black and white stacked bar chart to: {output_stacked_bar_bw}")


if __name__ == "__main__":
    main()