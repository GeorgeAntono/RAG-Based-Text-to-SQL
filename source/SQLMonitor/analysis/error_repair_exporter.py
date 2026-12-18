import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------
# LaTeX export helpers for repair tables
# ---------------------------------------------------------------------

LATEX_PIPELINE_ORDER = [
    "DOCRAG",
    "DOCRAG with Context Augmentation",
    "DOCRAG with Entity Augmentation",
    "DOCRAG with Context and Entity Augmentation",
    "Entity Level RAG Fusion",
]

LATEX_PIPELINE_LABELS = {
    "DOCRAG": "DOCRAG",
    "DOCRAG with Context Augmentation": "DOCRAG Context-Level",
    "DOCRAG with Entity Augmentation": "DOCRAG Entity-Level",
    "DOCRAG with Context and Entity Augmentation": "DOCRAG Both-Level",
    "Entity Level RAG Fusion": "Entity-Level RAG Fusion",
}

LATEX_PIPELINE_ALIASES = {
    "docrag": "DOCRAG",
    "docaug_desc": "DOCRAG with Context Augmentation",
    "docaug_entity": "DOCRAG with Entity Augmentation",
    "docaug_context_entity": "DOCRAG with Context and Entity Augmentation",
    "ragfusion_entity": "Entity Level RAG Fusion",
}

LATEX_METHOD_LABELS = {
    "DIN-SQL Gentle": "Gentle",
    "DIN-SQL Generic": "Generic",
    "ScriptSmith": "ScriptSmith",
    "RISR": "RISR",
}

LATEX_ERROR_BUCKET_LABELS = {
    "semantic_error": "Semantic error",
    "Semantic error": "Semantic error",
    "syntax_error": "Syntax error",
    "Syntax error": "Syntax error",
    "schema_error": "Schema error",
    "logic_error": "Logic error",
    "convention_error": "Convention error",
    "unclassified_error": "Needs review",
    "cross_db_mixing_error": "Cross-DB mixing error",
    "Cross-DB mixing error": "Cross-DB mixing error",
    "retrieval_error": "Retrieval error (schema grounding error)",
    "Retrieval error: schema grounding error": "Retrieval error (schema grounding error)",
    "Retrieval error (schema grounding error)": "Retrieval error (schema grounding error)",
    "retrieval_generation_error": "Retrieval-generation error",
    "Retrieval-generation error": "Retrieval-generation error",
    "no_error": "No error",
    "No error": "No error",
    "Unknown": "Unknown",
}


def latex_escape(value) -> str:
    """Escape LaTeX-sensitive characters in normal text."""
    if pd.isna(value):
        return ""

    text = str(value)

    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    return text


def normalize_split(value) -> str:
    return str(value).strip().upper()


def normalize_method(value: str) -> str:
    """Make method names robust to small naming differences."""
    method = str(value).strip()

    lower = method.lower()

    if "din" in lower and "gentle" in lower:
        return "DIN-SQL Gentle"

    if "din" in lower and "generic" in lower:
        return "DIN-SQL Generic"

    if "scriptsmith" in lower:
        return "ScriptSmith"

    if "risr" in lower:
        return "RISR"

    return method


def normalize_rag_type(value: str) -> str:
    """Normalize experiment directory names and display names to one key."""
    rag_type = str(value).strip()
    return LATEX_PIPELINE_ALIASES.get(rag_type, rag_type)


LATEX_ERROR_BUCKET_H_CODE_LABELS = {
    "retrieval_error": "H2",
    "Retrieval error: schema grounding error": "H2",
    "Retrieval error (schema grounding error)": "H2",
    "retrieval_generation_error": "H3",
    "Retrieval-generation error": "H3",
}


def pretty_error_bucket(bucket: str, use_h_codes: bool = False) -> str:
    """Convert internal error bucket names into thesis-readable labels."""
    if pd.isna(bucket):
        return "Unknown"

    bucket = str(bucket).strip()

    if bucket in ["", "nan", "None", "<NA>"]:
        return "Unknown"

    if use_h_codes and bucket in LATEX_ERROR_BUCKET_H_CODE_LABELS:
        return LATEX_ERROR_BUCKET_H_CODE_LABELS[bucket]

    return LATEX_ERROR_BUCKET_LABELS.get(
        bucket,
        bucket.replace("_", " ").strip().capitalize()
    )


def format_shortstack(fixed_cases: int, total_cases: int, bold: bool = False) -> str:
    if total_cases == 0:
        return r"\shortstack{--}"

    pct = fixed_cases / total_cases * 100
    pct_text = f"{pct:.2f}\\%"

    if bold:
        pct_text = rf"\textbf{{{pct_text}}}"

    return rf"\shortstack{{{fixed_cases} / {total_cases} \\ ({pct_text})}}"


def prepare_latex_repair_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["selected_split"] = out["selected_split"].apply(normalize_split)
    out["method"] = out["method"].apply(normalize_method)
    out["rag_type"] = out["rag_type"].apply(normalize_rag_type)

    if "initial_error_bucket" in out.columns:
        out["initial_error_bucket"] = (
            out["initial_error_bucket"]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
        )

        out.loc[
            out["initial_error_bucket"].isin(["", "nan", "None", "<NA>"]),
            "initial_error_bucket"
        ] = "Unknown"

    return out





def build_dinsql_combined_latex_table(df: pd.DataFrame) -> str:
    """
    Builds:
    DIN-SQL Repair Performance for Gentle and Generic Prompts

    Columns:
    Pipeline | DEV Gentle | DEV Generic | TEST Gentle | TEST Generic
    """
    work = prepare_latex_repair_df(df)

    work = work[
        work["method"].isin(["DIN-SQL Gentle", "DIN-SQL Generic"])
        & work["selected_split"].isin(["DEV", "TEST"])
    ].copy()

    summary = (
        work
        .groupby(["rag_type", "selected_split", "method"])
        .agg(
            fixed_cases=("fixed", "sum"),
            total_cases=("idx", "count"),
        )
        .reset_index()
    )

    # Bold best percentage per split/method column.
    summary["repair_pct"] = (
        summary["fixed_cases"] / summary["total_cases"] * 100
    )

    best_lookup = {}
    for split_name in ["DEV", "TEST"]:
        for method_name in ["DIN-SQL Gentle", "DIN-SQL Generic"]:
            subset = summary[
                (summary["selected_split"] == split_name)
                & (summary["method"] == method_name)
            ]

            if subset.empty:
                continue

            best_lookup[(split_name, method_name)] = subset["repair_pct"].max()

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{DIN-SQL Repair Performance for Gentle and Generic Prompts}",
        r"\label{tab:dinsql_repair_combined}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Pipeline Configuration}",
        r"& \multicolumn{2}{c}{\textbf{DEV}}",
        r"& \multicolumn{2}{c}{\textbf{TEST}} \\",
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}",
        r" & \textbf{Gentle} & \textbf{Generic} & \textbf{Gentle} & \textbf{Generic} \\",
        r"\midrule",
        "",
    ]

    for rag_type in LATEX_PIPELINE_ORDER:
        display_name = LATEX_PIPELINE_LABELS.get(rag_type, rag_type)

        row_cells = [latex_escape(display_name)]

        for split_name in ["DEV", "TEST"]:
            for method_name in ["DIN-SQL Gentle", "DIN-SQL Generic"]:
                row = summary[
                    (summary["rag_type"] == rag_type)
                    & (summary["selected_split"] == split_name)
                    & (summary["method"] == method_name)
                ]

                if row.empty:
                    row_cells.append(r"\shortstack{--}")
                    continue

                fixed_cases = int(row.iloc[0]["fixed_cases"])
                total_cases = int(row.iloc[0]["total_cases"])
                pct = float(row.iloc[0]["repair_pct"])

                best_pct = best_lookup.get((split_name, method_name))
                is_best = best_pct is not None and abs(pct - best_pct) < 1e-9

                row_cells.append(
                    format_shortstack(
                        fixed_cases=fixed_cases,
                        total_cases=total_cases,
                        bold=is_best,
                    )
                )

        lines.append(" & ".join(row_cells) + r" \\")
        lines.append("")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    return "\n".join(lines)


def build_single_method_repair_performance_latex_table(
    df: pd.DataFrame,
    method_name: str,
    caption: str,
    label: str,
) -> str:
    """
    Builds a one-method repair performance table.

    Columns:
    Pipeline | DEV | TEST
    """
    work = prepare_latex_repair_df(df)

    work = work[
        (work["method"] == method_name)
        & work["selected_split"].isin(["DEV", "TEST"])
    ].copy()

    summary = (
        work
        .groupby(["rag_type", "selected_split"])
        .agg(
            fixed_cases=("fixed", "sum"),
            total_cases=("idx", "count"),
        )
        .reset_index()
    )

    summary["repair_pct"] = (
        summary["fixed_cases"] / summary["total_cases"] * 100
    )

    best_lookup = {}
    for split_name in ["DEV", "TEST"]:
        subset = summary[summary["selected_split"] == split_name]

        if subset.empty:
            continue

        best_lookup[split_name] = subset["repair_pct"].max()

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        rf"\caption{{{latex_escape(caption)}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"\textbf{Pipeline Configuration} & \textbf{DEV} & \textbf{TEST} \\",
        r"\midrule",
        "",
    ]

    for rag_type in LATEX_PIPELINE_ORDER:
        display_name = LATEX_PIPELINE_LABELS.get(rag_type, rag_type)

        row_cells = [latex_escape(display_name)]

        for split_name in ["DEV", "TEST"]:
            row = summary[
                (summary["rag_type"] == rag_type)
                & (summary["selected_split"] == split_name)
            ]

            if row.empty:
                row_cells.append(r"\shortstack{--}")
                continue

            fixed_cases = int(row.iloc[0]["fixed_cases"])
            total_cases = int(row.iloc[0]["total_cases"])
            pct = float(row.iloc[0]["repair_pct"])

            best_pct = best_lookup.get(split_name)
            is_best = best_pct is not None and abs(pct - best_pct) < 1e-9

            row_cells.append(
                format_shortstack(
                    fixed_cases=fixed_cases,
                    total_cases=total_cases,
                    bold=is_best,
                )
            )

        lines.append(" & ".join(row_cells) + r" \\")
        lines.append("")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    return "\n".join(lines)


def build_error_breakdown_latex_table(
    df: pd.DataFrame,
    method_name: str,
    caption: str,
    label: str,
) -> str:
    """
    Builds an error-bucket breakdown table for one method.

    Example method_name:
    - DIN-SQL Generic
    - DIN-SQL Gentle
    - ScriptSmith
    - RISR
    """
    work = prepare_latex_repair_df(df)

    work = work[
        (work["method"] == method_name)
        & work["selected_split"].isin(["DEV", "TEST"])
    ].copy()

    if work.empty:
        return f"% No rows found for method: {method_name}"

    grouped = (
        work
        .groupby(["rag_type", "selected_split", "initial_error_bucket"])
        .agg(
            fixed_cases=("fixed", "sum"),
            total_cases=("idx", "count"),
        )
        .reset_index()
    )

    def format_breakdown(rag_type: str, split_name: str) -> str:
        subset = grouped[
            (grouped["rag_type"] == rag_type)
            & (grouped["selected_split"] == split_name)
        ].copy()

        if subset.empty:
            return "--"

        subset["pretty_bucket"] = subset["initial_error_bucket"].apply(
            lambda value: pretty_error_bucket(value, use_h_codes=True)
        )

        # Stable, thesis-friendly ordering.
        order = {
            "Syntax error": 1,
            "Schema error": 2,
            "Logic error": 3,
            "Convention error": 4,
            "Semantic error": 5,
            "Cross-DB mixing error": 6,
            "H2": 7,
            "H3": 8,
            "Needs review": 9,
            "Unknown": 99,
        }

        subset["sort_key"] = subset["pretty_bucket"].map(order).fillna(50)

        parts = []

        for _, row in subset.sort_values(["sort_key", "pretty_bucket"]).iterrows():
            bucket_label = latex_escape(row["pretty_bucket"])
            fixed_cases = int(row["fixed_cases"])
            total_cases = int(row["total_cases"])

            parts.append(f"{bucket_label}: {fixed_cases}/{total_cases}")

        return ", ".join(parts)

    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\footnotesize",
        rf"\caption{{{latex_escape(caption)}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{l p{4.8cm} p{4.8cm}}",
        r"\toprule",
        r"\textbf{Pipeline} & \textbf{DEV Error Breakdown} & \textbf{TEST Error Breakdown} \\",
        r"\midrule",
        "",
    ]

    for rag_type in LATEX_PIPELINE_ORDER:
        display_name = LATEX_PIPELINE_LABELS.get(rag_type, rag_type)

        dev_breakdown = format_breakdown(rag_type, "DEV")
        test_breakdown = format_breakdown(rag_type, "TEST")

        lines.append(
            f"{latex_escape(display_name)}\n"
            f"& {dev_breakdown}\n"
            f"& {test_breakdown} \\\\"
        )
        lines.append("")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    return "\n".join(lines)


def build_all_error_repair_latex_exports(df: pd.DataFrame) -> dict[str, str]:
    return {
        "dinsql_repair_combined.tex": build_dinsql_combined_latex_table(df),

        "scriptsmith_repair_combined.tex": build_single_method_repair_performance_latex_table(
            df=df,
            method_name="ScriptSmith",
            caption="ScriptSmith Repair Performance",
            label="tab:scriptsmith_repair_combined",
        ),

        "risr_repair_combined.tex": build_single_method_repair_performance_latex_table(
            df=df,
            method_name="RISR",
            caption="RISR Repair Performance",
            label="tab:risr_repair_combined",
        ),

        "dinsql_gentle_breakdown.tex": build_error_breakdown_latex_table(
            df=df,
            method_name="DIN-SQL Gentle",
            caption="DIN-SQL Gentle Repair: Error Type Breakdown by Pipeline",
            label="tab:dinsql_gentle_combined_breakdown",
        ),

        "dinsql_generic_breakdown.tex": build_error_breakdown_latex_table(
            df=df,
            method_name="DIN-SQL Generic",
            caption="DIN-SQL Generic Repair: Error Type Breakdown by Pipeline",
            label="tab:dinsql_generic_combined_breakdown",
        ),

        "scriptsmith_breakdown.tex": build_error_breakdown_latex_table(
            df=df,
            method_name="ScriptSmith",
            caption="ScriptSmith Repair: Error Type Breakdown by Pipeline",
            label="tab:scriptsmith_combined_breakdown",
        ),

        "risr_breakdown.tex": build_error_breakdown_latex_table(
            df=df,
            method_name="RISR",
            caption="RISR Repair: Error Type Breakdown by Pipeline",
            label="tab:risr_combined_breakdown",
        ),
    }

# ---------------------------------------------------------------------
# LaTeX table export
# ---------------------------------------------------------------------

