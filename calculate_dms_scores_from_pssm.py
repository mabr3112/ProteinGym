#!/usr/bin/env python3
"""Calculate ProteinGym DMS metrics from a probability PSSM."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import matthews_corrcoef, roc_auc_score


AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_SET = frozenset(AA_ALPHABET)
PathLike = Union[str, Path]
_MUTATION_RE = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])$")


def _load_pssm(pssm_path: PathLike) -> tuple[pd.DataFrame, pd.Series | None]:
    """Load a one-indexed, probability-valued PSSM from delimited text."""
    pssm = pd.read_csv(pssm_path, sep=None, engine="python")
    pssm.columns = [str(column).strip() for column in pssm.columns]

    column_lookup = {column.lower(): column for column in pssm.columns}
    if "position" not in column_lookup:
        raise ValueError("PSSM must contain a 'position' column")
    if pssm.empty:
        raise ValueError("PSSM contains no positions")

    position_column = column_lookup["position"]
    aa_columns: dict[str, str] = {}
    for column in pssm.columns:
        aa = column.upper()
        if aa in AA_SET:
            if aa in aa_columns:
                raise ValueError(f"PSSM contains duplicate amino-acid column {aa}")
            aa_columns[aa] = column
    missing_aa = [aa for aa in AA_ALPHABET if aa not in aa_columns]
    if missing_aa:
        raise ValueError(f"PSSM is missing amino-acid columns: {', '.join(missing_aa)}")

    positions = pd.to_numeric(pssm[position_column], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(positions).all() or not np.equal(positions, np.floor(positions)).all():
        raise ValueError("PSSM positions must be finite integers")
    positions = positions.astype(int)
    if (positions < 1).any() or len(np.unique(positions)) != len(positions):
        raise ValueError("PSSM positions must be unique and one-indexed")

    probabilities = pssm[[aa_columns[aa] for aa in AA_ALPHABET]].apply(
        pd.to_numeric, errors="raise"
    )
    probabilities.columns = list(AA_ALPHABET)
    probability_values = probabilities.to_numpy(dtype=float)
    if not np.isfinite(probability_values).all() or (probability_values < 0).any():
        raise ValueError("PSSM probabilities must be finite and non-negative")

    row_sums = probability_values.sum(axis=1)
    if (row_sums <= 0).any():
        raise ValueError("Every PSSM row must contain at least one positive probability")
    probabilities = pd.DataFrame(probability_values, index=positions, columns=list(AA_ALPHABET))

    query_aa = None
    reference_columns = [
        column_lookup[name] for name in ("query_aa", "reference_aa") if name in column_lookup
    ]
    if len(reference_columns) > 1:
        raise ValueError("PSSM must not contain both 'query_aa' and 'reference_aa'")
    if reference_columns:
        query_values = pssm[reference_columns[0]].astype(str).str.strip().str.upper()
        invalid = ~query_values.isin(list(AA_ALPHABET))
        if invalid.any():
            bad_positions = positions[invalid.to_numpy()].tolist()
            raise ValueError(f"Invalid query_aa values at PSSM positions: {bad_positions}")
        query_aa = pd.Series(query_values.to_numpy(), index=positions)

    return probabilities, query_aa


def _score_variants(
    mutants: pd.Series,
    probabilities: pd.DataFrame,
    query_aa: pd.Series | None,
) -> np.ndarray:
    """Convert ProteinGym mutation strings to additive log-odds scores."""
    smallest_probability = np.finfo(float).tiny
    single_mutation_scores: dict[str, float] = {}

    def score_single_mutation(mutation: str) -> float:
        if mutation in single_mutation_scores:
            return single_mutation_scores[mutation]

        match = _MUTATION_RE.fullmatch(mutation)
        if match is None:
            raise ValueError(f"Invalid substitution: {mutation!r}")

        wt_aa, position_text, mutant_aa = match.groups()
        position = int(position_text)
        if position not in probabilities.index:
            raise ValueError(f"PSSM does not contain mutated position {position}")
        if query_aa is not None and query_aa.at[position] != wt_aa:
            raise ValueError(
                f"Wild-type mismatch at position {position}: "
                f"DMS has {wt_aa}, PSSM has {query_aa.at[position]}"
            )

        wt_probability = max(float(probabilities.at[position, wt_aa]), smallest_probability)
        mutant_probability = max(
            float(probabilities.at[position, mutant_aa]), smallest_probability
        )
        score = float(np.log(mutant_probability) - np.log(wt_probability))
        single_mutation_scores[mutation] = score
        return score

    def score_variant(mutant: object) -> float:
        if not isinstance(mutant, str) or not mutant:
            raise ValueError(f"Invalid mutant value: {mutant!r}")
        return sum(score_single_mutation(mutation) for mutation in mutant.split(":"))

    return mutants.map(score_variant).to_numpy(dtype=float)


def _ndcg_top_10_percent(true_scores: np.ndarray, predicted_scores: np.ndarray) -> float:
    """Match ProteinGym's top-10% NDCG calculation."""
    score_range = true_scores.max() - true_scores.min()
    if score_range == 0:
        return float("nan")

    gains = (true_scores - true_scores.min()) / score_range
    k = int(np.floor(len(true_scores) * 0.10))
    if k == 0:
        return 0.0

    predicted_ranks = np.argsort(np.argsort(-predicted_scores)) + 1
    selected = predicted_ranks <= k
    selected_ranks = predicted_ranks[selected]
    selected_gains = gains[selected]
    nonzero = selected_gains != 0
    dcg = np.sum(selected_gains[nonzero] / np.log2(selected_ranks[nonzero] + 1))

    ideal_ranks = np.argsort(np.argsort(-gains)) + 1
    ideal_selected = ideal_ranks <= k
    ideal_selected_ranks = ideal_ranks[ideal_selected]
    ideal_selected_gains = gains[ideal_selected]
    ideal_nonzero = ideal_selected_gains != 0
    idcg = np.sum(
        ideal_selected_gains[ideal_nonzero]
        / np.log2(ideal_selected_ranks[ideal_nonzero] + 1)
    )
    return float(dcg / idcg) if idcg > 0 else 0.0


def _top_10_percent_recall(true_scores: np.ndarray, predicted_scores: np.ndarray) -> float:
    """Calculate recall between the true and predicted top deciles."""
    true_top = true_scores >= np.percentile(true_scores, 90)
    predicted_top = predicted_scores >= np.percentile(predicted_scores, 90)
    return float(np.sum(true_top & predicted_top) / np.sum(true_top))


def calculate_dms_scores_from_pssm(
    pssm: PathLike,
    dms_ds: PathLike,
    output_csv: PathLike | None = None,
) -> dict[str, float]:
    """Calculate five ProteinGym metrics for one substitution DMS dataset.

    The PSSM must be delimited text with a one-indexed ``position`` column,
    optional ``query_aa`` or ``reference_aa`` column, and one column for each
    canonical amino acid. Values must be non-negative. Each row may contain
    probabilities or proportional probability weights because row-wise scaling
    cancels in the mutant-versus-WT log odds.

    The returned dictionary can be consumed directly by another Python script.
    If ``output_csv`` is supplied, the same values are written as one CSV row.
    """
    pssm_path = Path(pssm)
    dms_path = Path(dms_ds)
    probabilities, query_aa = _load_pssm(pssm_path)

    dms = pd.read_csv(dms_path)
    required_columns = {"mutant", "DMS_score", "DMS_score_bin"}
    missing_columns = sorted(required_columns.difference(dms.columns))
    if missing_columns:
        raise ValueError(f"DMS dataset is missing columns: {', '.join(missing_columns)}")
    if dms.empty:
        raise ValueError("DMS dataset contains no variants")

    true_scores = pd.to_numeric(dms["DMS_score"], errors="raise").to_numpy(dtype=float)
    true_bin_values = pd.to_numeric(dms["DMS_score_bin"], errors="raise").to_numpy(
        dtype=float
    )
    if not np.isfinite(true_scores).all():
        raise ValueError("DMS_score must contain only finite values")
    if not np.isfinite(true_bin_values).all() or not np.isin(true_bin_values, [0, 1]).all():
        raise ValueError("DMS_score_bin must contain only 0 and 1")
    true_bins = true_bin_values.astype(int)

    predicted_scores = _score_variants(dms["mutant"], probabilities, query_aa)
    predicted_bins = (predicted_scores >= np.median(predicted_scores)).astype(int)

    try:
        auc = float(roc_auc_score(true_bins, predicted_scores))
    except ValueError:
        auc = float("nan")

    metrics = {
        "Spearman": float(spearmanr(true_scores, predicted_scores).statistic),
        "AUC": auc,
        "MCC": float(matthews_corrcoef(true_bins, predicted_bins)),
        "NDCG": _ndcg_top_10_percent(true_scores, predicted_scores),
        "Top_recall": _top_10_percent_recall(true_scores, predicted_scores),
    }

    if output_csv is not None:
        output_path = Path(output_csv)
        if output_path.resolve() == pssm_path.resolve():
            raise ValueError("Output CSV would overwrite the input PSSM; choose another path")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([metrics]).to_csv(output_path, index=False)

    return metrics


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculate ProteinGym DMS metrics from a probability PSSM."
    )
    parser.add_argument("--pssm", required=True, type=Path, help="Probability PSSM CSV/TSV")
    parser.add_argument(
        "--dms_ds", required=True, type=Path, help="Processed ProteinGym substitution CSV"
    )
    parser.add_argument(
        "--output_csv",
        type=Path,
        help="Output CSV (default: ./{PSSM filename}.csv)",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    output_csv = args.output_csv or Path.cwd() / f"{args.pssm.stem}.csv"
    calculate_dms_scores_from_pssm(args.pssm, args.dms_ds, output_csv)
    print(f"Wrote DMS metrics to {output_csv}")


if __name__ == "__main__":
    main()
