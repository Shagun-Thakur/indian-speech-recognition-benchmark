"""Word Error Rate (WER), Character Error Rate (CER), and edit alignments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from src.evaluation.normalizer import normalize_text


@dataclass(frozen=True)
class AlignmentOp:
    """Single token-level edit operation between reference and hypothesis."""

    op: str  # "equal", "substitute", "delete", "insert"
    ref: str | None
    hyp: str | None


@dataclass(frozen=True)
class EditDistanceResult:
    """Edit distance counts, error rate, and backtraced alignment operations."""

    substitutions: int
    deletions: int
    insertions: int
    hits: int
    ref_length: int
    error_rate: float | None
    alignments: list[AlignmentOp]


def levenshtein_align(ref_tokens: Sequence[str], hyp_tokens: Sequence[str]) -> EditDistanceResult:
    """Compute minimum edit distance and backtrace alignment operations."""
    n = len(ref_tokens)
    m = len(hyp_tokens)

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        r_tok = ref_tokens[i - 1]
        for j in range(1, m + 1):
            h_tok = hyp_tokens[j - 1]
            if r_tok == h_tok:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(
                    dp[i - 1][j - 1],  # substitute
                    dp[i - 1][j],      # delete
                    dp[i][j - 1],      # insert
                )

    # Backtrace from (n, m) to (0, 0)
    ops: list[AlignmentOp] = []
    subs = dels = ins = hits = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref_tokens[i - 1] == hyp_tokens[j - 1]:
            ops.append(AlignmentOp(op="equal", ref=ref_tokens[i - 1], hyp=hyp_tokens[j - 1]))
            hits += 1
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            ops.append(AlignmentOp(op="substitute", ref=ref_tokens[i - 1], hyp=hyp_tokens[j - 1]))
            subs += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(AlignmentOp(op="delete", ref=ref_tokens[i - 1], hyp=None))
            dels += 1
            i -= 1
        else:
            ops.append(AlignmentOp(op="insert", ref=None, hyp=hyp_tokens[j - 1]))
            ins += 1
            j -= 1

    ops.reverse()
    total_edits = subs + dels + ins
    error_rate = (total_edits / float(n)) if n > 0 else None

    return EditDistanceResult(
        substitutions=subs,
        deletions=dels,
        insertions=ins,
        hits=hits,
        ref_length=n,
        error_rate=error_rate,
        alignments=ops,
    )


def compute_wer(reference: str, hypothesis: str, language: str) -> tuple[str, str, EditDistanceResult]:
    """Normalize reference/hypothesis and compute Word Error Rate + word alignment."""
    norm_ref = normalize_text(reference, language)
    norm_hyp = normalize_text(hypothesis, language)
    ref_words = norm_ref.split() if norm_ref else []
    hyp_words = norm_hyp.split() if norm_hyp else []
    return norm_ref, norm_hyp, levenshtein_align(ref_words, hyp_words)


def compute_cer(reference: str, hypothesis: str, language: str) -> tuple[str, str, EditDistanceResult]:
    """Normalize reference/hypothesis and compute Character Error Rate + char alignment."""
    norm_ref = normalize_text(reference, language)
    norm_hyp = normalize_text(hypothesis, language)
    return norm_ref, norm_hyp, levenshtein_align(list(norm_ref), list(norm_hyp))
