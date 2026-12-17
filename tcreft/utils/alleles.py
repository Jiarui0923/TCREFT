"""MHC allele-name normalization for cross-dataset matching."""
from __future__ import annotations

import re

# Gene alternation, longest-first so `DRB1` wins over `DR`. Followed by an optional star and
# the numeric fields; only the first two digits (the allele group) are kept.
_HLA_RE = re.compile(
    r"^(A|B|C|E|F|G|DRB[1345]|DQA1|DQB1|DPA1|DPB1|DRA|DQ|DP|DR)[*]?([0-9]{2,4})"
)


def normalize_allele(name: str) -> str:
    """Return a canonical allele string suitable for equality/prefix matching."""
    if name is None:
        return ""
    s = str(name).strip().upper()
    if not s:
        return ""
    s = s.replace("H-2", "H2-")
    core = s[4:] if s.startswith("HLA-") else s
    m = _HLA_RE.match(core)
    if m:
        gene, digits = m.group(1), m.group(2)
        return f"HLA-{gene}*{digits[:2]}"
    return s


def two_field(name: str) -> str:
    """The two-field group key used by TCR-XAI (for example `HLA-A*02`)."""
    return normalize_allele(name)


def same_allele_group(a: str, b: str) -> bool:
    """True when two allele names share the same two-field group."""
    na, nb = normalize_allele(a), normalize_allele(b)
    return bool(na) and na == nb
