"""Response scoring (automated text similarity).

All measures are deterministic, documented and versioned (``ScoringRules.version``).  They are
reported *separately*; loosely related matches are never merged into exact recognition.

Text preparation
    the configured response fields are joined; lower-cased; Unicode-normalised (NFKD, accents
    removed); every non-alphanumeric character becomes a space; tokens are split on whitespace.
    A response marked "nothing specific came to mind" scores 0 on every measure.

Measures (response R vs candidate target word/phrase W)
    exact         W (normalised, possibly multi-word) occurs as a whole token sequence in R
    stem          some token of R has the same stem as a token of W (suffix-v1 stemmer, below)
    related       some token/phrase of R equals a prespecified related term of W (exact or stem);
                  related-term lists are entered by the operator and frozen at lock time
    phonetic      some token of R (length >= 3) has the same Soundex code as W's main token
    orthographic  max character-trigram Jaccard similarity between a token of R and W's main token;
                  counted as a match when >= ``orthographic_threshold``
    semantic      optional embedding cosine similarity (sentence-transformers) if installed and
                  configured; otherwise reported as unavailable
    level         3 exact/stem, 2 related, 1 phonetic or orthographic match, 0 none

suffix-v1 stemmer
    strips, longest first and only if >= 3 characters remain: 'ingly','edly','ness','ment','ings',
    'ing','ies'->'y','ied'->'y','ers','er','ed','es','ly','s' (not after 's'); then collapses a
    final doubled consonant.
"""

from __future__ import annotations

import re
import unicodedata

from .design import ScoringRules

_SUFFIXES = ["ingly", "edly", "ness", "ment", "ings", "ing", "ies", "ied", "ers", "er", "ed", "es", "ly", "s"]


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKD", text or "")
    t = "".join(ch for ch in t if not unicodedata.combining(ch)).lower()
    t = re.sub(r"[^0-9a-z]+", " ", t)
    return " ".join(t.split())


def tokens(text: str) -> list[str]:
    return normalize(text).split()


def stem(w: str) -> str:
    for s in _SUFFIXES:
        if w.endswith(s) and len(w) - len(s) >= 3:
            if s == "s" and w.endswith("ss"):
                continue
            base = w[: -len(s)]
            if s in ("ies", "ied"):
                base += "y"
            if len(base) >= 4 and base[-1] == base[-2] and base[-1] not in "aeiouls":
                base = base[:-1]
            return base
    return w


def soundex(w: str) -> str:
    w = re.sub(r"[^a-z]", "", w.lower())
    if not w:
        return ""
    codes = {**dict.fromkeys("bfpv", "1"), **dict.fromkeys("cgjkqsxz", "2"), **dict.fromkeys("dt", "3"),
             "l": "4", **dict.fromkeys("mn", "5"), "r": "6"}
    out = w[0].upper()
    prev = codes.get(w[0], "")
    for ch in w[1:]:
        c = codes.get(ch, "")
        if c and c != prev:
            out += c
        if ch not in "hw":
            prev = c
    return (out + "000")[:4]


def trigrams(w: str) -> set:
    w = f"  {w} "
    return {w[i:i + 3] for i in range(len(w) - 2)}


def jaccard(a: str, b: str) -> float:
    A, B = trigrams(a), trigrams(b)
    return len(A & B) / len(A | B) if A | B else 0.0


def response_text(resp: dict, rules: ScoringRules) -> str:
    if resp.get("nothing_specific"):
        return ""
    return " ".join(str(resp.get(f) or "") for f in rules.fields)


def _contains_phrase(toks: list[str], phrase: list[str]) -> bool:
    n = len(phrase)
    return n > 0 and any(toks[i:i + n] == phrase for i in range(len(toks) - n + 1))


def _main_token(word: str) -> str:
    t = tokens(word)
    return max(t, key=len) if t else ""


_SEM_CACHE: dict = {}


def semantic_similarity(a: str, b: str, rules: ScoringRules):
    """Cosine similarity via an optional sentence-transformers model, or None if unavailable."""
    if not rules.semantic_backend.startswith("sentence-transformers:") or not a or not b:
        return None
    name = rules.semantic_backend.split(":", 1)[1]
    try:
        if name not in _SEM_CACHE:
            from sentence_transformers import SentenceTransformer  # type: ignore
            _SEM_CACHE[name] = SentenceTransformer(name)
        m = _SEM_CACHE[name]
        e = m.encode([a, b], normalize_embeddings=True)
        return float((e[0] * e[1]).sum())
    except Exception:
        return None


def score(resp: dict, word: str, related: list[str], rules: ScoringRules) -> dict:
    text = response_text(resp, rules)
    toks = tokens(text)
    wt = tokens(word)
    main = _main_token(word)
    out = {"exact": 0, "stem": 0, "related": 0, "phonetic": 0, "orthographic": 0.0, "orthographic_match": 0,
           "semantic": None, "semantic_match": None, "level": 0, "matched_terms": []}
    if not toks or not wt:
        return out
    if _contains_phrase(toks, wt):
        out["exact"] = 1
        out["matched_terms"].append(word)
    wstems = {stem(t) for t in wt}
    if out["exact"] or any(stem(t) in wstems for t in toks):
        out["stem"] = 1
    if rules.use_related_terms:
        rstems = set()
        for r in related or []:
            rt = tokens(r)
            if _contains_phrase(toks, rt):
                out["related"] = 1
                out["matched_terms"].append(r)
            if len(rt) == 1:
                rstems.add(stem(rt[0]))
        if not out["related"] and rstems and any(stem(t) in rstems for t in toks):
            out["related"] = 1
    if main:
        sx = soundex(main)
        out["phonetic"] = int(any(len(t) >= 3 and soundex(t) == sx for t in toks))
        out["orthographic"] = max(jaccard(t, main) for t in toks)
        out["orthographic_match"] = int(out["orthographic"] >= rules.orthographic_threshold)
    sem = semantic_similarity(text, word, rules)
    if sem is not None:
        out["semantic"] = sem
        out["semantic_match"] = int(sem >= rules.semantic_threshold)
    if out["exact"] or out["stem"]:
        out["level"] = 3
    elif out["related"]:
        out["level"] = 2
    elif out["phonetic"] or out["orthographic_match"]:
        out["level"] = 1
    return out


def metric_value(s: dict, metric: str) -> float:
    if metric == "exact":
        return float(s["exact"])
    if metric == "exact_or_stem":
        return float(s["exact"] or s["stem"])
    if metric == "related":
        return float(s["exact"] or s["stem"] or s["related"])
    if metric == "level":
        return float(s["level"])
    raise KeyError(metric)


def method_description(rules: ScoringRules) -> dict:
    return {"version": rules.version, "fields": rules.fields, "stemmer": rules.stemmer,
            "phonetic": rules.phonetic, "orthographic": f"character-trigram Jaccard >= {rules.orthographic_threshold}",
            "related_terms": "operator-specified lists frozen at lock" if rules.use_related_terms else "disabled",
            "semantic": rules.semantic_backend if rules.semantic_backend != "none" else "not used",
            "documentation": __doc__}
