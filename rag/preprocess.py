"""Text preparation shared by indexing and querying (so both sides are cleaned identically)."""
import re

# ---- 1. secrets: removed before anything is indexed, stored in results or logged ------------
_SECRET_RULES = [
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S), "[REDACTED]"),
    (re.compile(r"(?i)\b(authorization\s*[:=]\s*(?:bearer|basic|token))\s+\S+"), r"\1 [REDACTED]"),
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=\-]{8,}"), "bearer [REDACTED]"),
    # NAME=value where NAME looks like a credential: SERVICE_PASSWORD=..., api_key: ..., DB_SECRET=...
    (re.compile(r"(?i)\b([A-Za-z0-9_]*(?:password|passwd|pwd|secret|token|api_?key|access_?key|private_?key)"
                r"[A-Za-z0-9_]*)\s*[=:]\s*\S+"), r"\1=[REDACTED]"),
    (re.compile(r"\b(?:AKIA|ghp_|gho_|xox[bp]-|sk-)[A-Za-z0-9_\-]{8,}"), "[REDACTED]"),
    (re.compile(r"://([^/\s:@]+):[^/\s@]+@"), r"://\1:[REDACTED]@"),
]


def redact(text: str) -> str:
    for pattern, repl in _SECRET_RULES:
        text = pattern.sub(repl, text)
    return text


# ---- 2. log noise ------------------------------------------------------------------------------
# Routine INFO/DEBUG/WARN lines (heartbeats, epoch counters, scheduler placements) carry no
# information about *why* a job failed, yet they dominate the text. ERROR lines, tracebacks and
# unprefixed lines are kept. If nothing is left, fall back to the whole log.
_CHATTER = re.compile(r"^\s*(?:\[?\d{4}-\d\d-\d\d[T ][\d:.,]+Z?\]?\s*)?(?:INFO|DEBUG|WARN|WARNING|TRACE)\b")
_ISO_TIME = re.compile(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d(?::\d\d)?(?:\.\d+)?Z?")
_NOISY_NUMBER = re.compile(r"\b\d{4,}\b|\b\d+\.\d+\b")      # step counts, job ids, ms, sizes: never shared


def clean_log(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    kept = [ln for ln in lines if not _CHATTER.match(ln)] or lines
    out = _ISO_TIME.sub(" ", "\n".join(kept))
    return _NOISY_NUMBER.sub(" ", out)


# Split only before a Capitalised word that follows 2+ lowercase letters, so "NaN", "GiB", "cuDNN",
# "cuBLAS" stay whole while "ImagePullBackOff" and "FileNotFoundError" are split.
_CAMEL = re.compile(r"(?<=[a-z]{2})(?=[A-Z][a-z])|(?<=[A-Z])(?=[A-Z][a-z])")


def split_identifiers(text: str) -> str:
    """ImagePullBackOff -> Image Pull Back Off, OOMKilled -> OOM Killed, FileNotFoundError -> File Not Found Error.
    Error names are glued words; splitting lets them match how people write the same thing."""
    return _CAMEL.sub(" ", text)


def prepare(text: str) -> str:
    """Redact first (so a secret can never survive a later step), then drop noise, then split identifiers."""
    return split_identifiers(clean_log(redact(text or "")))


# ---- 3. tokens ---------------------------------------------------------------------------------
STOPWORDS = frozenset(
    "a an the is are was were be been my our your i me we you it its of to in on at for with and or but "
    "can do does did how what where when why which who this that there then than so if from by as into".split())


def stem(word: str) -> str:
    """Tiny suffix stripper: tokens/token, denied/denies, failing/failed share a form."""
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3 and not word.endswith("ss"):
            return word[: -len(suffix)]
    return word


def tokens(text: str) -> list:
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]
