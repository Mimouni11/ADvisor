"""The annotated test set, checking it is true, and running it."""

from advisor.eval.annotation import (
    DEFAULT_TESTSET_DIR,
    QUERY_TYPES,
    Annotation,
    Numeric,
    load_all,
    load_file,
)
from advisor.eval.metrics import (
    QueryMetrics,
    Relevance,
    read_query,
    read_run,
    relevance,
    summarise,
)
from advisor.eval.runner import (
    Run,
    load_set,
    new_run_directory,
    run,
    select,
)
from advisor.eval.score import (
    FAIL,
    NO_RESULT,
    PASS,
    Check,
    Score,
    provider_failed,
    score,
)
from advisor.eval.validate import Corpus, Problem, validate

__all__ = [
    "DEFAULT_TESTSET_DIR",
    "FAIL",
    "NO_RESULT",
    "PASS",
    "QUERY_TYPES",
    "Annotation",
    "Check",
    "Corpus",
    "Numeric",
    "Problem",
    "QueryMetrics",
    "Relevance",
    "Run",
    "Score",
    "load_all",
    "load_file",
    "load_set",
    "new_run_directory",
    "provider_failed",
    "read_query",
    "read_run",
    "relevance",
    "run",
    "score",
    "select",
    "summarise",
    "validate",
]
