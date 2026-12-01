"""API reference chunks, extracted from the installed `altair` package via introspection.

The Sphinx API pages are auto-generated from these docstrings, so reading them directly is
simpler and more reliable than parsing generated HTML/RST. NOTE: the installed altair
version should match ALTAIR_REF (a warning is printed otherwise).
"""
from __future__ import annotations

import inspect
import warnings

import altair as alt

CHART_CLASSES = ["Chart", "LayerChart", "ConcatChart", "HConcatChart", "VConcatChart", "FacetChart", "RepeatChart"]
EXCLUDE_PREFIXES = ("configure_",)  # ~100 near-identical config setters; the user guide covers them
EXCLUDE_FUNCS = {"load_ipython_extension", "load_schema"}


def _sig(obj) -> str:
    try:
        return str(inspect.signature(obj))
    except (TypeError, ValueError):
        return "(...)"


def iter_api_docs(expected_ref: str):
    """Yield (qualified_name, kind, text) for public Chart methods and top-level functions."""
    if alt.__version__ != expected_ref.lstrip("v"):
        warnings.warn(
            f"Installed altair is {alt.__version__} but ALTAIR_REF is {expected_ref}; "
            "API-reference chunks come from the installed version.",
            stacklevel=2,
        )

    seen: set[str] = set()
    for cname in CHART_CLASSES:
        cls = getattr(alt, cname, None)
        if cls is None:
            continue
        cdoc = inspect.getdoc(cls)
        key = f"class:{cname}"
        if cdoc and key not in seen:
            seen.add(key)
            yield f"altair.{cname}", "class", f"class altair.{cname}\n\n{cdoc}"
        for name, fn in inspect.getmembers(cls, predicate=inspect.isfunction):
            if name.startswith("_") or name.startswith(EXCLUDE_PREFIXES):
                continue
            qn = getattr(fn, "__qualname__", name)
            if qn in seen:
                continue
            seen.add(qn)
            doc = inspect.getdoc(fn)
            if doc:
                full = f"altair.{cname}.{name}"
                yield full, "method", f"{full}{_sig(fn)}\n\n{doc}"

    for name in sorted(dir(alt)):
        if name.startswith("_") or name in EXCLUDE_FUNCS:
            continue
        obj = getattr(alt, name)
        if inspect.isfunction(obj) and getattr(obj, "__module__", "").startswith("altair"):
            doc = inspect.getdoc(obj)
            if doc:
                yield f"altair.{name}", "function", f"altair.{name}{_sig(obj)}\n\n{doc}"
