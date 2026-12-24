"""Zero-dependency inline HTML / Jupyter visualization for South Estonian NLP layers."""
from __future__ import annotations

import html
from collections.abc import Iterable, Mapping, Sequence

from .clauses import Clause, Phrase, VerbChain
from .extractors import AddressExpression, TemporalExpression
from .pipeline import Document, Entity
from .text import Span

DEFAULT_PALETTE: dict[str, tuple[str, str]] = {
    # (background, border)
    "PER": ("#fde2e4", "#c9184a"),
    "LOC": ("#d8f3dc", "#2d6a4f"),
    "ORG": ("#dbeafe", "#1d4ed8"),
    "DATE": ("#fef3c7", "#b45309"),
    "TIME": ("#ffedd5", "#c2410c"),
    "WEEKDAY": ("#fef9c3", "#a16207"),
    "RELATIVE_DATE": ("#fde68a", "#92400e"),
    "ADDRESS": ("#ccfbf1", "#0f766e"),
    "STREET_ADDRESS": ("#ccfbf1", "#0f766e"),
    "POSTAL_ADDRESS": ("#cffafe", "#0e7490"),
    "ADMIN_UNIT": ("#d8f3dc", "#2d6a4f"),
    "PLACE": ("#dcfce7", "#15803d"),
    "main": ("#e0f2fe", "#0369a1"),
    "subordinate": ("#ede9fe", "#6d28d9"),
    "coordinate": ("#f3e8ff", "#7e22ce"),
    "affirmative": ("#dcfce7", "#15803d"),
    "negative": ("#fee2e2", "#b91c1c"),
    "NP": ("#e0e7ff", "#3730a3"),
    "AP": ("#fce7f3", "#9d174d"),
    "PP": ("#fef3c7", "#92400e"),
}


def render_spans_html(
    text: str,
    annotations: Iterable[tuple[Span, str, str]],
    *,
    palette: Mapping[str, tuple[str, str]] | None = None,
    title: str | None = None,
) -> str:
    """Render non-overlapping `(Span, label, tooltip)` annotations as inline HTML."""
    colors = {**DEFAULT_PALETTE, **(palette or {})}
    ordered = sorted(annotations, key=lambda item: (item[0].start, -(item[0].end - item[0].start)))
    parts: list[str] = []
    if title:
        parts.append(f'<div style="font-weight:600;margin-bottom:6px;font-family:system-ui,sans-serif;">{html.escape(title)}</div>')
    parts.append('<div style="line-height:1.9;font-family:system-ui,-apple-system,sans-serif;font-size:15px;">')
    cursor = 0
    for span, label, tooltip in ordered:
        if span.start < cursor or span.end > len(text):
            continue
        if span.start > cursor:
            parts.append(html.escape(text[cursor:span.start]))
        bg, border = colors.get(label, ("#f1f5f9", "#475569"))
        chunk = html.escape(text[span.start:span.end])
        tip = html.escape(tooltip or label)
        badge = html.escape(label)
        parts.append(
            f'<mark title="{tip}" style="background:{bg};border-bottom:2px solid {border};'
            f'padding:2px 4px;border-radius:4px;margin:0 1px;">{chunk}'
            f'<sup style="font-size:10px;font-weight:700;color:{border};margin-left:3px;">{badge}</sup></mark>'
        )
        cursor = span.end
    if cursor < len(text):
        parts.append(html.escape(text[cursor:]))
    parts.append("</div>")
    return "".join(parts)


def render_document_html(
    doc: Document,
    *,
    clauses: Sequence[Clause] | None = None,
    verb_chains: Sequence[VerbChain] | None = None,
    phrases: Sequence[Phrase] | None = None,
    temporals: Sequence[TemporalExpression] | None = None,
    addresses: Sequence[AddressExpression] | None = None,
    entities: Sequence[Entity] | None = None,
) -> str:
    """Render an SDK `Document` and optional rule/model layers into a self-contained HTML snippet."""
    anns: list[tuple[Span, str, str]] = []
    if entities is not None:
        for e in entities:
            anns.append((e.span, e.label, f"{e.label}: {e.text}"))
    elif doc.entities:
        for e in doc.entities:
            anns.append((e.span, e.label, f"{e.label}: {e.text}"))
    if temporals:
        for t in temporals:
            tip = f"{t.kind} ({t.normalized})" if t.normalized else t.kind
            anns.append((t.span, t.kind, tip))
    if addresses:
        for a in addresses:
            anns.append((a.span, a.kind, f"{a.kind}: {a.components}"))
    if verb_chains:
        for vc in verb_chains:
            anns.append((vc.span, vc.polarity, f"VerbChain [{vc.polarity}]: {' + '.join(vc.lemmas)}"))
    if phrases:
        for ph in phrases:
            anns.append((ph.span, ph.kind, f"{ph.kind} (head={ph.head})"))
    if clauses:
        for cl in clauses:
            tip = f"Clause [{cl.clause_type}]" + (f" conj={cl.conjunction}" if cl.conjunction else "")
            anns.append((cl.span, cl.clause_type, tip))
    return render_spans_html(doc.text, anns, title=f"South Estonian ({doc.lang})")
