"""Colours, labels, number formats and page style shared by the app."""

from __future__ import annotations

import math

# Same colours as the paper figures (src/visualization.py, SECTOR_STYLE); a test keeps them in sync.
SECTOR_COLORS = {"aviation": "#257de0", "cement": "#f47230", "shipping": "#00b894"}
SECTOR_LABELS = {"aviation": "Aviation", "cement": "Ciment", "shipping": "Transport maritime"}
SECTOR_ORDER = ["aviation", "cement", "shipping"]
INK, MUTED, GRID, ACCENT = "#16181b", "#5f646b", "#e6e6e6", "#d9480f"


def sector_label(s: str) -> str:
    return SECTOR_LABELS.get(s, s.capitalize())


def _num(x: float, digits: int) -> str:
    return f"{x:,.{digits}f}".replace(",", " ").replace(".", ",")


def pct(x, digits: int = 1) -> str:
    """0.133 -> '13,3 %' (French format); 'n.d.' when the value is missing."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n.d."
    return f"{_num(100 * float(x), digits)} %"


def num(x, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n.d."
    return _num(float(x), digits)


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&display=swap');
h1, h2, h3 { font-family: "Source Serif 4", Georgia, serif !important; letter-spacing: -0.005em; }
h1 { font-weight: 600 !important; }
.kicker { font-size: 0.78rem; letter-spacing: 0.08em; text-transform: uppercase; color: #5f646b;
          margin-bottom: 0.2rem; }
.lead { font-size: 1.08rem; line-height: 1.65; color: #2b2e33; }
.defgrid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 0.8rem;
           margin: 0.4rem 0 1rem 0; }
.defbox { border-left: 4px solid #d9480f; background: rgba(217, 72, 15, 0.06); padding: 0.75rem 1rem;
          border-radius: 0 6px 6px 0; line-height: 1.5; color: inherit; }
.defbox .term { font-size: 0.75rem; letter-spacing: 0.08em; text-transform: uppercase; color: #d9480f; }
.chip { display: inline-block; padding: 0.1rem 0.6rem; border-radius: 999px; color: white; font-size: 0.85rem;
        margin: 0 0.3rem 0.3rem 0; }
.stepper { font-size: 0.85rem; color: #5f646b; margin-bottom: 0.3rem; }
div[data-testid="stMetric"] { border: 1px solid #e3e5e8; border-radius: 8px; padding: 0.6rem 0.8rem; }
.pipe { display: flex; flex-wrap: wrap; align-items: stretch; gap: 0.4rem; margin: 0.6rem 0 1.2rem 0; }
.pipe-box { flex: 1 1 150px; border: 1px solid #c9ccd1; background: #f4f5f6; border-radius: 8px;
            padding: 0.6rem 0.7rem; font-size: 0.9rem; line-height: 1.35; }
.pipe-arrow { align-self: center; color: #8a8f96; font-size: 1.2rem; }
@media (max-width: 640px) { .pipe { flex-direction: column; } .pipe-arrow { transform: rotate(90deg); } }
@media (max-width: 640px) { .lead { font-size: 1rem; } h1 { font-size: 1.8rem !important; } }
</style>
"""


def glossary_html(items) -> str:
    """All definitions in one responsive grid: equal boxes side by side, one column on a phone."""
    boxes = "".join(
        f'<div class="defbox"><div class="term">{term}</div><div>{text}</div></div>' for term, text in items
    )
    return f'<div class="defgrid">{boxes}</div>'


def chip(sector: str, text: str | None = None) -> str:
    color = SECTOR_COLORS.get(sector, MUTED)
    return f'<span class="chip" style="background:{color}">{text or sector_label(sector)}</span>'
