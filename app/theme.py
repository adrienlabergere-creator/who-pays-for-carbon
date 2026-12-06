"""Colours, labels, number formats and page style shared by the app."""

from __future__ import annotations

import math

# Same colours as the paper figures (src/visualization.py, SECTOR_STYLE); a test keeps them in sync.
SECTOR_COLORS = {"aviation": "#257de0", "cement": "#f47230", "shipping": "#00b894"}
SECTOR_LABELS = {"aviation": "Aviation", "cement": "Cement", "shipping": "Shipping"}
SECTOR_ORDER = ["aviation", "cement", "shipping"]
INK, MUTED, GRID, ACCENT = "#16181b", "#5f646b", "#e6e6e6", "#d9480f"


def sector_label(s: str) -> str:
    return SECTOR_LABELS.get(s, s.capitalize())


def pct(x, digits: int = 1) -> str:
    """0.133 -> '13.3%'; 'n/a' when the value is missing."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{100 * float(x):,.{digits}f}%"


def num(x, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{float(x):,.{digits}f}"


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;1,8..60,400&family=Inter:wght@400;500;600&display=swap');
h1, h2, h3, h4, h5 { font-family: "Source Serif 4", Georgia, serif !important; letter-spacing: -0.005em; }
h1 { font-weight: 600 !important; }
.kicker { font-size: 0.8rem; color: #5f646b; margin-bottom: 0.2rem; }
.lead { font-size: 1.08rem; line-height: 1.65; color: inherit; max-width: 52rem; }
.authors { font-size: 1.02rem; margin: -0.4rem 0 0.1rem 0; }
.aff { font-size: 0.9rem; color: #5f646b; margin-bottom: 0.8rem; }
.tldr { border-top: 1px solid currentColor; border-bottom: 1px solid currentColor; padding: 0.8rem 0;
        margin: 0.6rem 0 1.2rem 0; font-size: 1.02rem; line-height: 1.6; max-width: 52rem; }
.figcap { font-family: "Source Serif 4", Georgia, serif; font-size: 0.95rem; color: #5f646b; line-height: 1.5;
          margin: -0.3rem 0 1.4rem 0; max-width: 52rem; }
.figcap b { color: inherit; }
.defgrid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 0 1.6rem;
           margin: 0.4rem 0 1rem 0; }
.defbox { border-top: 1px solid #c9ccd1; padding: 0.7rem 0 0.9rem 0; line-height: 1.5; }
.defbox .term { font-weight: 600; margin-bottom: 0.15rem; }
.chip { display: inline-block; padding: 0.1rem 0.6rem; border-radius: 999px; color: white; font-size: 0.85rem;
        margin: 0 0.3rem 0.3rem 0; }
.stepper { font-size: 0.85rem; color: #5f646b; margin-bottom: 0.3rem; }
div[data-testid="stMetric"] { border-top: 1px solid #16181b; padding: 0.5rem 0 0.2rem 0; }
div[data-testid="stMetricValue"] { font-weight: 300; }
.pipe { display: flex; flex-wrap: wrap; align-items: stretch; gap: 0.4rem; margin: 0.6rem 0 1.2rem 0; }
.pipe-box { flex: 1 1 150px; border: 1px solid #c9ccd1; border-radius: 6px; padding: 0.6rem 0.7rem;
            font-size: 0.9rem; line-height: 1.35; }
.pipe-box.last { border-color: #d9480f; }
.pipe-arrow { align-self: center; color: #8a8f96; font-size: 1.2rem; }
.readout { font-size: 2.6rem; font-weight: 300; line-height: 1; font-variant-numeric: tabular-nums; }
/* page frame: no Streamlit chrome, one centred reading column */
header[data-testid="stHeader"], div[data-testid="stToolbar"], div[data-testid="stDecoration"], #MainMenu,
footer, section[data-testid="stSidebar"], div[data-testid="stSidebarCollapsedControl"] { display: none !important; }
.block-container { max-width: 1080px !important; padding-top: 0 !important; padding-bottom: 3rem !important; }
html, body, [class*="css"], .stMarkdown, p, li {
  font-family: "Inter", system-ui, -apple-system, "Segoe UI", sans-serif;
}
.stMarkdown p, .stMarkdown li { font-size: 1rem; line-height: 1.65; }
/* masthead and navigation */
.mast { display: flex; justify-content: space-between; align-items: baseline; gap: 1rem; flex-wrap: wrap;
        padding: 1.1rem 0 0.6rem 0; border-bottom: 1px solid #16181b; }
.mast .brand { font-family: "Source Serif 4", Georgia, serif; font-size: 1.15rem; font-weight: 600; }
.mast .meta { font-size: 0.85rem; color: #5f646b; }
.mast a { color: inherit; }
div[data-testid="stRadio"] > div[role="radiogroup"] { gap: 0.2rem 1.4rem; flex-wrap: wrap; padding: 0.2rem 0 0 0;
        border-bottom: 1px solid #e3e5e8; }
div[data-testid="stRadio"] label { padding: 0.55rem 0 0.5rem 0; margin: 0 !important; cursor: pointer;
        border-bottom: 2px solid transparent; }
div[data-testid="stRadio"] label > div > div:not([data-testid]) { display: none; }
div[data-testid="stRadio"] label p { font-size: 0.93rem !important; color: #5f646b; }
div[data-testid="stRadio"] label:has(input:checked) { border-bottom-color: #d9480f; }
div[data-testid="stRadio"] label:has(input:checked) p { color: #16181b; font-weight: 600; }
div[data-testid="stRadio"] label:hover p { color: #16181b; }
/* hero of the overview page */
.st-key-hero { text-align: center; padding: 2.4rem 0 0.6rem 0; }
.st-key-hero h1 { font-size: 2.9rem !important; line-height: 1.08; margin: 0 0 0.4rem 0; padding: 0; }
.st-key-hero, .st-key-hero * { text-align: center !important; justify-content: center; }
.st-key-hero .sub { font-family: "Source Serif 4", Georgia, serif; font-style: italic; font-size: 1.25rem;
             color: #5f646b; margin-bottom: 1rem; }
.st-key-hero .who { font-size: 1.02rem; }
.st-key-hero .who span { white-space: nowrap; margin: 0 0.55rem; }
.st-key-hero .aff { font-size: 0.88rem; color: #5f646b; margin-top: 0.3rem; }
.pagehead { padding: 2rem 0 0.2rem 0; }
.pagehead .kicker { margin-bottom: 0.1rem; }
.pagehead h1 { font-size: 2.3rem !important; padding: 0 !important; }
/* tabs, tables, buttons */
button[data-baseweb="tab"] p { font-size: 0.95rem; }
div[data-testid="stDataFrame"] { border-top: 1.5px solid #16181b; }
.stButton button, .stDownloadButton button, .stLinkButton a { border-radius: 4px !important; }
details summary p { font-weight: 600; }
.sitefoot { border-top: 1px solid #e3e5e8; margin-top: 2.5rem; padding-top: 1rem; font-size: 0.85rem; color: #5f646b;
            display: flex; justify-content: space-between; gap: 1rem; flex-wrap: wrap; }
.sitefoot a { color: inherit; }
@media (max-width: 640px) { .pipe { flex-direction: column; } .pipe-arrow { transform: rotate(90deg); } }
@media (max-width: 640px) { .lead { font-size: 1rem; } h1 { font-size: 1.8rem !important; } }
</style>
"""


def glossary_html(items) -> str:
    """All definitions in one responsive grid, separated by fine rules; one column on a phone."""
    boxes = "".join(
        f'<div class="defbox"><div class="term">{term}</div><div>{text}</div></div>' for term, text in items
    )
    return f'<div class="defgrid">{boxes}</div>'


def chip(sector: str, text: str | None = None) -> str:
    color = SECTOR_COLORS.get(sector, MUTED)
    return f'<span class="chip" style="background:{color}">{text or sector_label(sector)}</span>'


def figcap(number: int, text: str) -> str:
    """A numbered figure caption, as in the paper."""
    return f'<div class="figcap"><b>Figure {number}.</b> {text}</div>'
