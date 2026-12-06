"""Who pays for carbon? Project site (Streamlit).

Run locally with `streamlit run app/streamlit_app.py`. On Streamlit Community Cloud, the main file is
app/streamlit_app.py. The app only reads the versioned results; it never runs the pipeline.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # Streamlit puts app/ on the path, the code imports app.* and src.*
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.steps import AUTHORS, REPO, STEPS  # noqa: E402
from app.theme import CSS  # noqa: E402

st.set_page_config(page_title="Who pays for carbon?", page_icon="📄", layout="wide", initial_sidebar_state="collapsed")
st.markdown(CSS, unsafe_allow_html=True)

LABELS = [name for name, _ in STEPS]


def _initial_step() -> int:
    try:
        n = int(st.query_params.get("page", 1))
    except ValueError:
        n = 1
    return min(max(n, 1), len(STEPS)) - 1


if "nav" not in st.session_state:
    st.session_state["nav"] = LABELS[_initial_step()]


def _go(delta: int) -> None:
    i = LABELS.index(st.session_state["nav"]) + delta
    st.session_state["nav"] = LABELS[min(max(i, 0), len(LABELS) - 1)]


st.markdown(
    '<div class="mast"><span class="brand">Who pays for carbon?</span>'
    f'<span class="meta">AIDAMS · Climate Risks · 2026 · <a href="{REPO}">GitHub</a></span></div>',
    unsafe_allow_html=True,
)
st.radio("Contents", LABELS, key="nav", horizontal=True, label_visibility="collapsed")

index = LABELS.index(st.session_state["nav"])
st.query_params["page"] = str(index + 1)

STEPS[index][1]()

st.write("")
prev_col, mid_col, next_col = st.columns([1, 2, 1])
with prev_col:
    if index > 0:
        st.button(f"← {STEPS[index - 1][0]}", on_click=_go, args=(-1,), key="prev", width="stretch")
with mid_col:
    st.markdown(
        f"<div style='text-align:center;color:#5f646b;padding-top:0.5rem'>{index + 1} / {len(STEPS)}</div>",
        unsafe_allow_html=True,
    )
with next_col:
    if index < len(STEPS) - 1:
        st.button(f"{STEPS[index + 1][0]} →", on_click=_go, args=(1,), key="next", type="primary", width="stretch")
st.markdown(
    f'<div class="sitefoot"><span>{AUTHORS}</span><span>AIDAMS, CentraleSupélec – ESSEC · Research and Emerging '
    "Topics in Data Science: Climate Risks · December 2026</span></div>",
    unsafe_allow_html=True,
)
