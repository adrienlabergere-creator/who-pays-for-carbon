"""Who pays for carbon? Guided tour of the project (Streamlit).

Run locally with `make app`. On Streamlit Community Cloud, set the main file to app/streamlit_app.py.
The app only reads the versioned results; it never runs the pipeline.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # Streamlit puts app/ on the path, the code imports app.* and src.*
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.steps import STEPS  # noqa: E402
from app.theme import CSS  # noqa: E402

st.set_page_config(page_title="Who pays for carbon?", page_icon="🌍", layout="wide", initial_sidebar_state="auto")
st.markdown(CSS, unsafe_allow_html=True)

LABELS = [f"{i}. {name}" for i, (name, _) in enumerate(STEPS, start=1)]


def _initial_step() -> int:
    try:
        n = int(st.query_params.get("etape", 1))
    except ValueError:
        n = 1
    return min(max(n, 1), len(STEPS)) - 1


if "nav" not in st.session_state:
    st.session_state["nav"] = LABELS[_initial_step()]


def _go(delta: int) -> None:
    i = LABELS.index(st.session_state["nav"]) + delta
    st.session_state["nav"] = LABELS[min(max(i, 0), len(LABELS) - 1)]


with st.sidebar:
    st.markdown("### Who pays for carbon?")
    st.caption(
        "Exposition climatique et pass-through implicite dans l'aviation, le ciment et le transport maritime européens."
    )
    st.radio("Visite guidée", LABELS, key="nav")
    st.divider()
    st.caption("Adrien Labergere · Oscar Moulet · Lucas Magret Delord · Louis Bettelli")
    st.caption("AIDAMS, CentraleSupélec / ESSEC, 2026")

index = LABELS.index(st.session_state["nav"])
st.query_params["etape"] = str(index + 1)
st.markdown(f'<div class="stepper">Étape {index + 1} sur {len(STEPS)}</div>', unsafe_allow_html=True)
st.progress((index + 1) / len(STEPS))

STEPS[index][1]()

st.divider()
prev_col, mid_col, next_col = st.columns([1, 2, 1])
with prev_col:
    if index > 0:
        st.button(f"← {STEPS[index - 1][0]}", on_click=_go, args=(-1,), key="prev", width="stretch")
with mid_col:
    st.markdown(
        f"<div style='text-align:center;color:#5f646b;padding-top:0.5rem'>{LABELS[index]}</div>", unsafe_allow_html=True
    )
with next_col:
    if index < len(STEPS) - 1:
        st.button(f"{STEPS[index + 1][0]} →", on_click=_go, args=(1,), key="next", type="primary", width="stretch")
