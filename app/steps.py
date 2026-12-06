"""The six steps of the guided tour. Every number shown comes from results/ (or from src/config.py for the
model assumptions); the text around it only explains how to read it."""

from __future__ import annotations

import hashlib
from collections.abc import Callable

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import results as R
from app.theme import ACCENT, INK, MUTED, SECTOR_COLORS, SECTOR_ORDER, chip, glossary_html, num, pct, sector_label
from src import config as C

PROJECT_PAGE = "https://adrienlabergere-creator.github.io/who-pays-for-carbon/"
PROJECT_PDF = PROJECT_PAGE + "paper.pdf"


# ---------------------------------------------------------------- cached access (the key includes the file version)
@st.cache_data(show_spinner=False)
def _table(name: str, _version: tuple[int, int]) -> pd.DataFrame:
    return R.read_table(name)


@st.cache_data(show_spinner=False)
def _summary(_version: tuple[int, int]) -> dict:
    return R.read_summary()


def table(name: str) -> pd.DataFrame | None:
    """The table, or None after showing a clear message if it is missing or invalid."""
    try:
        return _table(name, R.file_version(R.SPECS[name].path))
    except R.ResultError as err:
        st.error(f"Données indisponibles : {err}. Cette partie n'est pas affichée.")
        return None


def summary() -> dict | None:
    try:
        return _summary(R.file_version(R.SUMMARY))
    except R.ResultError as err:
        st.error(f"Données indisponibles : {err}.")
        return None


def _plot(fig: go.Figure, height: int = 420) -> None:
    title = fig.layout.title.text
    if title:  # shown above the chart, so it never collides with the legend on narrow screens
        st.markdown(f"##### {title}")
        fig.update_layout(title=None)
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        plot_bgcolor="white",
        font=dict(family="Inter, system-ui, sans-serif", size=13, color=INK),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    fig.update_xaxes(gridcolor="#eeeeee", zerolinecolor="#bbbbbb")
    fig.update_yaxes(gridcolor="#eeeeee", zerolinecolor="#bbbbbb")
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def _header(kicker: str, title: str) -> None:
    st.markdown(f'<div class="kicker">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)


def _market_median(stage1: pd.DataFrame, scenario="Market") -> pd.Series:
    """Median Climate VaR by sector, without the firms excluded from the regression (as in the paper)."""
    d = stage1[(stage1["scenario"] == scenario) & ~stage1["company"].isin(list(C.EXCLUDE_FROM_REGRESSION))]
    return d.groupby("sector")["cvar_p50"].median()


# ---------------------------------------------------------------- 1. the question
def step_question() -> None:
    _header("Projet de recherche · Climate Risks · AIDAMS 2026", "Who pays for carbon?")
    uni = table("universe")
    stage1 = table("stage1")
    counts = uni["sector"].value_counts() if uni is not None else pd.Series(dtype=int)
    st.markdown(
        '<p class="lead">Les entreprises européennes de l\'aviation, du ciment et du transport maritime doivent '
        "acheter des quotas pour chaque tonne de CO2 qu'elles émettent dans le marché carbone européen (EU ETS). "
        "Notre question est simple à poser mais plus difficile à mesurer : qui paie vraiment ce coût ? Une "
        "partie est payée par l'entreprise, mais une autre partie peut être répercutée sur les clients à travers "
        "les prix des billets, du fret ou du ciment. Ce que nous voulons savoir, c'est si la bourse tient compte "
        "de ce coût, et quelle part elle pense que les entreprises arrivent à faire payer aux clients.</p>",
        unsafe_allow_html=True,
    )
    if uni is not None:
        chips = "".join(
            chip(s, f"{sector_label(s)} · {counts.get(s, 0)} entreprises") for s in SECTOR_ORDER if s in counts
        )
        st.markdown(chips, unsafe_allow_html=True)

    cols = st.columns(4)
    if uni is not None:
        cols[0].metric("Entreprises cotées", len(uni))
        cols[1].metric("Secteurs", uni["sector"].nunique())
    if stage1 is not None:
        cols[2].metric("Scénarios de prix calculés", stage1["scenario"].nunique())
    pt = table("pass_through")
    if pt is not None:
        cols[3].metric("Semaines de rendements", int(pt["weeks"].max()))

    st.subheader("L'objectif de recherche")
    st.markdown(
        "Nous faisons deux choses. D'abord, pour chaque entreprise, nous simulons son coût carbone net entre "
        "2026 et 2035 sous plusieurs trajectoires du prix du CO2, ce qui donne une mesure d'exposition. Ensuite, "
        "nous regardons les prix de marché (les multiples de valorisation et les rendements hebdomadaires des "
        "actions) pour voir si cette exposition se retrouve dans les cours. Si ce n'est pas le cas, on peut en "
        "déduire le taux de répercussion (pass-through) que le marché semble supposer, et le comparer aux "
        "études publiées sur chaque secteur."
    )
    st.markdown(
        "Les constructeurs automobiles étaient prévus au départ, mais nous les avons retirés : leurs amendes CO2 "
        "ne dépendent pas du prix du quota, donc ils ne répondent pas à la même question."
    )

    st.subheader("Les termes à connaître")
    st.markdown(glossary_html(GLOSSARY), unsafe_allow_html=True)


GLOSSARY = [
    (
        "EU ETS et quota (EUA)",
        "Le marché européen du carbone. Un quota (EU Allowance) donne le droit d'émettre une "
        "tonne de CO2, et son prix se forme sur le marché.",
    ),
    (
        "Allocation gratuite",
        "Une partie des quotas est donnée gratuitement à certains secteurs, comme le ciment. "
        "Cette part baisse avec l'arrivée du mécanisme d'ajustement aux frontières (CBAM).",
    ),
    (
        "Pass-through",
        "La part du coût carbone que l'entreprise répercute sur ses clients. À 1, le client paie tout ; "
        "à 0, l'entreprise garde tout le coût.",
    ),
    (
        "Climate VaR",
        "La valeur actuelle des coûts carbone nets futurs, divisée par la valeur d'entreprise. Elle dit "
        "quelle part de la valeur disparaîtrait si le marché comptait tout ce coût.",
    ),
    (
        "Carbon beta",
        "La sensibilité du rendement d'une action aux variations du prix du quota, une fois le marché "
        "général et l'énergie pris en compte.",
    ),
    (
        "Scénario",
        "Une trajectoire du prix du CO2 jusqu'en 2035. Nous simulons des milliers de chemins autour de "
        "chaque trajectoire pour mesurer l'incertitude.",
    ),
]


# ---------------------------------------------------------------- 2. the data
SOURCES = [
    # (source, contenu, statut, fichier ou dossier vérifié)
    (
        "Registre de l'Union (Commission européenne)",
        "Émissions vérifiées et allocation gratuite par installation, opérateur aérien et armateur, 2021-2025",
        "Public, dans le dépôt",
        "verified_emissions_2025_en.xlsx",
    ),
    (
        "Registre de l'Union, fichier de conformité",
        "Totaux de la phase 4, pour compléter les déclarations 2025 tardives",
        "Public, dans le dépôt",
        "compliance_2025_code_en.xlsx",
    ),
    (
        "Registre UK ETS",
        "Émissions et allocation au Royaume-Uni (vols UK, cimenteries britanniques)",
        "Public, dans le dépôt",
        "uk_ets_compliance_2026.xlsx",
    ),
    (
        "ICAP Allowance Price Explorer",
        "Prix quotidiens des quotas EUA",
        "Public, dans le dépôt",
        "icap-graph-price-data-*.csv",
    ),
    (
        "Climate TRACE",
        "Cimenteries européennes et propriétaires, pour un contrôle croisé",
        "Public, dans le dépôt",
        "climatetrace_cement_europe.tsv",
    ),
    (
        "Bloomberg",
        "Multiples, EBITDA prévu, dette nette, capitalisation ; rendements hebdomadaires en EUR 2018-2026",
        "Sous licence, absent du dépôt public",
        C.BLOOMBERG_FILE,
    ),
    (
        "TPI Centre (LSE)",
        "Objectifs de réduction d'intensité carbone (test de robustesse)",
        "Sous licence d'usage, absent du dépôt",
        "tpi",
    ),
]


def step_data() -> None:
    _header("Étape 2", "Découvrir les données")
    st.markdown(
        '<p class="lead">Le travail repose sur deux types de données. Les données d\'émissions viennent des '
        "registres publics du marché carbone, et nous les avons gardées dans le dépôt. Les données de marché "
        "viennent de Bloomberg : elles sont sous licence, donc elles ne sont pas publiées. L'application utilise "
        "seulement les résultats déjà calculés, ce qui permet de tout explorer sans ces fichiers.</p>",
        unsafe_allow_html=True,
    )

    st.subheader("Les sources")
    rows = []
    for source, content, licence, fname in SOURCES:
        present = any(C.RAW.glob(fname)) if "*" in fname else (C.RAW / fname).exists()
        rows.append(
            {
                "Source": source,
                "Contenu": content,
                "Statut": licence,
                "Fichier brut présent ici": "oui" if present else "non",
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        "Les fichiers bruts ne sont jamais téléchargeables depuis l'application. La dernière colonne dit "
        "seulement si le fichier existe sur la machine qui fait tourner l'application."
    )

    comp = table("companies")
    cov = table("coverage")
    if comp is not None:
        st.subheader(f"Les {len(comp)} entreprises")
        d = comp.copy()
        d["uk_e2025_t"] = d["uk_e2025_t"].fillna(0.0)
        d["total_mt"] = (d["e2025_t"] + d["uk_e2025_t"]) / 1e6
        d = d.sort_values(["sector", "total_mt"], ascending=[True, True])
        fig = go.Figure()
        for s in SECTOR_ORDER:
            g = d[d["sector"] == s]
            if g.empty:
                continue
            fig.add_bar(
                y=g["company"],
                x=g["e2025_t"] / 1e6,
                orientation="h",
                name=f"{sector_label(s)} (EU ETS)",
                marker_color=SECTOR_COLORS[s],
                hovertemplate="%{y}<br>EU ETS 2025 : %{x:.2f} Mt CO2<extra></extra>",
            )
            fig.add_bar(
                y=g["company"],
                x=g["uk_e2025_t"] / 1e6,
                orientation="h",
                name=f"{sector_label(s)} (UK ETS)",
                marker_color=SECTOR_COLORS[s],
                marker_opacity=0.45,
                hovertemplate="%{y}<br>UK ETS 2025 : %{x:.2f} Mt CO2<extra></extra>",
            )
        fig.update_layout(
            barmode="stack",
            xaxis_title="Émissions vérifiées 2025 (millions de tonnes de CO2)",
            title="Émissions couvertes par un marché carbone, 2025",
        )
        _plot(fig, height=max(420, 22 * len(d)))
        with st.expander("Voir le tableau des émissions"):
            show = d[
                [
                    "company",
                    "sector",
                    "hq_country",
                    "e2025_t",
                    "uk_e2025_t",
                    "free_alloc_ratio_2025",
                    "n_accounts",
                    "min_confidence",
                ]
            ].rename(
                columns={
                    "company": "Entreprise",
                    "sector": "Secteur",
                    "hq_country": "Siège",
                    "e2025_t": "EU ETS 2025 (t CO2)",
                    "uk_e2025_t": "UK ETS 2025 (t CO2)",
                    "free_alloc_ratio_2025": "Part allouée gratuitement (EU)",
                    "n_accounts": "Comptes du registre",
                    "min_confidence": "Confiance du rattachement",
                }
            )
            show["Secteur"] = show["Secteur"].map(sector_label)
            st.dataframe(
                show,
                hide_index=True,
                width="stretch",
                column_config={
                    "Part allouée gratuitement (EU)": st.column_config.NumberColumn(format="%.2f"),
                    "EU ETS 2025 (t CO2)": st.column_config.NumberColumn(format="%.0f"),
                    "UK ETS 2025 (t CO2)": st.column_config.NumberColumn(format="%.0f"),
                },
            )

    if cov is not None:
        st.subheader("Couverture")
        st.markdown("Quelle part des émissions de chaque secteur dans l'EU ETS notre échantillon représente :")
        ordered = cov.set_index("sector").loc[[s for s in SECTOR_ORDER if s in set(cov["sector"])]].reset_index()
        cols = st.columns(len(ordered))
        for col, (_, r) in zip(cols, ordered.iterrows(), strict=True):
            col.metric(
                sector_label(r["sector"]),
                pct(r["coverage"], 0),
                help=f"{num(r['universe_t'] / 1e6, 1)} Mt sur {num(r['eu_total_t'] / 1e6, 1)} Mt en 2025",
            )

    st.subheader("Limites des données")
    items = []
    if cov is not None and "shipping" in set(cov["sector"]):
        ship = float(cov.set_index("sector").loc["shipping", "coverage"])
        items.append(
            f"Pour le transport maritime, l'échantillon ne couvre que {pct(ship, 0)} des émissions : "
            "beaucoup d'armateurs ne sont pas cotés ou ne sont pas européens."
        )
    items.append(
        "Le fichier d'avril 2026 du registre était incomplet pour 2025. Nous avons reconstruit 2025 à "
        "partir du total cumulé de la phase 4 publié en octobre."
    )
    items.append(
        "Les comptes du registre sont rattachés aux groupes cotés par des règles de correspondance sur les "
        "noms (data/mappings/operator_to_company.csv), avec un niveau de confiance pour chaque groupe."
    )
    for comp_name, reason in C.EXCLUDE_FROM_REGRESSION.items():
        items.append(f"{comp_name} est exclu des régressions de valorisation : {reason}.")
    items.append(
        "Les données de marché sont une photographie à une date donnée (fichier "
        f"{C.BLOOMBERG_FILE}) : EBITDA et valeur d'entreprise restent fixes dans les simulations."
    )
    st.markdown("\n".join(f"- {i}" for i in items))

    with st.expander("État des fichiers de résultats lus par l'application"):
        st.dataframe(R.status(), hide_index=True, width="stretch")


# ---------------------------------------------------------------- 3. the method
PIPELINE_STEPS = [
    ("1. Données", "registres EU et UK ETS, Bloomberg, prix ICAP"),
    ("2. Prix du carbone", "{n_scen} scénarios, marche aléatoire log-normale"),
    ("3. Simulations", "{n_sims} tirages Monte Carlo du coût net 2026-2035"),
    ("4. Exposition", "Climate VaR, coût / EBITDA 2030"),
    ("5. Tests de marché", "multiples, carbon beta, pass-through implicite"),
]


def _pipeline_html(n_scen, n_sims) -> str:
    """Pipeline diagram as HTML boxes that wrap on small screens (a fixed-width image would shrink too much)."""
    boxes = []
    for i, (name, text) in enumerate(PIPELINE_STEPS):
        last = i == len(PIPELINE_STEPS) - 1
        style = "border-color:#d9480f;background:#fde8de" if last else ""
        boxes.append(
            f'<div class="pipe-box" style="{style}"><b>{name}</b><br>{text.format(n_scen=n_scen, n_sims=n_sims)}</div>'
        )
    return '<div class="pipe">' + '<div class="pipe-arrow">→</div>'.join(boxes) + "</div>"


def step_method() -> None:
    _header("Étape 3", "Comprendre la méthode")
    stage1 = table("stage1")
    summ = summary()
    n_scen = stage1["scenario"].nunique() if stage1 is not None else "?"
    n_sims = (summ or {}).get("run", {}).get("n_sims", C.N_SIMS)
    st.markdown(
        '<p class="lead">Le calcul suit cinq étapes. Chacune utilise le résultat de la précédente, et tout est '
        "lancé par une seule commande (make run). La graine aléatoire est fixée, donc on retrouve les mêmes "
        "chiffres à chaque exécution avec les mêmes données.</p>",
        unsafe_allow_html=True,
    )
    st.markdown(_pipeline_html(n_scen, f"{n_sims:,}".replace(",", "\u202f")), unsafe_allow_html=True)

    sc = ", ".join(R.scenario_label(s) for s in R.scenario_order(stage1["scenario"])) if stage1 is not None else ""
    with st.expander("Le prix du carbone", expanded=True):
        st.markdown(
            f"Les scénarios calculés sont : {sc}. Le scénario de marché suit la courbe des contrats à terme EUA "
            "et les autres vont en ligne droite jusqu'au prix visé en 2030, puis montent de "
            f"{pct(C.POST_2030_PRICE_GROWTH, 0)} par an. Autour de chaque trajectoire, le prix suit une marche "
            "aléatoire en logarithme, donc l'incertitude grandit avec l'horizon."
        )
        if summ is not None:
            st.markdown(
                f"La volatilité annuelle utilisée est {pct(summ['price_sigma'])}, estimée sur les "
                "variations sur 52 semaines du contrat à terme EUA (données hebdomadaires Bloomberg)."
            )
    with st.expander("Climate VaR"):
        st.markdown(
            "Pour chaque année t entre 2026 et 2035, le coût net d'une entreprise est le coût des quotas "
            "qu'elle doit acheter, plus les autres obligations (carburants durables pour l'aviation, "
            "FuelEU pour le maritime), moins ce qu'elle répercute sur ses clients :"
        )
        st.latex(
            r"\text{coût net}_t = \underbrace{E_t\, s_t\, P_t}_{\text{quotas achetés}} + A_t"
            r" - \pi\,(E_t P_t + A_t)"
        )
        st.markdown(
            "E est l'émission, s la part non couverte par l'allocation gratuite, P le prix du quota, A "
            "les autres coûts réglementaires et π le pass-through. La Climate VaR est la valeur actuelle "
            "de ces coûts (avec une valeur terminale après 2035) divisée par la valeur d'entreprise :"
        )
        st.latex(r"\text{Climate VaR} = \frac{\sum_t \text{coût net}_t\,(1+r)^{-(t-2025)} + \text{VT}}{\text{EV}}")
        st.markdown(
            f"Le taux d'actualisation r vaut {pct(C.DISCOUNT_RATE, 0)} (testé entre "
            f"{pct(C.DISCOUNT_RATE_RANGE[0], 0)} et {pct(C.DISCOUNT_RATE_RANGE[1], 0)}). Une Climate VaR "
            "négative est possible : cela veut dire que l'entreprise récupère plus que ce qu'elle paie, "
            "par exemple quand des quotas gratuits sont quand même facturés aux clients."
        )
    with st.expander("Pass-through"):
        st.markdown(
            "Le pass-through π est tiré au hasard dans une fourchette tirée des études publiées, "
            "différente selon le secteur :"
        )
        rows = [{"Groupe": k.replace("_", " "), "Bas": lo, "Haut": hi} for k, (lo, hi) in C.PASS_THROUGH.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.markdown(
            "Dans les tests de marché, nous faisons l'inverse : nous laissons les rendements des actions "
            "nous dire quel π le marché semble utiliser, puis nous comparons avec ces fourchettes."
        )
    with st.expander("Carbon beta et tests de marché"):
        st.markdown(
            "Si le marché comptait tout le coût carbone, une hausse de 1 % du prix du quota ferait "
            "baisser l'action d'environ (valeur actuelle des coûts liés au prix) / capitalisation. Nous "
            "estimons sur données hebdomadaires :"
        )
        st.latex(
            r"r_{it} = a_i + b_i\, r^{\text{marché}}_t + \kappa\, c^*_i\, r^{\text{EUA}}_t + "
            r"\text{énergie} + e_{it}"
        )
        st.markdown(
            "c* est le carbon beta prévu par les simulations. Si κ = 1, les cours suivent ce que "
            "prévoit notre modèle ; si κ = 0, ils ignorent le prix du carbone. Le premier test, sur les "
            "multiples EV/EBITDA, pose la même question en niveaux avec un coefficient θ."
        )


# ---------------------------------------------------------------- 4. explore
def _filters(stage1: pd.DataFrame):
    sectors_avail = [s for s in SECTOR_ORDER if s in set(stage1["sector"])]
    scenarios = R.scenario_order(stage1["scenario"])
    c1, c2, c3 = st.columns([2, 2, 1.4])
    with c1:
        sectors = st.multiselect(
            "Secteurs", sectors_avail, default=sectors_avail, format_func=sector_label, key="f_sectors"
        )
    comp_opts = sorted(stage1.loc[stage1["sector"].isin(sectors), "company"].unique())
    with c2:
        companies = st.multiselect(
            "Entreprises (vide = toutes)", comp_opts, key="f_companies", placeholder="Toutes les entreprises"
        )
    with c3:
        scenario = st.selectbox("Scénario de prix", scenarios, format_func=R.scenario_label, key="f_scenario")
    st.caption(
        "Seuls les scénarios réellement simulés sont proposés. Aucune valeur n'est interpolée entre eux. "
        + ", ".join(C.EXCLUDE_FROM_REGRESSION)
        + " n'est pas affiché, comme dans le rapport : sa valeur d'entreprise n'est pas comparable."
    )
    return sectors, [c for c in companies if c in comp_opts], scenario


def _interval_chart(d: pd.DataFrame, mid: str, lo: str, hi: str, title: str, xlabel: str) -> None:
    d = d.assign(o=d["sector"].map({s: i for i, s in enumerate(SECTOR_ORDER)})).sort_values(
        ["o", mid], ascending=[False, True]
    )
    fig = go.Figure()
    for s in SECTOR_ORDER:
        g = d[d["sector"] == s]
        if g.empty:
            continue
        fig.add_scatter(
            x=100 * g[mid],
            y=g["company"],
            mode="markers",
            name=sector_label(s),
            marker=dict(color=SECTOR_COLORS[s], size=10, line=dict(color="white", width=1)),
            error_x=dict(
                type="data",
                symmetric=False,
                array=100 * (g[hi] - g[mid]),
                arrayminus=100 * (g[mid] - g[lo]),
                color=SECTOR_COLORS[s],
                thickness=2,
            ),
            hovertemplate="%{y}<br>médiane %{x:.1f} %<extra></extra>",
        )
    fig.add_vline(x=0, line_color=MUTED, line_width=1)
    fig.update_layout(
        title=title, xaxis_title=xlabel, yaxis=dict(categoryorder="array", categoryarray=list(d["company"]))
    )
    _plot(fig, height=max(380, 26 * len(d) + 120))


def step_explore() -> None:
    _header("Étape 4", "Explorer les résultats")
    stage1 = table("stage1")
    if stage1 is None:
        return
    excluded = list(C.EXCLUDE_FROM_REGRESSION)
    stage1 = stage1[~stage1["company"].isin(excluded)]
    sectors, companies, scenario = _filters(stage1)
    if not sectors:
        st.info("Choisissez au moins un secteur.")
        return
    sel = R.filter_exposure(stage1, sectors, companies or None, scenario)
    all_sc = R.filter_exposure(stage1, sectors, companies or None)
    if sel.empty:
        st.info("Aucune entreprise ne correspond à ces filtres.")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Entreprises", sel["company"].nunique())
    m2.metric(
        "Climate VaR médiane",
        pct(sel["cvar_p50"].median()),
        help="Médiane des médianes, en % de la valeur d'entreprise",
    )
    m3.metric(
        "Coût net / EBITDA 2030", pct(sel["cost_ebitda_p50"].median()), help="Médiane des entreprises sélectionnées"
    )
    m4.metric(
        "Risque d'actif échoué > 50 %",
        int((sel["p_stranded_2035"] > 0.5).sum()),
        help=f"Nombre d'entreprises dont la probabilité que le coût net dépasse "
        f"{pct(C.STRANDED_THRESHOLD, 0)} de l'EBITDA une année avant 2035 est supérieure à 50 %",
    )

    t1, t2, t3, t4, t5 = st.tabs(["Exposition", "Scénarios", "Pass-through", "Carbon beta", "Tableau et export"])
    with t1:
        _interval_chart(
            sel,
            "cvar_p50",
            "cvar_p5",
            "cvar_p95",
            f"Climate VaR, {R.scenario_label(scenario)}",
            "% de la valeur d'entreprise (médiane et intervalle 5 %-95 %)",
        )
        st.caption(
            "Le point est la médiane des tirages Monte Carlo, le trait va du 5e au 95e centile. Cet "
            "intervalle mesure l'incertitude des hypothèses simulées (prix, émissions, pass-through), pas "
            "une erreur d'estimation statistique."
        )
        _interval_chart(
            sel,
            "cost_ebitda_p50",
            "cost_ebitda_p5",
            "cost_ebitda_p95",
            "Coût carbone net en 2030, rapporté à l'EBITDA",
            "% de l'EBITDA prévu (médiane et 5 %-95 %)",
        )
    with t2:
        order = R.scenario_order(all_sc["scenario"])
        piv = all_sc.pivot_table(index="company", columns="scenario", values="cvar_p50")[order]
        sector_of = all_sc.drop_duplicates("company").set_index("company")["sector"]
        piv = piv.loc[sorted(piv.index, key=lambda c: (SECTOR_ORDER.index(sector_of[c]), c))]
        fig = go.Figure()
        shades = ["#8a8f96", "#bcd7f6", "#5b9ee8", "#1f5fae", "#103a6d"]
        for i, s in enumerate(order):
            fig.add_bar(
                x=piv.index,
                y=100 * piv[s],
                name=R.scenario_label(s),
                marker_color=shades[i % len(shades)],
                hovertemplate="%{x}<br>%{y:.1f} %<extra>" + R.scenario_label(s) + "</extra>",
            )
        fig.update_layout(
            barmode="group",
            title="Climate VaR médiane par scénario",
            yaxis_title="% de la valeur d'entreprise",
            xaxis_tickangle=-45,
        )
        _plot(fig, height=480)
        st.caption(
            "Chaque barre est un scénario simulé. Les scénarios Bas, Central et Haut fixent le prix de 2030 "
            "; le scénario de marché suit la courbe des contrats à terme."
        )
    with t3:
        _pass_through_tab(sectors, companies)
    with t4:
        _carbon_beta_tab(sectors, companies)
    with t5:
        cols = {
            "company": "Entreprise",
            "sector": "Secteur",
            "scenario": "Scénario",
            "cvar_p5": "Climate VaR p5",
            "cvar_p50": "Climate VaR médiane",
            "cvar_p95": "Climate VaR p95",
            "cost2030_meur_p50": "Coût net 2030 (M EUR, médiane)",
            "cost_ebitda_p50": "Coût net / EBITDA 2030",
            "pv_net_meur_p50": "Valeur actuelle des coûts nets (M EUR)",
            "p_stranded_2035": "P(actif échoué)",
            "stranded_year_p50": "Année de bascule (chemin médian)",
            "net_debt_ebitda_now": "Dette nette / EBITDA actuelle",
            "net_debt_ebitda_2030_p50": "Dette nette / EBITDA 2030",
        }
        out = sel[list(cols)].rename(columns=cols)
        st.dataframe(
            out,
            hide_index=True,
            width="stretch",
            column_config={
                c: st.column_config.NumberColumn(format="percent")
                for c in [
                    "Climate VaR p5",
                    "Climate VaR médiane",
                    "Climate VaR p95",
                    "Coût net / EBITDA 2030",
                    "P(actif échoué)",
                ]
            },
        )
        st.caption(
            "Ratios exprimés en part (0,10 = 10 %). Montants en millions d'euros, en valeur médiane des tirages."
        )
        st.download_button(
            "Télécharger la sélection (CSV)",
            sel.to_csv(index=False).encode("utf-8"),
            file_name=f"exposition_{scenario.split(' ')[0].lower()}.csv",
            mime="text/csv",
        )


def _pass_through_tab(sectors, companies) -> None:
    pt = table("pass_through")
    gap = table("pricing_gap")
    if pt is None:
        return
    lit = {
        "aviation": [("point à point", C.PASS_THROUGH["aviation"]), ("réseau", C.PASS_THROUGH["aviation_network"])],
        "cement": [("", C.PASS_THROUGH["cement"])],
        "shipping": [(k.split("_")[1], v) for k, v in C.PASS_THROUGH.items() if k.startswith("shipping_")],
    }
    p = pt[pt["sector"].isin(sectors)].set_index("sector")
    fig = go.Figure()
    for s in [x for x in SECTOR_ORDER if x in p.index]:
        lo = min(r[0] for _, r in lit[s])
        hi = max(r[1] for _, r in lit[s])
        fig.add_shape(
            type="rect",
            x0=lo,
            x1=hi,
            y0=sector_label(s),
            y1=sector_label(s),
            line=dict(width=18, color="rgba(95,100,107,0.25)"),
            xref="x",
            yref="y",
        )
        fig.add_scatter(
            x=[p.loc[s, "implied_pass_through"]],
            y=[sector_label(s)],
            mode="markers",
            marker=dict(color=SECTOR_COLORS[s], size=13, line=dict(color="white", width=1)),
            error_x=dict(
                type="data",
                symmetric=False,
                array=[p.loc[s, "ci90_high"] - p.loc[s, "implied_pass_through"]],
                arrayminus=[p.loc[s, "implied_pass_through"] - p.loc[s, "ci90_low"]],
                color=SECTOR_COLORS[s],
                thickness=2.5,
            ),
            name=sector_label(s),
            hovertemplate="π implicite %{x:.2f}<extra></extra>",
        )
    fig.add_scatter(
        x=[None],
        y=[None],
        mode="lines",
        line=dict(color="rgba(95,100,107,0.35)", width=10),
        name="Fourchette des études (hypothèse du modèle)",
    )
    fig.update_layout(
        title="Pass-through implicite dans les cours (IC 90 %) et fourchette des études",
        xaxis_title="part du coût carbone payée par les clients",
        xaxis_range=[0, 1.3],
    )
    _plot(fig, height=320)
    st.markdown(
        " ".join(
            f"{sector_label(s)} : {num(p.loc[s, 'implied_pass_through'])} [{num(p.loc[s, 'ci90_low'])} ; "
            f"{num(p.loc[s, 'ci90_high'])}], estimé sur {int(p.loc[s, 'firms'])} entreprises et "
            f"{int(p.loc[s, 'weeks'])} semaines."
            for s in p.index
        )
    )
    st.caption(
        "Le pass-through implicite est le π qui rend les rendements hebdomadaires cohérents avec "
        "l'exposition simulée. Un écart avec la fourchette des études veut dire que le marché valorise ces "
        "entreprises comme si elles répercutaient plus (ou moins) que ce que mesurent les études."
    )
    if gap is None:
        return
    g = gap[gap["sector"].isin(sectors) & ~gap["company"].isin(list(C.EXCLUDE_FROM_REGRESSION))]
    if companies:
        g = g[g["company"].isin(companies)]
    if g.empty:
        return
    _interval_chart(
        g,
        "pricing_gap",
        "pricing_gap_ci90_low",
        "pricing_gap_ci90_high",
        "Pricing gap : valeur qui repose sur un pass-through au-dessus des études",
        "% de la capitalisation (IC 90 % du pass-through implicite)",
    )
    st.caption(
        "Pricing gap = (π implicite du secteur - π supposé pour l'entreprise) x valeur actuelle de tous "
        "les quotas utilisés / capitalisation. Positif : le cours suppose plus de répercussion que les "
        "études. L'intervalle ne reprend que l'incertitude sur π implicite."
    )
    st.download_button(
        "Télécharger le pricing gap filtré (CSV)",
        g.to_csv(index=False).encode("utf-8"),
        file_name="pricing_gap_selection.csv",
        mime="text/csv",
    )


def _carbon_beta_tab(sectors, companies) -> None:
    b = table("carbon_betas")
    k = table("kappa")
    if b is None:
        return
    d = b[b["sector"].isin(sectors)].dropna(subset=["predicted_carbon_beta"])
    if companies:
        d = d[d["company"].isin(companies)]
    fig = go.Figure()
    for s in SECTOR_ORDER:
        g = d[d["sector"] == s]
        if g.empty:
            continue
        fig.add_scatter(
            x=g["predicted_carbon_beta"],
            y=g["carbon_beta"],
            mode="markers",
            name=sector_label(s),
            text=g["company"],
            marker=dict(color=SECTOR_COLORS[s], size=10, line=dict(color="white", width=1)),
            error_y=dict(type="data", array=1.645 * g["carbon_beta_se"], color=SECTOR_COLORS[s], thickness=1),
            hovertemplate="%{text}<br>prévu %{x:.3f}<br>estimé %{y:.3f}<extra></extra>",
        )
    if not d.empty:
        lo = min(d["predicted_carbon_beta"].min(), 0) - 0.05
        fig.add_scatter(
            x=[lo, 0.05],
            y=[lo, 0.05],
            mode="lines",
            line=dict(color=INK, dash="dash", width=1),
            name="Prix entièrement intégré (pente 1)",
        )
        if k is not None:
            main = k[(k["sample"] == "2021-2026") & (k["term"] == "all")]
            if len(main):
                kap = float(main["kappa"].iat[0])
                fig.add_scatter(
                    x=[lo, 0.05],
                    y=[kap * lo, kap * 0.05],
                    mode="lines",
                    line=dict(color=ACCENT, width=2),
                    name=f"Estimation groupée κ = {num(kap)}",
                )
    fig.update_layout(
        title="Les actions bougent-elles avec le prix du quota ?",
        xaxis_title="carbon beta prévu par les simulations",
        yaxis_title="carbon beta estimé (IC 90 %)",
    )
    _plot(fig, height=460)
    if k is not None:
        lab = {"all": "Toutes les entreprises", **{s: sector_label(s) for s in SECTOR_ORDER}}
        kt = k.assign(term=k["term"].map(lambda t: lab.get(t, t)))[
            ["sample", "term", "kappa", "se", "p_vs_0", "p_vs_1", "n"]
        ]
        kt.columns = ["Échantillon", "Groupe", "κ", "Écart-type", "p (κ = 0)", "p (κ = 1)", "Observations"]
        st.dataframe(
            kt,
            hide_index=True,
            width="stretch",
            column_config={
                "κ": st.column_config.NumberColumn(format="%.2f"),
                "Écart-type": st.column_config.NumberColumn(format="%.2f"),
                "p (κ = 0)": st.column_config.NumberColumn(format="%.3f"),
                "p (κ = 1)": st.column_config.NumberColumn(format="%.2e"),
            },
        )
        st.caption(
            "Écarts-types groupés par semaine. κ = 1 : les cours suivent l'exposition simulée ; κ = 0 : ils "
            "ignorent le prix du carbone ; κ < 0 : les entreprises les plus exposées montent quand le "
            "quota monte."
        )


# ---------------------------------------------------------------- 5. conclusions
def _other_share(stage1: pd.DataFrame, sector: str) -> float | None:
    """Median share of the simulated net cost that does not depend on the carbon price (SAF, FuelEU premia),
    Market scenario, firms with a positive net cost."""
    d = stage1[(stage1["scenario"] == "Market") & (stage1["sector"] == sector)]
    if "pv_other_meur_p50" not in d:
        return None
    d = d[d["pv_net_meur_p50"] > 0]
    return float((d["pv_other_meur_p50"] / d["pv_net_meur_p50"]).median()) if len(d) else None


def _long_short_start() -> int | None:
    """First year of the long/short series (long_short_weekly.csv), or None if it cannot be read."""
    try:
        dates = pd.to_datetime(_table("long_short", R.file_version(R.SPECS["long_short"].path))["date"])
    except (R.ResultError, ValueError):
        return None
    return int(dates.min().year)


def _reading(pt: pd.DataFrame | None, summ: dict | None) -> str | None:
    """The interpretation sentence, only when the results support it: every sector's implied pass-through is
    clearly above one half and kappa is clearly below one. Otherwise nothing is claimed."""
    if pt is None or summ is None:
        return None
    if (pt["ci90_low"] > 0.5).all() and summ.get("kappa_p_vs_1", 1.0) < 0.01 and summ["kappa"] < 1:
        return (
            "Interprétation (affichée parce que les résultats ci-dessus la soutiennent) : le marché ne semble "
            "pas ignorer le carbone, il semble plutôt supposer que les entreprises le font payer à leurs clients."
        )
    return None


def step_conclusions() -> None:
    _header("Étape 5", "Conclusions et limites")
    stage1, pt, gap, summ = table("stage1"), table("pass_through"), table("pricing_gap"), summary()
    st.markdown(
        '<p class="lead">Tous les chiffres de cette page sont lus dans les fichiers de résultats. Les '
        "phrases d'interprétation n'apparaissent que si les résultats les soutiennent. Nous séparons ce que "
        "les calculs montrent, les hypothèses sur lesquelles ils reposent, et les limites à garder en tête "
        "pour les interpréter.</p>",
        unsafe_allow_html=True,
    )

    st.subheader("Ce que montrent les résultats")
    items = []
    if stage1 is not None:
        med = _market_median(stage1)
        excl = ", ".join(C.EXCLUDE_FROM_REGRESSION)
        items.append(
            "Climate VaR médiane dans le scénario de marché : "
            + ", ".join(f"{sector_label(s).lower()} {pct(med[s])}" for s in SECTOR_ORDER if s in med)
            + f" de la valeur d'entreprise (hors {excl})."
        )
        scen = [s for s in R.scenario_order(stage1["scenario"]) if R.scenario_price(s) is not None]
        if len(scen) >= 2 and "cement" in set(stage1["sector"]):
            lo, hi = scen[0], scen[-1]
            m_lo, m_hi = _market_median(stage1, lo), _market_median(stage1, hi)
            line = (
                f"Pour le ciment, elle passe de {pct(m_lo['cement'])} ({R.scenario_label(lo)}) à "
                f"{pct(m_hi['cement'])} ({R.scenario_label(hi)})."
            )
            if "aviation" in m_lo:
                line += f" Pour l'aviation, de {pct(m_lo['aviation'])} à {pct(m_hi['aviation'])}."
                # explanation shown only if the simulated costs support it
                share = _other_share(stage1, "aviation")
                if (
                    share is not None
                    and share > 0.5
                    and (m_hi["aviation"] - m_lo["aviation"]) < 0.5 * (m_hi["cement"] - m_lo["cement"])
                ):
                    line += (
                        " L'aviation varie moins : dans le modèle, pour la compagnie médiane, "
                        f"{pct(share, 0)} du coût net simulé vient du surcoût des carburants durables, "
                        "qui ne dépend pas du prix du quota."
                    )
            items.append(line)
            h = stage1[stage1["scenario"] == hi]
            n_cem = int(((h["sector"] == "cement") & (h["p_stranded_2035"] > 0.5)).sum())
            items.append(
                f"Dans le scénario {R.scenario_label(hi)}, {n_cem} cimentier(s) ont plus d'une chance sur "
                f"deux que le coût net dépasse {pct(C.STRANDED_THRESHOLD, 0)} de l'EBITDA avant 2035."
            )
    if pt is not None:
        items.append(
            "Pass-through implicite dans les cours : "
            + " ; ".join(
                f"{sector_label(r.sector).lower()} {num(r.implied_pass_through)} (IC 90 % {num(r.ci90_low)} à "
                f"{num(r.ci90_high)})"
                for r in pt.itertuples()
            )
            + "."
        )
    if gap is not None:
        g = gap[~gap["company"].isin(list(C.EXCLUDE_FROM_REGRESSION))].groupby("sector")["pricing_gap"].median()
        items.append(
            "Pricing gap médian : "
            + ", ".join(f"{sector_label(s).lower()} {pct(v, 0)}" for s, v in g.items())
            + " de la capitalisation."
        )
    if summ is not None:
        theta_txt = (
            f"Test sur les multiples ({summ['n_regression']} entreprises) : θ = {num(summ['theta'])} "
            f"(écart-type {num(summ['theta_se_hc3'])})"
        )
        p0, p1 = summ.get("theta_p_value_vs_0"), summ.get("theta_p_value_vs_1")
        if p0 is not None and p1 is not None and p0 > 0.1 and p1 > 0.1:
            theta_txt += ", qui ne permet de rejeter ni θ = 0 ni θ = 1 : ce test est trop imprécis pour conclure"
        items.append(theta_txt + ".")
        kappa_txt = f"Test sur les rendements : κ = {num(summ['kappa'])} (écart-type {num(summ['kappa_se'])})"
        if summ.get("kappa_p_vs_1", 1.0) < 0.01:
            kappa_txt += (
                ", nettement différent de 1 : les cours des entreprises les plus exposées ne baissent "
                "pas quand le prix du quota monte, comme ils le feraient si elles payaient tout le coût"
            )
        items.append(kappa_txt + ".")
        ls = summ["long_short"]
        since = _long_short_start()
        period = f" depuis {since}" if since else ""
        items.append(
            f"Portefeuille long forte exposition / court faible exposition : {pct(ls['ann_return'])} "
            f"par an{period} sur {ls['weeks']} semaines (t = {num(ls['t_mean'], 1)})."
        )
    st.markdown("\n".join(f"- {i}" for i in items))
    lecture = _reading(pt, summ)
    if pt is not None and "cement" in set(pt["sector"]) and lecture:
        cem = pt.set_index("sector").loc["cement"]
        if cem["ci90_low"] > C.PASS_THROUGH["cement"][1]:
            lecture += (
                f" Pour le ciment, le pass-through implicite ({num(cem['implied_pass_through'])}) est "
                f"au-dessus de la fourchette des études ({num(C.PASS_THROUGH['cement'][0])} à "
                f"{num(C.PASS_THROUGH['cement'][1])}), même en bas de son intervalle de confiance."
            )
    if lecture:
        st.markdown(lecture)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Hypothèses principales")
        st.markdown(
            "\n".join(
                [
                    f"- Horizon explicite {C.FIRST_YEAR}-{C.LAST_YEAR}, puis une valeur terminale.",
                    f"- Taux d'actualisation {pct(C.DISCOUNT_RATE, 0)}, testé à {pct(C.DISCOUNT_RATE_RANGE[0], 0)} et "
                    f"{pct(C.DISCOUNT_RATE_RANGE[1], 0)}.",
                    "- Pass-through tiré dans les fourchettes des études publiées (voir l'étape 3).",
                    "- Baisse annuelle des émissions tirée dans une loi triangulaire par secteur : "
                    + ", ".join(f"{sector_label(s).lower()} {pct(v[1])} en mode" for s, v in C.EMISSION_DECLINE.items())
                    + ".",
                    "- EBITDA et valeur d'entreprise fixés à leur niveau actuel (consensus Bloomberg).",
                    "- Chocs de prix log-normaux ; une version à queues épaisses (Student-t) sert de test "
                    "de robustesse.",
                ]
            )
        )
    with c2:
        st.subheader("Limites d'interprétation")
        cov = table("coverage")
        ship = (
            f" ({pct(float(cov.set_index('sector').loc['shipping', 'coverage']), 0)} des émissions)"
            if cov is not None and "shipping" in set(cov["sector"])
            else ""
        )
        st.markdown(
            "\n".join(
                [
                    "- Tout ce qui fait monter les entreprises exposées quand le quota monte (activité, protection par "
                    "le CBAM) est lu comme du pass-through. Une étude d'événements sur les annonces ETS et CBAM "
                    "permettrait de séparer ces effets.",
                    "- Pas de réaction de la demande à la hausse des prix.",
                    f"- Couverture faible du transport maritime{ship}.",
                    f"- Le test sur les multiples n'a que {summ['n_regression'] if summ else '?'} observations.",
                    "- Les intervalles des simulations reflètent nos hypothèses, pas toutes les incertitudes "
                    "possibles.",
                    "- Ces résultats ne sont pas un conseil d'investissement.",
                ]
            )
        )
    st.caption("Plus de détails dans la section Limitations du rapport (étape 6).")


# ---------------------------------------------------------------- 6. the paper
def _md5(path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


@st.cache_data(show_spinner=False)
def _pdf_bytes(path_str: str, _version: tuple[int, int]) -> bytes:
    with open(path_str, "rb") as f:
        return f.read()


def step_report() -> None:
    _header("Étape 6", "Lire le rapport")
    pdf = R.PAPER_PDF if R.PAPER_PDF.exists() else None
    st.markdown(
        '<p class="lead">Le rapport complet décrit les données, la méthode et les résultats, avec les '
        "références des études utilisées pour les hypothèses.</p>",
        unsafe_allow_html=True,
    )
    st.info(
        "Le PDF est compilé à part, depuis paper/main.tex. Relancer les calculs (make run) met à jour les "
        "CSV, les figures et les tableaux LaTeX dans paper/tables, mais ne recompile pas le PDF : les chiffres "
        "du rapport peuvent donc différer de ceux de l'application tant qu'il n'est pas recompilé."
    )
    if pdf is None:
        st.error("paper/main.pdf est introuvable dans cette copie du dépôt.")
        st.link_button("Ouvrir le rapport sur la page du projet", PROJECT_PDF)
        return
    data = _pdf_bytes(str(pdf), R.file_version(pdf))
    c1, c2 = st.columns(2)
    c1.download_button(
        "Télécharger le rapport (PDF)",
        data,
        file_name="who-pays-for-carbon.pdf",
        mime="application/pdf",
        type="primary",
        width="stretch",
    )
    c2.link_button("Ouvrir la version en ligne", PROJECT_PDF, width="stretch")
    if R.DOCS_PDF.exists() and _md5(R.DOCS_PDF) != _md5(pdf):
        st.warning(
            "docs/paper.pdf (la copie publiée sur la page du projet) diffère de paper/main.pdf. "
            "L'application affiche paper/main.pdf."
        )
    try:
        st.pdf(data, height=900)
    except Exception as err:  # noqa: BLE001 - the viewer is optional (streamlit[pdf]); fall back to the buttons
        st.warning(
            "L'affichage intégré n'est pas disponible ici "
            f"({type(err).__name__}). Utilisez le bouton de téléchargement ou la version en ligne."
        )


STEPS: list[tuple[str, Callable[[], None]]] = [
    ("Comprendre la question", step_question),
    ("Découvrir les données", step_data),
    ("Comprendre la méthode", step_method),
    ("Explorer les résultats", step_explore),
    ("Conclusions et limites", step_conclusions),
    ("Lire le rapport", step_report),
]
