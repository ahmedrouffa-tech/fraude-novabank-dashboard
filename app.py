"""
Dashboard NovaBank — détection de fraude (Jour 5).

Lancement :  python app.py   puis ouvrir http://127.0.0.1:8050

Prérequis : avoir exécuté les notebooks 01 à 04 (le dashboard CHARGE le modèle sérialisé
models/final_model.joblib, il ne ré-entraîne rien).
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dash_table, dcc, html
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

from src.features import engineer_features  # noqa: E402
from src.preprocessing import ALL_FEATURES, get_output_feature_names  # noqa: E402

# ----------------------------------------------------------------------------
# Chargement : modèle sérialisé + données (aucun ré-entraînement)
# ----------------------------------------------------------------------------
bundle = joblib.load(BASE / "models" / "final_model.joblib")
PIPELINE = bundle["pipeline"]
THRESHOLD_RETAINED = float(bundle["threshold"])
COST_FP_DEFAULT = float(bundle["cost_false_positive"])

# Jeu de test : données jamais vues par le modèle ni pour le choix du seuil.
TEST = pd.read_csv(BASE / "data" / "processed" / "test.csv")
Y_TEST = TEST["is_fraud"].values
AMOUNT_TEST = TEST["amount"].values
P_TEST = PIPELINE.predict_proba(TEST[ALL_FEATURES])[:, 1]

# Historique complet : utilisé uniquement pour l'analyse descriptive des patterns.
FULL = engineer_features(pd.read_csv(BASE / "data" / "transactions.csv"))
CATEGORIES = sorted(FULL["merchant_category"].unique())

PR_AUC = average_precision_score(Y_TEST, P_TEST)
ROC_AUC = roc_auc_score(Y_TEST, P_TEST)
THRESHOLD_GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)

# Explications locales (bonus) : SHAP sur le Random Forest, si disponible.
try:
    import shap

    EXPLAINER = shap.TreeExplainer(PIPELINE.named_steps["clf"])
    FEATURE_NAMES = get_output_feature_names(PIPELINE.named_steps["prep"])
except Exception:  # shap absent ou incompatible : le dashboard fonctionne sans
    EXPLAINER = None
    FEATURE_NAMES = []

LABELS = {
    "amount_ratio_to_avg": "Montant vs habitude du client",
    "amount_deviation_abs": "Écart au montant habituel (€)",
    "distance_from_home_km": "Distance au domicile",
    "hour": "Heure",
    "velocity_score": "Vélocité (transactions + refus)",
    "account_age_days": "Ancienneté du compte",
    "amount": "Montant",
    "txn_last_hour": "Transactions dernière heure",
    "avg_amount_30d": "Montant moyen sur 30 jours",
    "num_declines_today": "Refus du jour",
    "card_present": "Carte présente",
    "foreign_country": "Transaction à l'étranger",
    "card_not_present_and_foreign": "Carte absente + étranger",
    "is_night_txn": "Transaction de nuit",
    "is_high_risk_category": "Catégorie de commerçant à risque",
    "distance_x_foreign": "Distance × étranger",
}


def pretty(name):
    if name.startswith("merchant_category_"):
        return "Commerçant : " + name.replace("merchant_category_", "")
    return LABELS.get(name, name)


# ----------------------------------------------------------------------------
# Fonctions métier (pures, testables sans serveur)
# ----------------------------------------------------------------------------
def confusion_counts(threshold):
    pred = P_TEST >= threshold
    tp = int(((pred) & (Y_TEST == 1)).sum())
    fp = int(((pred) & (Y_TEST == 0)).sum())
    fn = int(((~pred) & (Y_TEST == 1)).sum())
    tn = int(((~pred) & (Y_TEST == 0)).sum())
    return tp, fp, fn, tn


def costs(threshold, cost_fp):
    pred = P_TEST >= threshold
    cost_fn = float(AMOUNT_TEST[(~pred) & (Y_TEST == 1)].sum())  # fraude ratée = montant perdu
    n_fp = int(((pred) & (Y_TEST == 0)).sum())
    return cost_fn, n_fp * cost_fp


def safe_div(a, b):
    return a / b if b else 0.0


def score_transaction(row):
    """Probabilité de fraude d'une transaction saisie (dict de colonnes brutes)."""
    df = engineer_features(pd.DataFrame([row]))
    return float(PIPELINE.predict_proba(df[ALL_FEATURES])[:, 1][0]), df


def local_explanation(df_row, top_k=7):
    """Contributions SHAP (vers « fraude ») des variables pour une transaction."""
    if EXPLAINER is None:
        return None
    x = PIPELINE.named_steps["prep"].transform(df_row[ALL_FEATURES])
    sv = EXPLAINER.shap_values(x)
    sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)
    contrib = pd.Series(sv[0], index=FEATURE_NAMES)
    return contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(top_k)


# ----------------------------------------------------------------------------
# Mise en forme
# ----------------------------------------------------------------------------
BLUE, RED, GREEN, GREY = "#2a5db0", "#c0392b", "#2e8b57", "#6b7280"

CARD = {"background": "white", "border": "1px solid #e5e7eb", "borderRadius": "10px",
        "padding": "14px 18px", "flex": "1", "minWidth": "170px"}
BOX = {"background": "white", "border": "1px solid #e5e7eb", "borderRadius": "10px",
       "padding": "16px", "marginBottom": "16px"}


def kpi(title, value, sub=None, color=BLUE):
    return html.Div([
        html.Div(title, style={"fontSize": "13px", "color": GREY}),
        html.Div(value, style={"fontSize": "28px", "fontWeight": "700", "color": color}),
        html.Div(sub or "", style={"fontSize": "12px", "color": GREY}),
    ], style=CARD)


def empty_fig(msg="Aucune donnée pour ces filtres"):
    fig = go.Figure()
    fig.add_annotation(text=msg, showarrow=False, font={"size": 16, "color": GREY})
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
    return fig


def style_fig(fig, title, height=330):
    fig.update_layout(title=title, height=height, margin=dict(l=40, r=20, t=50, b=40),
                      plot_bgcolor="white", paper_bgcolor="white")
    fig.update_yaxes(gridcolor="#eef0f3")
    return fig


def number_field(label, fid, value, step=1, minimum=0):
    return html.Div([
        html.Label(label, style={"fontSize": "13px", "color": GREY}),
        dcc.Input(id=fid, type="number", value=value, step=step, min=minimum,
                  style={"width": "100%", "padding": "6px"}),
    ], style={"flex": "1", "minWidth": "180px"})


def choice_field(label, fid, options, value):
    return html.Div([
        html.Label(label, style={"fontSize": "13px", "color": GREY}),
        dcc.Dropdown(id=fid, options=options, value=value, clearable=False),
    ], style={"flex": "1", "minWidth": "180px"})


PRESETS = {
    "legit": dict(amount=45.0, hour=14, cat="grocery", dist=3.0, card=1, age=900, tx=0,
                  avg=50.0, foreign=0, declines=0),
    "suspect": dict(amount=480.0, hour=2, cat="electronics", dist=350.0, card=0, age=40,
                    tx=4, avg=60.0, foreign=1, declines=3),
}

# ----------------------------------------------------------------------------
# Application
# ----------------------------------------------------------------------------
app = Dash(__name__, suppress_callback_exceptions=True, title="NovaBank — Fraude")
server = app.server

app.layout = html.Div(
    style={"fontFamily": "system-ui, -apple-system, Segoe UI, sans-serif", "background": "#f5f7fa",
           "minHeight": "100vh", "padding": "20px 28px"},
    children=[
        html.H2("NovaBank — Tableau de bord Risk & Fraud", style={"margin": "0 0 4px"}),
        html.Div("Outil d'aide à la décision pour les analystes fraude. Les indicateurs de "
                 "performance portent sur un jeu de test jamais vu par le modèle.",
                 style={"color": GREY, "marginBottom": "14px"}),

        # Pilotage global : agit sur les alertes, la performance et le scoring.
        html.Div([
            html.Div([
                html.Div("Seuil de décision (alerte si probabilité ≥ seuil)",
                         style={"fontWeight": "600", "marginBottom": "6px"}),
                dcc.Slider(id="threshold", min=0.01, max=0.99, step=0.01, value=THRESHOLD_RETAINED,
                           marks={0.01: "0,01", 0.25: "0,25", 0.5: "0,5", 0.75: "0,75", 0.99: "0,99"},
                           tooltip={"placement": "bottom", "always_visible": True}),
                html.Div(f"Seuil retenu à l'issue de l'analyse (Jour 4) : {THRESHOLD_RETAINED:.2f}",
                         style={"fontSize": "12px", "color": GREY, "marginTop": "4px"}),
            ], style={"flex": "3", "minWidth": "320px"}),
            html.Div([
                html.Div("Coût d'une alerte à tort (€)", style={"fontWeight": "600", "marginBottom": "6px"}),
                dcc.Input(id="cost-fp", type="number", value=COST_FP_DEFAULT, min=0, step=1,
                          style={"width": "120px", "padding": "6px"}),
                html.Div("Une fraude ratée coûte le montant de la transaction.",
                         style={"fontSize": "12px", "color": GREY, "marginTop": "4px"}),
            ], style={"flex": "1", "minWidth": "200px"}),
        ], style={**BOX, "display": "flex", "gap": "30px", "flexWrap": "wrap"}),

        dcc.Tabs(id="tabs", value="kpi", children=[
            dcc.Tab(label="Vue d'ensemble", value="kpi"),
            dcc.Tab(label="Scoring d'une transaction", value="score"),
            dcc.Tab(label="Patterns de fraude", value="patterns"),
            dcc.Tab(label="Performance du modèle", value="perf"),
            dcc.Tab(label="Pilotage du seuil", value="thr"),
        ]),
        html.Div(id="tab-content", style={"marginTop": "16px"}),
    ],
)


@app.callback(Output("tab-content", "children"), Input("tabs", "value"))
def render_tab(tab):
    if tab == "kpi":
        return html.Div([
            html.Div(id="kpi-row", style={"display": "flex", "gap": "14px", "flexWrap": "wrap",
                                          "marginBottom": "16px"}),
            html.Div([html.H4("Alertes à examiner en priorité (jeu de test)", style={"marginTop": 0}),
                      html.Div(id="alerts-table")], style=BOX),
        ])
    if tab == "score":
        o = PRESETS["legit"]
        return html.Div([
            html.Div([
                html.H4("Saisir une transaction", style={"marginTop": 0}),
                html.Div([html.Button("Exemple : transaction habituelle", id="preset-legit", n_clicks=0),
                          html.Button("Exemple : transaction suspecte", id="preset-suspect", n_clicks=0,
                                      style={"marginLeft": "8px"})], style={"marginBottom": "12px"}),
                html.Div([
                    number_field("Montant (€)", "f-amount", o["amount"], 0.01),
                    number_field("Heure (0-23)", "f-hour", o["hour"], 1),
                    choice_field("Catégorie de commerçant", "f-cat",
                                 [{"label": c, "value": c} for c in CATEGORIES], o["cat"]),
                    number_field("Distance du domicile (km)", "f-dist", o["dist"], 0.1),
                ], style={"display": "flex", "gap": "14px", "flexWrap": "wrap", "marginBottom": "10px"}),
                html.Div([
                    choice_field("Carte physique présente ?", "f-card",
                                 [{"label": "Oui", "value": 1}, {"label": "Non (à distance)", "value": 0}], o["card"]),
                    choice_field("Transaction à l'étranger ?", "f-foreign",
                                 [{"label": "Non", "value": 0}, {"label": "Oui", "value": 1}], o["foreign"]),
                    number_field("Ancienneté du compte (jours)", "f-age", o["age"], 1),
                    number_field("Transactions dernière heure", "f-tx", o["tx"], 1),
                ], style={"display": "flex", "gap": "14px", "flexWrap": "wrap", "marginBottom": "10px"}),
                html.Div([
                    number_field("Montant moyen 30 jours (€)", "f-avg", o["avg"], 0.01),
                    number_field("Refus aujourd'hui", "f-declines", o["declines"], 1),
                    html.Div(style={"flex": "2"}),
                ], style={"display": "flex", "gap": "14px", "flexWrap": "wrap", "marginBottom": "14px"}),
                html.Button("Calculer le score", id="btn-score", n_clicks=0,
                            style={"background": BLUE, "color": "white", "border": "none",
                                   "padding": "10px 22px", "borderRadius": "6px", "fontSize": "15px",
                                   "cursor": "pointer"}),
            ], style=BOX),
            html.Div(id="score-result"),
        ])
    if tab == "patterns":
        return html.Div([
            html.Div([
                html.Div([html.Label("Catégories de commerçant"),
                          dcc.Dropdown(id="p-cat", options=[{"label": c, "value": c} for c in CATEGORIES],
                                       value=CATEGORIES, multi=True)], style={"flex": "2", "minWidth": "260px"}),
                html.Div([html.Label("Plage horaire"),
                          dcc.RangeSlider(id="p-hour", min=0, max=23, step=1, value=[0, 23],
                                          marks={0: "0h", 6: "6h", 12: "12h", 18: "18h", 23: "23h"})],
                         style={"flex": "2", "minWidth": "260px"}),
                html.Div([html.Label("Carte présente"),
                          dcc.RadioItems(id="p-card", value="all", inline=True,
                                         options=[{"label": "Tous", "value": "all"},
                                                  {"label": "Oui", "value": 1}, {"label": "Non", "value": 0}])],
                         style={"flex": "1", "minWidth": "180px"}),
                html.Div([html.Label("Étranger"),
                          dcc.RadioItems(id="p-foreign", value="all", inline=True,
                                         options=[{"label": "Tous", "value": "all"},
                                                  {"label": "Oui", "value": 1}, {"label": "Non", "value": 0}])],
                         style={"flex": "1", "minWidth": "180px"}),
            ], style={**BOX, "display": "flex", "gap": "24px", "flexWrap": "wrap"}),
            html.Div(id="p-summary", style={"marginBottom": "12px", "fontWeight": "600"}),
            html.Div([
                html.Div(dcc.Graph(id="p-hour-fig"), style={**BOX, "flex": "1", "minWidth": "420px"}),
                html.Div(dcc.Graph(id="p-cat-fig"), style={**BOX, "flex": "1", "minWidth": "420px"}),
            ], style={"display": "flex", "gap": "16px", "flexWrap": "wrap"}),
            html.Div([
                html.Div(dcc.Graph(id="p-dist-fig"), style={**BOX, "flex": "1", "minWidth": "420px"}),
                html.Div(dcc.Graph(id="p-ratio-fig"), style={**BOX, "flex": "1", "minWidth": "420px"}),
            ], style={"display": "flex", "gap": "16px", "flexWrap": "wrap"}),
            html.Div("Taux de fraude = part de transactions frauduleuses dans chaque groupe. "
                     "Attention aux groupes de petite taille : survolez une barre pour voir les effectifs.",
                     style={"fontSize": "12px", "color": GREY}),
        ])
    if tab == "perf":
        return html.Div([
            html.Div(id="perf-kpis", style={"display": "flex", "gap": "14px", "flexWrap": "wrap",
                                            "marginBottom": "16px"}),
            html.Div([
                html.Div(dcc.Graph(id="perf-cm"), style={**BOX, "flex": "1", "minWidth": "380px"}),
                html.Div(dcc.Graph(id="perf-pr"), style={**BOX, "flex": "1", "minWidth": "380px"}),
            ], style={"display": "flex", "gap": "16px", "flexWrap": "wrap"}),
        ])
    return html.Div([
        html.Div(id="thr-kpis", style={"display": "flex", "gap": "14px", "flexWrap": "wrap",
                                       "marginBottom": "16px"}),
        html.Div([
            html.Div(dcc.Graph(id="thr-cost"), style={**BOX, "flex": "1", "minWidth": "420px"}),
            html.Div(dcc.Graph(id="thr-rp"), style={**BOX, "flex": "1", "minWidth": "420px"}),
        ], style={"display": "flex", "gap": "16px", "flexWrap": "wrap"}),
        html.Div("Déplacez le curseur en haut de page : plus le seuil est bas, plus on détecte de "
                 "fraudes (moins de faux négatifs) mais plus on bloque de clients à tort "
                 "(plus de faux positifs).", style={"fontSize": "13px", "color": GREY}),
    ])


# ----------------------------------------------------------------------------
# a. Vue d'ensemble
# ----------------------------------------------------------------------------
@app.callback(Output("kpi-row", "children"), Output("alerts-table", "children"),
              Input("threshold", "value"))
def update_kpis(threshold):
    t = threshold or THRESHOLD_RETAINED
    tp, fp, fn, tn = confusion_counts(t)
    n = len(Y_TEST)
    fraud_amount = float(AMOUNT_TEST[Y_TEST == 1].sum())
    row = [
        kpi("Taux de fraude", f"{Y_TEST.mean():.2%}", f"{int(Y_TEST.sum())} fraudes sur {n:,}".replace(",", " ")),
        kpi("Volume de transactions", f"{n:,}".replace(",", " "), "jeu de test"),
        kpi("Montant exposé au risque", f"{fraud_amount:,.0f} €".replace(",", " "),
            "somme des fraudes réelles", RED),
        kpi("Alertes générées", f"{tp + fp}", f"seuil {t:.2f} — dont {tp} vraies fraudes", "#d97706"),
        kpi("Fraudes détectées", f"{tp} / {tp + fn}", f"rappel {safe_div(tp, tp + fn):.0%}", GREEN),
    ]
    order = np.argsort(-P_TEST)
    top = TEST.iloc[order[:15]].copy()
    top["score"] = (P_TEST[order[:15]] * 100).round(1)
    top["alerte"] = np.where(P_TEST[order[:15]] >= t, "ALERTE", "sous le seuil")
    top["fraude_reelle"] = np.where(top["is_fraud"] == 1, "oui", "non")
    cols = [("score", "Score (%)"), ("alerte", "Décision"), ("amount", "Montant (€)"),
            ("merchant_category", "Commerçant"), ("hour", "Heure"),
            ("distance_from_home_km", "Distance (km)"), ("card_present", "Carte présente"),
            ("foreign_country", "Étranger"), ("fraude_reelle", "Fraude réelle (historique)")]
    table = dash_table.DataTable(
        data=top[[c for c, _ in cols]].to_dict("records"),
        columns=[{"name": n_, "id": c} for c, n_ in cols],
        style_cell={"padding": "6px", "fontSize": "13px", "textAlign": "left"},
        style_header={"fontWeight": "700", "background": "#f0f3f8"},
        style_data_conditional=[{"if": {"filter_query": '{alerte} = "ALERTE"'}, "background": "#fdecea"}],
    )
    return row, table


# ----------------------------------------------------------------------------
# b. Scoring d'une transaction (+ bonus : explication locale)
# ----------------------------------------------------------------------------
FIELD_IDS = ["f-amount", "f-hour", "f-cat", "f-dist", "f-card", "f-foreign", "f-age", "f-tx",
             "f-avg", "f-declines"]


@app.callback([Output(i, "value") for i in FIELD_IDS],
              Input("preset-legit", "n_clicks"), Input("preset-suspect", "n_clicks"),
              prevent_initial_call=True)
def fill_preset(_a, _b):
    p = PRESETS["suspect"] if ctx.triggered_id == "preset-suspect" else PRESETS["legit"]
    return (p["amount"], p["hour"], p["cat"], p["dist"], p["card"], p["foreign"], p["age"],
            p["tx"], p["avg"], p["declines"])


@app.callback(Output("score-result", "children"), Input("btn-score", "n_clicks"),
              [State(i, "value") for i in FIELD_IDS], State("threshold", "value"),
              prevent_initial_call=True)
def score(_n, amount, hour, cat, dist, card, foreign, age, tx, avg, declines, threshold):
    vals = [amount, hour, cat, dist, card, foreign, age, tx, avg, declines]
    if any(v is None for v in vals):
        return html.Div("Merci de renseigner tous les champs.", style={**BOX, "color": RED})
    if not (0 <= hour <= 23) or amount < 0 or avg <= 0:
        return html.Div("Valeurs invalides : heure entre 0 et 23, montant ≥ 0, montant moyen > 0.",
                        style={**BOX, "color": RED})
    t = threshold or THRESHOLD_RETAINED
    row = {"amount": amount, "hour": int(hour), "merchant_category": cat,
           "distance_from_home_km": dist, "card_present": int(card), "account_age_days": int(age),
           "txn_last_hour": int(tx), "avg_amount_30d": avg, "foreign_country": int(foreign),
           "num_declines_today": int(declines)}
    proba, df_row = score_transaction(row)
    alert = proba >= t

    gauge = go.Figure(go.Indicator(
        mode="gauge+number", value=proba * 100, number={"suffix": " %"},
        title={"text": "Probabilité de fraude"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": RED if alert else GREEN},
               "threshold": {"line": {"color": "black", "width": 4}, "value": t * 100}}))
    gauge.update_layout(height=300, margin=dict(l=30, r=30, t=60, b=10), paper_bgcolor="white")

    badge = html.Div(
        ("🚨 ALERTE — transaction à examiner" if alert else "✅ OK — aucune alerte"),
        style={"background": RED if alert else GREEN, "color": "white", "padding": "12px 18px",
               "borderRadius": "8px", "fontSize": "18px", "fontWeight": "700", "textAlign": "center"})
    sub = html.Div(f"Score {proba:.1%} {'≥' if alert else '<'} seuil {t:.2f}",
                   style={"textAlign": "center", "color": GREY, "marginTop": "6px"})

    explain = []
    contrib = local_explanation(df_row)
    if contrib is not None:
        c = contrib.iloc[::-1]
        fig = go.Figure(go.Bar(x=c.values, y=[pretty(n) for n in c.index], orientation="h",
                               marker_color=[RED if v > 0 else BLUE for v in c.values]))
        style_fig(fig, "Pourquoi ce score ? (rouge = pousse vers la fraude, bleu = rassure)", 340)
        fig.update_xaxes(title="Contribution au score de fraude")
        explain = [html.Div(dcc.Graph(figure=fig), style={**BOX, "flex": "1.4", "minWidth": "420px"})]

    return html.Div([
        html.Div([html.Div([dcc.Graph(figure=gauge), badge, sub],
                           style={**BOX, "flex": "1", "minWidth": "320px"})] + explain,
                 style={"display": "flex", "gap": "16px", "flexWrap": "wrap"}),
    ])


# ----------------------------------------------------------------------------
# c. Patterns de fraude
# ----------------------------------------------------------------------------
def rate_bar(data, col, title, xlabel, order=None, horizontal=False):
    g = data.groupby(col, observed=True)["is_fraud"].agg(["mean", "sum", "count"]).reset_index()
    if order is not None:
        g[col] = pd.Categorical(g[col], categories=order, ordered=True)
        g = g.sort_values(col)
    g[col] = g[col].astype(str)
    hover = [f"{x}<br>Taux de fraude : {m:.2%}<br>{int(s)} fraudes / {int(c)} transactions"
             for x, m, s, c in zip(g[col], g["mean"], g["sum"], g["count"])]
    kw = dict(orientation="h") if horizontal else {}
    x, y = (g["mean"], g[col]) if horizontal else (g[col], g["mean"])
    fig = go.Figure(go.Bar(x=x, y=y, marker_color=BLUE, hovertext=hover, hoverinfo="text", **kw))
    style_fig(fig, title)
    (fig.update_xaxes if horizontal else fig.update_yaxes)(tickformat=".1%", title="Taux de fraude")
    (fig.update_yaxes if horizontal else fig.update_xaxes)(title=xlabel)
    return fig


@app.callback(Output("p-summary", "children"), Output("p-hour-fig", "figure"),
              Output("p-cat-fig", "figure"), Output("p-dist-fig", "figure"),
              Output("p-ratio-fig", "figure"),
              Input("p-cat", "value"), Input("p-hour", "value"),
              Input("p-card", "value"), Input("p-foreign", "value"))
def update_patterns(cats, hours, card, foreign):
    d = FULL
    if cats is not None:
        d = d[d["merchant_category"].isin(cats)]
    if hours:
        d = d[d["hour"].between(hours[0], hours[1])]
    if card in (0, 1):
        d = d[d["card_present"] == card]
    if foreign in (0, 1):
        d = d[d["foreign_country"] == foreign]
    if d.empty:
        e = empty_fig()
        return "Aucune transaction ne correspond aux filtres.", e, e, e, e
    n, f = len(d), int(d["is_fraud"].sum())
    summary = f"{n:,} transactions sélectionnées — {f} fraudes — taux de fraude {f / n:.2%}".replace(",", " ")

    d = d.copy()
    d["Distance"] = pd.cut(d["distance_from_home_km"], [-0.01, 5, 10, 20, 50, 100, np.inf],
                           labels=["0-5", "5-10", "10-20", "20-50", "50-100", "100+"])
    d["Ratio"] = pd.cut(d["amount_ratio_to_avg"], [0, 0.5, 1, 1.5, 2, 3, np.inf],
                        labels=["<0,5×", "0,5-1×", "1-1,5×", "1,5-2×", "2-3×", ">3×"])
    cat_order = d.groupby("merchant_category")["is_fraud"].mean().sort_values().index.tolist()
    return (summary,
            rate_bar(d, "hour", "Taux de fraude par heure", "Heure de la journée"),
            rate_bar(d, "merchant_category", "Taux de fraude par catégorie de commerçant",
                     "", order=cat_order, horizontal=True),
            rate_bar(d, "Distance", "Taux de fraude selon la distance au domicile", "Distance (km)",
                     order=list(d["Distance"].cat.categories)),
            rate_bar(d, "Ratio", "Taux de fraude selon le montant vs habitude du client",
                     "Montant / montant moyen 30 jours", order=list(d["Ratio"].cat.categories)))


# ----------------------------------------------------------------------------
# d. Performance du modèle
# ----------------------------------------------------------------------------
@app.callback(Output("perf-kpis", "children"), Output("perf-cm", "figure"), Output("perf-pr", "figure"),
              Input("threshold", "value"))
def update_perf(threshold):
    t = threshold or THRESHOLD_RETAINED
    tp, fp, fn, tn = confusion_counts(t)
    rec, prec = safe_div(tp, tp + fn), safe_div(tp, tp + fp)
    f1 = safe_div(2 * prec * rec, prec + rec)
    kpis = [kpi("Rappel", f"{rec:.1%}", f"{tp} fraudes détectées sur {tp + fn}", GREEN),
            kpi("Précision", f"{prec:.1%}", f"{tp} vraies alertes sur {tp + fp}", BLUE),
            kpi("F1", f"{f1:.2f}", "compromis rappel / précision"),
            kpi("PR-AUC", f"{PR_AUC:.2f}", "indépendante du seuil"),
            kpi("ROC-AUC", f"{ROC_AUC:.2f}", "indépendante du seuil")]

    z = [[tn, fp], [fn, tp]]
    cm = go.Figure(go.Heatmap(z=z, x=["Prédit : légitime", "Prédit : fraude"],
                              y=["Réel : légitime", "Réel : fraude"], colorscale="Blues",
                              text=[[f"{v:,}".replace(",", " ") for v in r] for r in z],
                              texttemplate="%{text}", textfont={"size": 20}, showscale=False))
    cm.update_yaxes(autorange="reversed")
    style_fig(cm, f"Matrice de confusion (seuil {t:.2f})")

    precs, recs, _ = precision_recall_curve(Y_TEST, P_TEST)
    pr = go.Figure(go.Scatter(x=recs, y=precs, mode="lines", name="Courbe précision-rappel",
                              line={"color": BLUE}))
    pr.add_trace(go.Scatter(x=[rec], y=[prec], mode="markers", name=f"Seuil {t:.2f}",
                            marker={"color": RED, "size": 12}))
    style_fig(pr, "Courbe précision-rappel")
    pr.update_xaxes(title="Rappel", range=[0, 1.02])
    pr.update_yaxes(title="Précision", range=[0, 1.02])
    return kpis, cm, pr


# ----------------------------------------------------------------------------
# e. Pilotage du seuil
# ----------------------------------------------------------------------------
@app.callback(Output("thr-kpis", "children"), Output("thr-cost", "figure"), Output("thr-rp", "figure"),
              Input("threshold", "value"), Input("cost-fp", "value"))
def update_threshold(threshold, cost_fp):
    t = threshold or THRESHOLD_RETAINED
    cfp = COST_FP_DEFAULT if cost_fp is None else float(cost_fp)
    tp, fp, fn, tn = confusion_counts(t)
    c_fn, c_fp = costs(t, cfp)
    baseline = float(AMOUNT_TEST[Y_TEST == 1].sum())  # sans modèle : toutes les fraudes passent
    kpis = [kpi("Faux négatifs (fraudes ratées)", f"{fn}", f"coût : {c_fn:,.0f} €".replace(",", " "), RED),
            kpi("Faux positifs (clients bloqués à tort)", f"{fp}",
                f"coût : {c_fp:,.0f} € ({cfp:g} €/alerte)".replace(",", " "), "#d97706"),
            kpi("Coût total", f"{c_fn + c_fp:,.0f} €".replace(",", " "),
                f"vs {baseline:,.0f} € sans modèle".replace(",", " ")),
            kpi("Économie estimée", f"{baseline - c_fn - c_fp:,.0f} €".replace(",", " "),
                "par rapport à ne rien faire", GREEN)]

    cn = np.array([costs(g, cfp) for g in THRESHOLD_GRID])
    cost_fig = go.Figure()
    cost_fig.add_trace(go.Scatter(x=THRESHOLD_GRID, y=cn[:, 0], name="Fraudes ratées (FN)", line={"color": RED}))
    cost_fig.add_trace(go.Scatter(x=THRESHOLD_GRID, y=cn[:, 1], name="Alertes à tort (FP)", line={"color": "#d97706"}))
    cost_fig.add_trace(go.Scatter(x=THRESHOLD_GRID, y=cn.sum(axis=1), name="Coût total",
                                  line={"color": "black", "width": 3}))
    cost_fig.add_vline(x=t, line_dash="dash", line_color=BLUE)
    style_fig(cost_fig, "Coût selon le seuil (jeu de test)")
    cost_fig.update_xaxes(title="Seuil de décision")
    cost_fig.update_yaxes(title="Coût (€)")

    rp = np.array([[safe_div(a, a + c), safe_div(a, a + b)] for a, b, c, _ in
                   (confusion_counts(g) for g in THRESHOLD_GRID)])  # (rappel, précision)
    rp_fig = go.Figure()
    rp_fig.add_trace(go.Scatter(x=THRESHOLD_GRID, y=rp[:, 0], name="Rappel", line={"color": GREEN}))
    rp_fig.add_trace(go.Scatter(x=THRESHOLD_GRID, y=rp[:, 1], name="Précision", line={"color": BLUE}))
    rp_fig.add_vline(x=t, line_dash="dash", line_color=BLUE)
    style_fig(rp_fig, "Rappel et précision selon le seuil")
    rp_fig.update_xaxes(title="Seuil de décision")
    rp_fig.update_yaxes(tickformat=".0%")
    return kpis, cost_fig, rp_fig


if __name__ == "__main__":
    import os

    # En local : http://127.0.0.1:8050. Sur un hébergeur (variable PORT définie) : écoute sur 0.0.0.0.
    en_ligne = "PORT" in os.environ
    port = int(os.environ.get("PORT", 8050))
    print(f"Dashboard disponible sur http://127.0.0.1:{port}")
    app.run(debug=False, host="0.0.0.0" if en_ligne else "127.0.0.1", port=port)
