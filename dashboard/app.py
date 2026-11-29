"""Dashboard and interactive anomaly scoring for MarocFinWatch."""

from __future__ import annotations

from datetime import timedelta
import json
import os
from pathlib import Path
import sys
from typing import Any
from urllib import request
from urllib.error import HTTPError, URLError

import joblib
import pandas as pd
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from ml.production import DEFAULT_MODEL_PATH, predict_observation
from preprocessing.features import build_features

API_URL = os.environ.get("MAROCFINWATCH_API_URL", "").strip().rstrip("/")

CONSOLIDATED_PATH = PROJECT_DIR / "data" / "processed" / "opcvm_consolide.csv"
PREDICTIONS_PATH = PROJECT_DIR / "data" / "processed" / "opcvm_anomalies.csv"
REPORT_PATH = PROJECT_DIR / "reports" / "model_benchmark.csv"

st.set_page_config(page_title="MarocFinWatch", page_icon="📊", layout="wide")
st.title("MarocFinWatch")
st.caption("Surveillance statistique des OPCVM marocains — AMMC")


@st.cache_data
def load_csv(path: str) -> pd.DataFrame:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Fichier requis introuvable : {file_path}")
    return pd.read_csv(file_path, encoding="utf-8-sig", low_memory=False)


@st.cache_resource
def load_model(path: str) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(
            "Modèle de production absent. Lancez d'abord "
            "« python -m ml.production »."
        )
    return joblib.load(file_path)


try:
    consolidated = load_csv(str(CONSOLIDATED_PATH))
    predictions = load_csv(str(PREDICTIONS_PATH))
    benchmark = load_csv(str(REPORT_PATH))
except (FileNotFoundError, pd.errors.ParserError, UnicodeDecodeError) as error:
    st.error(f"Chargement des données impossible : {error}")
    st.stop()

consolidated["date"] = pd.to_datetime(consolidated["date"], errors="coerce")
predictions["date"] = pd.to_datetime(predictions["date"], errors="coerce")
predictions["modele_hors_echantillon"] = (
    predictions["modele_hors_echantillon"].astype("string").str.lower().eq("true")
)
try:
    production_bundle = load_model(str(DEFAULT_MODEL_PATH))
except FileNotFoundError:
    production_bundle = None

production_model_name = (
    production_bundle["model_name"]
    if production_bundle is not None
    else "random_forest_synthetic"
)
model_labels = {
    "random_forest_synthetic": "Random Forest",
    "hist_gradient_boosting_synthetic": "HistGradientBoosting",
    "stacking_rf_hgb_synthetic": "Stacking RF + HGB",
}
production_model_label = model_labels.get(production_model_name, production_model_name)

dashboard_tab, prediction_tab = st.tabs(["Dashboard", "Tester une prédiction"])

with dashboard_tab:
    st.subheader("Vue d'ensemble")
    successful = benchmark.loc[benchmark["statut"].eq("ok")].copy()
    production_scores = successful.loc[
        successful["modele"].eq(production_model_name)
    ]
    macro_f1 = pd.to_numeric(
        production_scores["f1_synthetique"], errors="coerce"
    ).mean()
    holdout = predictions.loc[predictions["modele_hors_echantillon"]].copy()
    alert_column = f"anomalie_{production_model_name}"
    holdout[alert_column] = (
        holdout[alert_column].astype("string").str.lower().eq("true")
    )

    first, second, third = st.columns(3)
    first.metric(
        "Séries évaluées",
        f"{production_scores[['categorie', 'tableau', 'indicateur']].drop_duplicates().shape[0]:,}",
    )
    second.metric(f"F1 synthétique moyen ({production_model_label})", f"{macro_f1:.1%}")
    second.caption("Mesuré sur des anomalies artificielles, pas sur des anomalies réelles confirmées.")
    third.metric(
        f"Alertes {production_model_label} dans le test",
        f"{int(holdout[alert_column].sum()):,}",
    )

    categories = sorted(predictions["categorie"].dropna().astype(str).unique())
    category = st.selectbox("Catégorie", categories)
    filtered = predictions.loc[predictions["categorie"].astype(str).eq(category)]
    series_options = (
        filtered[["tableau", "indicateur"]]
        .drop_duplicates()
        .sort_values(["tableau", "indicateur"])
    )
    if not series_options.empty:
        label_to_series = {
            f"{table} — {indicator}": (table, indicator)
            for table, indicator in series_options.itertuples(index=False, name=None)
        }
        selected_label = st.selectbox(
            "Indicateur",
            list(label_to_series),
        )
        selected = label_to_series[selected_label]
        series = filtered.loc[
            filtered["tableau"].eq(selected[0])
            & filtered["indicateur"].eq(selected[1])
            & filtered["modele_hors_echantillon"]
        ].sort_values("date")
        if not series.empty:
            chart_data = series.set_index("date")[["valeur"]].tail(104)
            st.line_chart(chart_data)
            alerts = series.loc[series[alert_column]].sort_values("date", ascending=False)
            st.markdown(
                f"**Alertes récentes de {production_model_label} (période test)**"
            )
            if alerts.empty:
                st.info("Aucune alerte Random Forest sur cette série dans la période test.")
            else:
                display_columns = [
                    "date",
                    "categorie",
                    "tableau",
                    "indicateur",
                    "valeur",
                    "score_random_forest_synthetic",
                ]
                st.dataframe(alerts[display_columns].head(20), use_container_width=True)
        else:
            st.info("Aucune prédiction hors échantillon disponible pour cette série.")

with prediction_tab:
    st.subheader("Prédire une nouvelle observation")
    st.write(
        "Choisissez une série, une date ultérieure à son historique et une valeur. "
        "Le modèle calcule les features à partir de l'historique puis affiche son score."
    )
    if production_bundle is None:
        st.warning(
            "Modèle de production absent. Lancez d'abord "
            "« python -m ml.production »."
        )
        st.code(".\\.venv\\Scripts\\python.exe -m ml.production", language="powershell")
    else:
        available_series = sorted(production_bundle["series_models"])
        series_key = st.selectbox(
            "Série disponible",
            available_series,
            format_func=lambda item: " / ".join(item),
        )
        category_history = consolidated.loc[
            consolidated["categorie"].astype(str).eq(series_key[0])
        ].copy()
        if series_key[1:] == ("souscriptions_rachats", "flux_net"):
            flow_history = category_history.loc[
                (
                    category_history["tableau"].eq("souscriptions_rachats")
                    & category_history["indicateur"].isin(
                        ["volume_souscriptions", "volume_rachats"]
                    )
                )
                | (
                    category_history["tableau"].eq("actif_net")
                    & category_history["indicateur"].eq("actif_net")
                )
            ]
            history = build_features(flow_history)
            history = history.loc[
                history["tableau"].eq(series_key[1])
                & history["indicateur"].eq(series_key[2])
            ].copy()
        else:
            history = category_history.loc[
                category_history["tableau"].eq(series_key[1])
                & category_history["indicateur"].eq(series_key[2])
            ].copy()
        history["date"] = pd.to_datetime(history["date"], errors="coerce")
        latest = history.sort_values("date").iloc[-1]
        latest_date = latest["date"].date()
        latest_value = pd.to_numeric(latest["valeur"], errors="coerce")

        with st.form("prediction_form"):
            first, second = st.columns(2)
            prediction_date = first.date_input(
                "Date de la nouvelle observation",
                value=latest_date + timedelta(days=7),
                min_value=latest_date + timedelta(days=1),
            )
            prediction_value = second.number_input(
                "Valeur observée",
                value=float(latest_value) if pd.notna(latest_value) else 0.0,
                format="%.4f",
            )
            submitted = st.form_submit_button("Calculer la prédiction")

        if submitted:
            try:
                payload = {
                    "date": prediction_date.isoformat(),
                    "categorie": series_key[0],
                    "tableau": series_key[1],
                    "indicateur": series_key[2],
                    "valeur": prediction_value,
                }
                if API_URL:
                    api_request = request.Request(
                        f"{API_URL}/predict",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with request.urlopen(api_request, timeout=15) as response:
                        result = json.loads(response.read().decode("utf-8"))
                else:
                    result = predict_observation(
                        production_bundle,
                        consolidated,
                        payload,
                    )
            except (ValueError, KeyError, HTTPError, URLError, TimeoutError) as error:
                st.error(f"Prédiction impossible : {error}")
            else:
                if result["anomalie"]:
                    st.warning("Comportement statistiquement inhabituel à examiner.")
                else:
                    st.success("Aucune anomalie détectée par le modèle.")
                st.metric(
                    "Score d'anomalie synthétique",
                    f"{result['probabilite_anomalie_synthetique']:.1%}",
                )
                st.json(result)
                st.caption(
                    "Ce score est une probabilité produite par un modèle entraîné avec "
                    "des anomalies artificielles. Il ne prouve ni fraude ni anomalie "
                    "financière réelle."
                )
