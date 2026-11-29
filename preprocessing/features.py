

from __future__ import annotations

import argparse
import logging
import math
import re
import statistics
import unicodedata
from pathlib import Path
from typing import Sequence

import pandas as pd

logger = logging.getLogger(__name__)

SERIES_KEYS = ["categorie", "tableau", "indicateur"]
REQUIRED_COLUMNS = ["date", *SERIES_KEYS, "valeur"]
DEFAULT_WINDOWS = (4, 8)


def _validate_input(frame: pd.DataFrame) -> pd.DataFrame:
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"Colonnes requises manquantes : {', '.join(missing_columns)}")
    if frame.empty:
        raise ValueError("Le fichier d'entrée ne contient aucune ligne.")

    data = frame.copy().reset_index(drop=True)
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    if data["date"].isna().any():
        row = int(data.index[data["date"].isna()][0]) + 2
        raise ValueError(f"Date manquante ou invalide à la ligne {row}.")

    for column in SERIES_KEYS:
        data[column] = data[column].astype("string").str.strip()
        if data[column].isna().any() or data[column].eq("").any():
            raise ValueError(f"La colonne « {column} » contient une valeur vide.")

    original_values = data["valeur"]
    data["valeur"] = pd.to_numeric(original_values, errors="coerce")
    invalid_values = original_values.notna() & data["valeur"].isna()
    if invalid_values.any():
        row = int(data.index[invalid_values][0]) + 2
        raise ValueError(f"Valeur non numérique dans la colonne « valeur », ligne {row}.")

    non_finite = data["valeur"].dropna().map(lambda value: not math.isfinite(value))
    if non_finite.any():
        row = int(non_finite.index[non_finite][0]) + 2
        raise ValueError(f"Valeur non finie dans la colonne « valeur », ligne {row}.")

    duplicate_keys = ["date", *SERIES_KEYS]
    duplicates = data.duplicated(duplicate_keys, keep=False)
    if duplicates.any():
        sample = data.loc[duplicates, duplicate_keys].iloc[0].to_dict()
        raise ValueError(f"Clé date/catégorie/tableau/indicateur dupliquée : {sample}")

    return data


def _category_key(category: object) -> str:
    text = unicodedata.normalize("NFKD", str(category))
    text = "".join(char for char in text if not unicodedata.combining(char))
    return re.sub(r"[^a-z0-9]+", "", text.casefold())


def _add_net_flow_rows(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data["flux_net_pct_actif_precedent"] = float("nan")

    flows = data.loc[
        (data["tableau"] == "souscriptions_rachats")
        & data["indicateur"].isin(["volume_souscriptions", "volume_rachats"])
    ].copy()
    if flows.empty:
        return data

    flows["_categorie_key"] = flows["categorie"].map(_category_key)
    subscription_columns = ["date", "_categorie_key", "categorie", "valeur"]
    if "fichier_source" in flows.columns:
        subscription_columns.append("fichier_source")

    subscriptions = flows.loc[
        flows["indicateur"] == "volume_souscriptions", subscription_columns
    ].rename(columns={"valeur": "volume_souscriptions"})
    redemptions = flows.loc[
        flows["indicateur"] == "volume_rachats",
        ["date", "_categorie_key", "valeur"],
    ].rename(columns={"valeur": "volume_rachats"})
    paired = subscriptions.merge(
        redemptions,
        on=["date", "_categorie_key"],
        how="inner",
        validate="one_to_one",
    )
    paired = paired.dropna(subset=["volume_souscriptions", "volume_rachats"])
    if paired.empty:
        return data

    paired["valeur"] = paired["volume_souscriptions"] - paired["volume_rachats"]
    paired["tableau"] = "souscriptions_rachats"
    paired["indicateur"] = "flux_net"

    active_net = data.loc[
        (data["tableau"] == "actif_net") & (data["indicateur"] == "actif_net"),
        ["date", "categorie", "valeur"],
    ].copy()
    active_net["_categorie_key"] = active_net["categorie"].map(_category_key)
    active_net = active_net.sort_values("date", kind="mergesort")
    active_net["actif_net_precedent"] = (
        active_net.groupby("_categorie_key", sort=False)["valeur"].shift(1)
    )

    paired = paired.merge(
        active_net[["date", "_categorie_key", "actif_net_precedent"]],
        on=["date", "_categorie_key"],
        how="left",
        validate="one_to_one",
    )
    paired["flux_net_pct_actif_precedent"] = (
        paired["valeur"].div(paired["actif_net_precedent"]).mul(100)
    )
    paired.loc[paired["actif_net_precedent"].eq(0), "flux_net_pct_actif_precedent"] = float("nan")

    net_rows = pd.DataFrame(index=range(len(paired)), columns=data.columns)
    for column in ("date", "categorie", "tableau", "indicateur", "valeur"):
        net_rows[column] = paired[column].to_numpy()
    if "fichier_source" in data.columns:
        net_rows["fichier_source"] = paired["fichier_source"].to_numpy()
    net_rows["flux_net_pct_actif_precedent"] = paired[
        "flux_net_pct_actif_precedent"
    ].to_numpy()

    return pd.concat([data, net_rows], ignore_index=True, sort=False)


def _median_absolute_deviation(values: Sequence[float]) -> float:
    median = statistics.median(values)
    return float(statistics.median(abs(float(value) - median) for value in values))


def _add_temporal_features(data: pd.DataFrame, windows: tuple[int, ...]) -> pd.DataFrame:
    data = data.sort_values(
        ["date", *SERIES_KEYS], kind="mergesort"
    ).reset_index(drop=True)
    groups = data.groupby(SERIES_KEYS, sort=False, dropna=False)

    data["valeur_precedente"] = groups["valeur"].shift(1)
    data["variation_absolue"] = data["valeur"] - data["valeur_precedente"]
    data["variation_pct_calculee"] = (
        data["valeur"].div(data["valeur_precedente"]).sub(1).mul(100)
    )
    data.loc[data["valeur_precedente"].eq(0), "variation_pct_calculee"] = float("nan")
    data["jours_depuis_observation_precedente"] = (
        groups["date"].diff().dt.days
    )

    for window in windows:
        feature_columns = {
            "observations_historiques": f"observations_historiques_{window}",
            "moyenne_glissante": f"moyenne_glissante_{window}",
            "ecart_type_glissant": f"ecart_type_glissant_{window}",
            "mediane_glissante": f"mediane_glissante_{window}",
            "mad_glissante": f"mad_glissante_{window}",
            "score_robuste": f"score_robuste_{window}",
        }
        for column in feature_columns.values():
            data[column] = float("nan")

        for indices in groups.indices.values():
            values = data.loc[indices, "valeur"].astype(float)
            history = values.shift(1)
            rolling = history.rolling(window=window, min_periods=1)
            count = rolling.count()
            median = rolling.median()
            mad = rolling.apply(_median_absolute_deviation, raw=True)

            data.loc[indices, feature_columns["observations_historiques"]] = count.to_numpy()
            data.loc[indices, feature_columns["moyenne_glissante"]] = rolling.mean().to_numpy()
            data.loc[indices, feature_columns["ecart_type_glissant"]] = (
                rolling.std(ddof=0).to_numpy()
            )
            data.loc[indices, feature_columns["mediane_glissante"]] = median.to_numpy()
            data.loc[indices, feature_columns["mad_glissante"]] = mad.to_numpy()

            robust_score = (values - median).div(1.4826 * mad)
            robust_score = robust_score.where((count >= 3) & mad.gt(0))
            data.loc[indices, feature_columns["score_robuste"]] = robust_score.to_numpy()

    return data.sort_values(
        ["date", "tableau", "categorie", "indicateur"], kind="mergesort"
    ).reset_index(drop=True)


def build_features(
    frame: pd.DataFrame, windows: Sequence[int] = DEFAULT_WINDOWS
) -> pd.DataFrame:
    """Return a feature-enriched copy without modifying the source frame."""
    normalized_windows = tuple(sorted(set(windows)))
    if not normalized_windows or any(
        isinstance(window, bool) or not isinstance(window, int) or window < 1
        for window in normalized_windows
    ):
        raise ValueError("Les fenêtres doivent être des entiers strictement positifs.")

    data = _validate_input(frame)
    data = _add_net_flow_rows(data)
    return _add_temporal_features(data, normalized_windows)


def main() -> None:
    project_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Calcule les variables temporelles des données OPCVM consolidées."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=project_dir / "data" / "processed" / "opcvm_consolide.csv",
        help="CSV consolidé en format long.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_dir / "data" / "processed" / "opcvm_features.csv",
        help="CSV de sortie contenant les données et les features.",
    )
    parser.add_argument(
        "--windows",
        type=int,
        nargs="+",
        default=list(DEFAULT_WINDOWS),
        help="Tailles des fenêtres historiques en observations (défaut : 4 8).",
    )
    args = parser.parse_args()

    source = pd.read_csv(args.input, encoding="utf-8-sig")
    features = build_features(source, windows=args.windows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(args.output, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    logger.info("Features générées : %d lignes → %s", len(features), args.output.resolve())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
