"""Download and process annual AMMC OPCVM resources from CKAN."""

from __future__ import annotations

import argparse
import logging
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote, urlparse

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ml.benchmark import (
    CONTAMINATION,
    FEATURE_COLUMNS,
    MAD_THRESHOLD,
    MIN_GROUP_ROWS,
    SYNTHETIC_TEST_FRACTION,
    SYNTHETIC_TRAIN_FRACTION,
    TEST_FRACTION,
    run_benchmark,
)
from preprocessing.extractor import _parse_date_from_filename, extract_all
from preprocessing.features import build_features
from ml.tracking import DEFAULT_EXPERIMENT_NAME, log_benchmark_run

logger = logging.getLogger(__name__)

CKAN_API = "https://www.data.gov.ma/data/api/3/action"
SUPPORTED_SPREADSHEETS = {".xls", ".xlsx"}


def _create_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": "MarocFinWatch/0.1"})
    retries = Retry(
        total=5,
        connect=5,
        read=5,
        status=5,
        backoff_factor=1,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retries)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _safe_filename(name: str, fallback: str) -> str:
    normalized = name.replace("\\", "/").split("/")[-1].strip()
    normalized = re.sub(r'[<>:"|?*\x00-\x1f]', "_", normalized)
    if normalized in {"", ".", ".."}:
        normalized = fallback
    return normalized


def _resource_filename(resource: dict[str, Any], index: int) -> str:
    name = str(resource.get("name") or "").strip()
    if not name:
        url = str(resource.get("url") or "")
        name = unquote(PurePosixPath(urlparse(url).path).name)
    extension = Path(name).suffix.lower()
    if extension not in SUPPORTED_SPREADSHEETS and extension != ".zip":
        resource_format = str(resource.get("format") or "").lower()
        extension = {
            "zip": ".zip",
            "xlsx": ".xlsx",
        }.get(resource_format, ".xls")
        name = f"{name}{extension}"
    return _safe_filename(name, f"resource_{index}{extension}")


def _download_resource(
    session: requests.Session,
    resource: dict[str, Any],
    destination: Path,
    index: int,
) -> Path:
    url = resource.get("url")
    if not url:
        raise ValueError(f"Ressource CKAN sans URL : {resource.get('name', index)}")

    filename = _resource_filename(resource, index)
    target = destination / filename
    expected_size = resource.get("size")
    if target.is_file() and (not expected_size or target.stat().st_size == expected_size):
        logger.info("Déjà présent : %s", target.name)
        return target

    if target.exists():
        target = destination / f"{target.stem}_{resource.get('id', index)}{target.suffix}"
    temporary = target.with_name(f"{target.name}.part")
    try:
        with session.get(url, stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            with temporary.open("wb") as output:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        output.write(chunk)
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise IOError(f"Téléchargement vide pour {target.name}")
        if expected_size and temporary.stat().st_size != expected_size:
            raise IOError(
                f"Taille incorrecte pour {target.name}: "
                f"{temporary.stat().st_size} octets au lieu de {expected_size}"
            )
        temporary.replace(target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    logger.info("Téléchargé : %s", target)
    return target


def _extract_spreadsheets(archive: Path, destination: Path) -> int:
    extracted = 0
    with zipfile.ZipFile(archive) as workbook:
        for member in workbook.infolist():
            if member.is_dir():
                continue
            member_path = PurePosixPath(member.filename.replace("\\", "/"))
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Chemin dangereux dans l'archive {archive.name}: {member.filename}")
            if member_path.suffix.lower() not in SUPPORTED_SPREADSHEETS:
                continue

            filename = _safe_filename(member_path.name, "")
            if not filename:
                continue
            target = destination / filename
            if target.exists():
                target = destination / f"{target.stem}_{member.CRC:08x}{target.suffix}"
            if target.exists():
                continue
            with workbook.open(member) as source, target.open("wb") as output:
                while True:
                    chunk = source.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
            extracted += 1

    if extracted == 0:
        raise ValueError(f"Aucun fichier .xls/.xlsx trouvé dans {archive}")
    logger.info("%d classeurs extraits depuis %s", extracted, archive.name)
    return extracted


def _download_spreadsheet_group(
    group: tuple[list[tuple[int, dict[str, Any]]], Path],
) -> int:
    resources, destination = group
    with _create_session() as session:
        for index, resource in resources:
            _download_resource(session, resource, destination, index)
    return len(resources)


def download_year(year: int, raw_root: Path, session: requests.Session) -> int:
    """Fetch all Excel resources for one AMMC year; use ZIP only as a fallback."""
    dataset_id = f"stat-hebdo-opcvm-{year}"
    response = session.get(
        f"{CKAN_API}/package_show",
        params={"id": dataset_id},
        timeout=(15, 60),
    )
    response.raise_for_status()
    payload = response.json()
    if not payload.get("success"):
        raise RuntimeError(f"CKAN n'a pas trouvé le jeu de données {dataset_id}.")

    dataset = payload.get("result", {})
    if dataset.get("name") != dataset_id:
        raise RuntimeError(f"CKAN a retourné un jeu de données inattendu pour {year}.")
    organization = (dataset.get("organization") or {}).get("name")
    if organization != "ammc":
        raise RuntimeError(f"Le jeu {dataset_id} n'appartient pas à l'organisation AMMC.")

    destination = raw_root / f"OPCVM_{year}"
    destination.mkdir(parents=True, exist_ok=True)
    resources = dataset.get("resources", [])
    spreadsheets = [
        resource
        for resource in resources
        if str(resource.get("format") or "").strip().lower() in {"xls", "xlsx"}
        or Path(str(resource.get("name") or "")).suffix.lower() in SUPPORTED_SPREADSHEETS
    ]

    if spreadsheets:
        groups: dict[str, list[tuple[int, dict[str, Any]]]] = {}
        for index, resource in enumerate(spreadsheets, start=1):
            name = str(resource.get("name") or "")
            resource_date = _parse_date_from_filename(name)
            if resource_date and resource_date.year != year:
                logger.warning(
                    "Ressource ignorée : %s porte une date de %d, paquet %d.",
                    name,
                    resource_date.year,
                    year,
                )
                continue
            filename = _resource_filename(resource, index)
            groups.setdefault(filename, []).append((index, resource))
        if not groups:
            raise RuntimeError(f"Aucune ressource Excel datée de {year} dans CKAN.")

        with ThreadPoolExecutor(max_workers=min(3, len(groups))) as executor:
            return sum(
                executor.map(
                    _download_spreadsheet_group,
                    ((group, destination) for group in groups.values()),
                )
            )

    archives = [
        resource
        for resource in resources
        if str(resource.get("format") or "").strip().lower() == "zip"
        or Path(str(resource.get("name") or "")).suffix.lower() == ".zip"
    ]
    if not archives:
        raise RuntimeError(f"Aucune ressource Excel ou ZIP publiée pour {year}.")

    downloaded = 0
    for index, resource in enumerate(archives, start=1):
        archive = _download_resource(session, resource, destination, index)
        downloaded += _extract_spreadsheets(archive, destination)
    return downloaded


def refresh(
    start_year: int,
    end_year: int,
    raw_root: Path,
    processed_dir: Path,
    reports_dir: Path,
    download: bool = True,
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if start_year < 2000 or end_year > 2025 or start_year > end_year:
        raise ValueError("La période doit être comprise entre 2000 et 2025.")

    if download:
        with _create_session() as session:
            for year in range(start_year, end_year + 1):
                count = download_year(year, raw_root, session)
                logger.info("%d ressources Excel disponibles pour %d.", count, year)

    folders = [raw_root / f"OPCVM_{year}" for year in range(start_year, end_year + 1)]
    missing_folders = [folder for folder in folders if not folder.is_dir()]
    if missing_folders:
        raise FileNotFoundError(
            "Dossiers de données annuels manquants : "
            + ", ".join(str(folder) for folder in missing_folders)
        )

    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    consolidated_path = processed_dir / "opcvm_consolide.csv"
    consolidated = extract_all(folders, consolidated_path, strict=True)
    consolidated["date"] = pd.to_datetime(consolidated["date"], errors="raise")
    consolidated = consolidated.loc[
        consolidated["date"].dt.year.between(start_year, end_year)
    ].copy()

    present_years = set(consolidated["date"].dt.year.unique())
    missing_years = sorted(set(range(start_year, end_year + 1)) - present_years)
    if missing_years:
        raise ValueError(
            "Aucune observation extraite pour les années : "
            + ", ".join(map(str, missing_years))
        )

    duplicate_keys = ["date", "categorie", "tableau", "indicateur"]
    duplicates = consolidated.duplicated(duplicate_keys, keep=False)
    if duplicates.any():
        duplicate_rows = consolidated.loc[duplicates]
        conflicting_values = (
            duplicate_rows.groupby(duplicate_keys, dropna=False)["valeur"]
            .nunique(dropna=True)
            .gt(1)
        )
        if conflicting_values.any():
            sample = conflicting_values[conflicting_values].index[0]
            raise ValueError(
                "Valeurs contradictoires pour une même observation consolidée : "
                f"{dict(zip(duplicate_keys, sample))}"
            )
        before_deduplication = len(consolidated)
        consolidated["_valeur_disponible"] = consolidated["valeur"].notna()
        consolidated = (
            consolidated.sort_values("_valeur_disponible", ascending=False, kind="mergesort")
            .drop_duplicates(duplicate_keys, keep="first")
            .drop(columns="_valeur_disponible")
        )
        logger.warning(
            "%d doublons d'observations identiques ignorés.",
            before_deduplication - len(consolidated),
        )

    consolidated = consolidated.sort_values(
        ["date", "tableau", "categorie", "indicateur"], kind="mergesort"
    ).reset_index(drop=True)
    consolidated.to_csv(consolidated_path, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")

    features = build_features(consolidated)
    features_path = processed_dir / "opcvm_features.csv"
    features.to_csv(features_path, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")

    predictions, report = run_benchmark(features)
    predictions_path = processed_dir / "opcvm_anomalies.csv"
    predictions.to_csv(
        predictions_path,
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d",
    )
    report_path = reports_dir / "model_benchmark.csv"
    report.to_csv(report_path, index=False, encoding="utf-8-sig")

    run_id = log_benchmark_run(
        report=report,
        predictions=predictions,
        report_path=report_path,
        predictions_path=predictions_path,
        parameters={
            "seed": 42,
            "split_strategy": "chronological_70_30",
            "min_group_rows": MIN_GROUP_ROWS,
            "test_fraction": TEST_FRACTION,
            "synthetic_train_fraction": SYNTHETIC_TRAIN_FRACTION,
            "synthetic_test_fraction": SYNTHETIC_TEST_FRACTION,
            "mad_threshold": MAD_THRESHOLD,
            "contamination": CONTAMINATION,
            "feature_columns": ",".join(FEATURE_COLUMNS),
            "data_start": consolidated["date"].min().date().isoformat(),
            "data_end": consolidated["date"].max().date().isoformat(),
        },
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
    )

    logger.info(
        "Période consolidée : %s à %s; %d fichiers sources; %d lignes.",
        consolidated["date"].min().date(),
        consolidated["date"].max().date(),
        consolidated["fichier_source"].nunique(),
        len(consolidated),
    )
    logger.info("Années présentes : %s", sorted(present_years))
    logger.info("Fichier features : %s", features_path.resolve())
    logger.info("MLflow run : %s", run_id)
    return predictions, report


def main() -> None:
    project_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Télécharge et traite les statistiques OPCVM AMMC par année."
    )
    parser.add_argument("--start-year", type=int, default=2017)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=project_dir,
        help="Racine des dossiers OPCVM_YYYY (défaut : racine du projet).",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=project_dir / "data" / "processed",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=project_dir / "reports",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Traite les dossiers locaux sans appeler CKAN.",
    )
    parser.add_argument(
        "--tracking-uri",
        default=None,
        help="URI du serveur MLflow (défaut : MLFLOW_TRACKING_URI ou mlruns local).",
    )
    parser.add_argument(
        "--experiment-name",
        default=DEFAULT_EXPERIMENT_NAME,
        help="Nom de l'expérience MLflow.",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    refresh(
        start_year=args.start_year,
        end_year=args.end_year,
        raw_root=args.raw_dir,
        processed_dir=args.processed_dir,
        reports_dir=args.reports_dir,
        download=not args.skip_download,
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
    )


if __name__ == "__main__":
    main()
