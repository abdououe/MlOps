
from __future__ import annotations

import argparse
from io import BytesIO
import logging
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 1. Lecture unifiée .xls / .xlsx
# ---------------------------------------------------------------------------

def _read_sheet(path: Path) -> list[list[Any]]:
    """Lit la première feuille d'un fichier Excel et retourne une liste de lignes."""
    suffix = path.suffix.lower()
    with path.open("rb") as source:
        is_xlsx_content = source.read(4).startswith(b"PK")
    if suffix == ".xlsx" or is_xlsx_content:
        from openpyxl import load_workbook

        wb = load_workbook(BytesIO(path.read_bytes()), data_only=True, read_only=True)
        ws = wb[wb.sheetnames[0]]
        rows = [list(row) for row in ws.iter_rows(values_only=True)]
        wb.close()
        return rows

    if suffix == ".xls":
        import xlrd

        wb = xlrd.open_workbook(str(path))
        ws = wb.sheet_by_index(0)
        rows = [ws.row_values(i) for i in range(ws.nrows)]
        wb.release_resources()
        return rows

    raise ValueError(f"Format non supporté : {suffix}")


# ---------------------------------------------------------------------------
# 2. Extraction de la date depuis le nom du fichier
# ---------------------------------------------------------------------------

# Patterns courants dans les noms de fichiers AMMC :
#   STAT_OPCVM_HEBDO_02062017.xls
#   STAT_OPCVM_HEBDO_AMMC 01022019.xlsx
#   STAT_OPCVM_HEBDO_AMMC 14-06-2019.xlsx
#   STAT_OPCVM_HEBDO_AMMC 25-10-2019.xls

_DATE_PATTERNS = [
    # dd-mm-yyyy, dd/mm/yyyy, dd.mm.yyyy, or mixed separators
    re.compile(r"(\d{2})[./_-](\d{2})[./_-](\d{4})"),
    # ddmmyyyy (8 chiffres collés à la fin du stem)
    re.compile(r"(\d{2})(\d{2})(\d{4})\s*$"),
    # ddmmyy (6 chiffres collés à la fin du stem)
    re.compile(r"(\d{2})(\d{2})(\d{2})\s*$"),
]


def _parse_date_from_filename(filename: str) -> datetime | None:
    """Extrait la date depuis le nom du fichier Excel."""
    stem = Path(filename).stem
    for pattern in _DATE_PATTERNS:
        match = pattern.search(stem)
        if match:
            day, month, year = match.groups()
            if len(year) == 2:
                year = f"20{year}"
            try:
                return datetime(int(year), int(month), int(day))
            except ValueError:
                continue
    return None


# ---------------------------------------------------------------------------
# 3. Normalisation de texte
# ---------------------------------------------------------------------------

def _normalize(text: str) -> str:
    """Normalise un texte : supprime accents, minuscules, espaces multiples."""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def _clean_category(raw: str) -> str:
    """Nettoie le nom d'une catégorie (retire les suffixes ¹, ², etc.)."""
    text = str(raw).strip()
    # Retirer les chiffres en exposant collés au nom (Actions1, Monétaire2…)
    text = re.sub(r"[12]+$", "", text)
    return text.strip()


# ---------------------------------------------------------------------------
# 4. Détection des sections par recherche d'en-têtes
# ---------------------------------------------------------------------------

def _find_section_header(rows: list[list], keyword: str) -> int | None:
    """Cherche la ligne contenant le mot-clé de section (insensible casse/accents)."""
    target = _normalize(keyword)
    for i, row in enumerate(rows):
        for cell in row:
            if cell is not None and target in _normalize(str(cell)):
                return i
    return None


def _find_column_header(rows: list[list], start: int) -> tuple[int, list[str]] | None:
    """
    À partir de `start`, cherche la première ligne contenant 'Catégorie'
    et retourne (index_ligne, [noms_colonnes]).
    """
    for i in range(start, min(start + 6, len(rows))):
        for j, cell in enumerate(rows[i]):
            if cell is not None and _normalize(str(cell)) == "categorie":
                headers = []
                for c in rows[i]:
                    headers.append(_normalize(str(c)) if c is not None else "")
                return i, headers
    return None


# ---------------------------------------------------------------------------
# 5. Extraction des 4 tableaux
# ---------------------------------------------------------------------------

def _safe_float(value: Any) -> float | None:
    """Convertit une valeur en float si possible."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", ".").replace("\xa0", "").replace(" ", "")
    if not text or text == "-" or text == "—":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _extract_actif_net(rows: list[list], section_start: int) -> list[dict]:
    """
    Tableau 1 : Actif net par catégorie OPCVM
    Colonnes attendues : Catégorie | Nombre OPCVM | Montant | Structure | Var Hebdo | Var Mensuelle | Var Annuelle
    """
    result = _find_column_header(rows, section_start)
    if result is None:
        logger.warning("En-tête 'Actif net' non trouvé à la ligne %d", section_start)
        return []

    header_idx, headers = result
    records = []

    for i in range(header_idx + 1, min(header_idx + 15, len(rows))):
        row = rows[i]
        # Trouver la cellule catégorie (généralement col B = index 1)
        cat_raw = None
        cat_col = None
        for j, cell in enumerate(row):
            if cell is not None and str(cell).strip():
                cat_raw = str(cell).strip()
                cat_col = j
                break

        if cat_raw is None:
            continue

        cat = _clean_category(cat_raw)
        cat_norm = _normalize(cat)

        # Arrêter au TOTAL ou aux lignes vides
        if cat_norm == "total":
            # On extrait aussi le TOTAL
            remaining = row[cat_col + 1:]
            vals = [_safe_float(v) for v in remaining]
            if len(vals) >= 6:
                records.append({"categorie": "TOTAL", "indicateur": "nombre_opcvm", "valeur": vals[0]})
                records.append({"categorie": "TOTAL", "indicateur": "actif_net", "valeur": vals[1]})
                records.append({"categorie": "TOTAL", "indicateur": "structure_pct", "valeur": vals[2]})
                records.append({"categorie": "TOTAL", "indicateur": "variation_hebdo_pct", "valeur": vals[3]})
                records.append({"categorie": "TOTAL", "indicateur": "variation_mensuelle_pct", "valeur": vals[4]})
                records.append({"categorie": "TOTAL", "indicateur": "variation_annuelle_pct", "valeur": vals[5]})
            break

        # Catégories valides
        valid_categories = {
            "actions", "diversifies", "monetaire",
            "obligations ct", "obligations mlt", "contractuel",
        }
        if cat_norm not in valid_categories:
            continue

        remaining = row[cat_col + 1:]
        vals = [_safe_float(v) for v in remaining]

        if len(vals) >= 6:
            records.append({"categorie": cat, "indicateur": "nombre_opcvm", "valeur": vals[0]})
            records.append({"categorie": cat, "indicateur": "actif_net", "valeur": vals[1]})
            records.append({"categorie": cat, "indicateur": "structure_pct", "valeur": vals[2]})
            records.append({"categorie": cat, "indicateur": "variation_hebdo_pct", "valeur": vals[3]})
            records.append({"categorie": cat, "indicateur": "variation_mensuelle_pct", "valeur": vals[4]})
            records.append({"categorie": cat, "indicateur": "variation_annuelle_pct", "valeur": vals[5]})

    for r in records:
        r["tableau"] = "actif_net"
    return records


def _extract_indices(rows: list[list], section_start: int) -> list[dict]:
    """
    Tableau 2 : Indices de Performance
    Colonnes : Catégorie | Indices | Var Hebdo | Var Mensuelle | Var Annuelle
    """
    result = _find_column_header(rows, section_start)
    if result is None:
        logger.warning("En-tête 'Indices' non trouvé à la ligne %d", section_start)
        return []

    header_idx, headers = result
    records = []

    for i in range(header_idx + 1, min(header_idx + 12, len(rows))):
        row = rows[i]
        cat_raw = None
        cat_col = None
        for j, cell in enumerate(row):
            if cell is not None and str(cell).strip():
                cat_raw = str(cell).strip()
                cat_col = j
                break

        if cat_raw is None:
            continue

        cat = _clean_category(cat_raw)
        cat_norm = _normalize(cat)

        # Les notes de bas de page commencent par un chiffre
        if cat_norm.startswith("1 ") or cat_norm.startswith("2 "):
            break

        valid = {"actions", "diversifies", "monetaire", "obligations ct", "obligations mlt"}
        if cat_norm not in valid:
            continue

        remaining = row[cat_col + 1:]
        vals = [_safe_float(v) for v in remaining]

        if len(vals) >= 4:
            records.append({"categorie": cat, "indicateur": "indice", "valeur": vals[0]})
            records.append({"categorie": cat, "indicateur": "indice_variation_hebdo_pct", "valeur": vals[1]})
            records.append({"categorie": cat, "indicateur": "indice_variation_mensuelle_pct", "valeur": vals[2]})
            records.append({"categorie": cat, "indicateur": "indice_variation_annuelle_pct", "valeur": vals[3]})

    for r in records:
        r["tableau"] = "indices"
    return records


def _extract_actif_total(rows: list[list], section_start: int) -> list[dict]:
    """
    Tableau 3 : Actif Total Par Catégorie De Valeurs
    Colonnes : Catégorie | Montant | Structure | Var Hebdo | Var Mensuelle | Var Annuelle
    """
    result = _find_column_header(rows, section_start)
    if result is None:
        logger.warning("En-tête 'Actif total' non trouvé à la ligne %d", section_start)
        return []

    header_idx, headers = result
    records = []

    for i in range(header_idx + 1, min(header_idx + 20, len(rows))):
        row = rows[i]
        cat_raw = None
        cat_col = None
        for j, cell in enumerate(row):
            if cell is not None and str(cell).strip():
                cat_raw = str(cell).strip()
                cat_col = j
                break

        if cat_raw is None or not cat_raw:
            # Ligne vide → fin du tableau
            break

        cat = cat_raw.strip()
        cat_norm = _normalize(cat)

        # "Actif total" est la dernière ligne du tableau
        is_total = cat_norm == "actif total"

        remaining = row[cat_col + 1:]
        vals = [_safe_float(v) for v in remaining]

        if len(vals) >= 5:
            records.append({"categorie": cat, "indicateur": "montant", "valeur": vals[0]})
            records.append({"categorie": cat, "indicateur": "structure_pct", "valeur": vals[1]})
            records.append({"categorie": cat, "indicateur": "variation_hebdo_pct", "valeur": vals[2]})
            records.append({"categorie": cat, "indicateur": "variation_mensuelle_pct", "valeur": vals[3]})
            records.append({"categorie": cat, "indicateur": "variation_annuelle_pct", "valeur": vals[4]})

        if is_total:
            break

    for r in records:
        r["tableau"] = "actif_total_valeurs"
    return records


def _extract_souscriptions_rachats(rows: list[list], section_start: int) -> list[dict]:
    """
    Tableau 4 : Souscriptions et rachats par Catégorie OPCVM
    Format transposé : lignes = métriques, colonnes = catégories
    """
    # La ligne d'en-tête des catégories suit la section
    header_idx = None
    categories = []
    for i in range(section_start, min(section_start + 5, len(rows))):
        row = rows[i]
        cells = [str(c).strip() if c is not None else "" for c in row]
        if any(_normalize(c) == "categorie" for c in cells):
            header_idx = i
            # Les catégories sont les cellules après "Catégorie"
            started = False
            for c in cells:
                if _normalize(c) == "categorie":
                    started = True
                    continue
                if started and c:
                    categories.append(c)
            break

    if header_idx is None or not categories:
        logger.warning("En-tête 'Souscriptions/rachats' non trouvé à la ligne %d", section_start)
        return []

    records = []
    # Les lignes de données : Volume de souscriptions, Volume de rachats, Nombre de porteurs, etc.
    for i in range(header_idx + 1, min(header_idx + 15, len(rows))):
        row = rows[i]
        # Trouver le label de la métrique
        label_raw = None
        label_col = None
        for j, cell in enumerate(row):
            if cell is not None and str(cell).strip():
                label_raw = str(cell).strip()
                label_col = j
                break

        if label_raw is None:
            break

        label_norm = _normalize(label_raw)

        # Mapper vers des noms d'indicateurs propres
        if "souscription" in label_norm:
            indicateur = "volume_souscriptions"
        elif "rachat" in label_norm:
            indicateur = "volume_rachats"
        elif "nombre total" in label_norm and "porteur" in label_norm:
            indicateur = "nombre_porteurs_total"
        elif "physiques residentes" in label_norm or "physiques residente" in label_norm:
            indicateur = "porteurs_physiques_residents"
        elif "physiques non residentes" in label_norm or "physiques non residente" in label_norm:
            indicateur = "porteurs_physiques_non_residents"
        elif "morales residentes" in label_norm or "morales residente" in label_norm:
            indicateur = "porteurs_morales_residents"
        elif "morales non residentes" in label_norm or "morales non residente" in label_norm:
            indicateur = "porteurs_morales_non_residents"
        else:
            indicateur = re.sub(r"[^a-z0-9]+", "_", label_norm).strip("_")

        # Valeurs : colonnes après le label, dans l'ordre des catégories
        remaining = row[label_col + 1:]
        for k, cat in enumerate(categories):
            if k < len(remaining):
                val = _safe_float(remaining[k])
                records.append({
                    "categorie": cat,
                    "indicateur": indicateur,
                    "valeur": val,
                })

    for r in records:
        r["tableau"] = "souscriptions_rachats"
    return records


# ---------------------------------------------------------------------------
# 6. Extraction complète d'un fichier
# ---------------------------------------------------------------------------

def extract_file(path: Path) -> pd.DataFrame:
    """
    Extrait toutes les données d'un fichier Excel OPCVM hebdomadaire de l'AMMC.
    Retourne un DataFrame au format long : date | categorie | tableau | indicateur | valeur
    """
    file_date = _parse_date_from_filename(path.name)
    if file_date is None:
        logger.error("Impossible d'extraire la date du fichier : %s", path.name)
        return pd.DataFrame()

    try:
        rows = _read_sheet(path)
    except Exception as e:
        logger.error("Erreur de lecture %s : %s", path.name, e)
        return pd.DataFrame()

    all_records: list[dict] = []

    # Tableau 1 — Actif net par catégorie OPCVM
    sec1 = _find_section_header(rows, "actif net par categorie")
    if sec1 is not None:
        all_records.extend(_extract_actif_net(rows, sec1))
    else:
        logger.warning("Section 'Actif net' absente dans %s", path.name)

    # Tableau 2 — Indices de performance
    sec2 = _find_section_header(rows, "indices de performance")
    if sec2 is not None:
        all_records.extend(_extract_indices(rows, sec2))
    else:
        logger.warning("Section 'Indices' absente dans %s", path.name)

    # Tableau 3 — Actif total par catégorie de valeurs
    sec3 = _find_section_header(rows, "actif total par categorie")
    if sec3 is not None:
        all_records.extend(_extract_actif_total(rows, sec3))
    else:
        logger.warning("Section 'Actif total' absente dans %s", path.name)

    # Tableau 4 — Souscriptions et rachats
    sec4 = _find_section_header(rows, "souscriptions et rachats")
    if sec4 is not None:
        all_records.extend(_extract_souscriptions_rachats(rows, sec4))
    else:
        logger.warning("Section 'Souscriptions/rachats' absente dans %s", path.name)

    if not all_records:
        logger.warning("Aucune donnée extraite de %s", path.name)
        return pd.DataFrame()

    df = pd.DataFrame(all_records)
    df["date"] = file_date.strftime("%Y-%m-%d")
    df["fichier_source"] = path.name

    return df[["date", "categorie", "tableau", "indicateur", "valeur", "fichier_source"]]


# ---------------------------------------------------------------------------
# 7. Consolidation multi-dossiers
# ---------------------------------------------------------------------------

def extract_folder(folder: Path, strict: bool = False) -> pd.DataFrame:
    """Extrait tous les fichiers Excel d'un dossier et consolide."""
    excel_files = sorted(
        f for f in folder.iterdir()
        if f.suffix.lower() in (".xls", ".xlsx")
    )
    if not excel_files:
        if strict:
            raise FileNotFoundError(f"Aucun fichier Excel dans {folder}")
        logger.warning("Aucun fichier Excel dans %s", folder)
        return pd.DataFrame()

    logger.info("Traitement de %d fichiers dans %s", len(excel_files), folder.name)

    frames = []
    errors = []
    for f in excel_files:
        try:
            df = extract_file(f)
            if not df.empty:
                frames.append(df)
                logger.info("  ✓ %s → %d lignes", f.name, len(df))
            else:
                errors.append(f.name)
        except Exception as e:
            logger.error("  ✗ %s : %s", f.name, e)
            errors.append(f.name)

    if errors:
        logger.warning("Fichiers en erreur dans %s : %s", folder.name, errors)
        if strict:
            raise RuntimeError(
                f"{len(errors)} fichier(s) Excel en erreur dans {folder}: "
                + ", ".join(errors)
            )

    if not frames:
        if strict:
            raise RuntimeError(f"Aucune donnée OPCVM extraite depuis {folder}.")
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)


def extract_all(
    folders: list[Path], output: Path, strict: bool = False
) -> pd.DataFrame:
    """Extrait et consolide les données de plusieurs dossiers, sauvegarde en CSV."""
    frames = []
    for folder in folders:
        if folder.is_dir():
            df = extract_folder(folder, strict=strict)
            if not df.empty:
                frames.append(df)
        else:
            if strict:
                raise FileNotFoundError(f"Dossier introuvable : {folder}")
            logger.warning("Dossier introuvable : %s", folder)

    if not frames:
        if strict:
            raise RuntimeError("Aucune donnée extraite des dossiers OPCVM.")
        logger.error("Aucune donnée extraite.")
        return pd.DataFrame()

    consolidated = pd.concat(frames, ignore_index=True)

    # Tri par date puis catégorie
    consolidated = consolidated.sort_values(["date", "tableau", "categorie", "indicateur"])
    consolidated = consolidated.reset_index(drop=True)

    # Sauvegarde
    output.parent.mkdir(parents=True, exist_ok=True)
    consolidated.to_csv(output, index=False, encoding="utf-8-sig")
    logger.info("Consolidé : %d lignes → %s", len(consolidated), output)

    # Résumé
    print("\n" + "=" * 60)
    print("RÉSUMÉ DE L'EXTRACTION")
    print("=" * 60)
    print(f"Fichiers traités : {consolidated['fichier_source'].nunique()}")
    print(f"Plage de dates   : {consolidated['date'].min()} -> {consolidated['date'].max()}")
    print(f"Lignes totales   : {len(consolidated)}")
    print(f"\nPar tableau :")
    print(consolidated.groupby("tableau")["valeur"].count().to_string())
    print(f"\nPar catégorie (actif_net) :")
    mask = consolidated["tableau"] == "actif_net"
    if mask.any():
        print(consolidated[mask].groupby("categorie")["valeur"].count().to_string())
    print(f"\nFichier sauvegardé : {output.resolve()}")
    print("=" * 60)

    return consolidated


# ---------------------------------------------------------------------------
# 8. Point d'entrée CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="MarocFinWatch — Extraction des fichiers OPCVM hebdomadaires AMMC"
    )
    parser.add_argument(
        "--input", "-i",
        nargs="+",
        type=Path,
        required=True,
        help="Dossiers contenant les fichiers Excel OPCVM (ex: OPCVM_2017 OPCVM_2018 OPCVM_2019)",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=Path("data/processed/opcvm_consolide.csv"),
        help="Fichier CSV de sortie (défaut: data/processed/opcvm_consolide.csv)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Afficher les logs détaillés",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Arrêter le traitement si un classeur ne peut pas être extrait.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    extract_all(args.input, args.output, strict=args.strict)


if __name__ == "__main__":
    main()
