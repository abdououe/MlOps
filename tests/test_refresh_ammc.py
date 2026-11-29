import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from openpyxl import Workbook

from preprocessing.extractor import _parse_date_from_filename, _read_sheet
from preprocessing.refresh_ammc import _extract_spreadsheets, _resource_filename


class RefreshAmmcTests(unittest.TestCase):
    def test_parses_ammc_filename_date_formats(self) -> None:
        expected = {
            "STAT_OPCVM_HEBDO_AMMC_03-01-2025.xls": (2025, 1, 3),
            "stat_opcvm_hebdo_ammc-29.11.2024.xlsx": (2024, 11, 29),
            "stat_opcvm_hebdo_ammc_020224.xls": (2024, 2, 2),
            "STAT_OPCVM_HEBDO_AMMC 31_03-2023.xls": (2023, 3, 31),
            "STAT_OPCVM_HEBDO_02062017.xls": (2017, 6, 2),
        }

        for filename, date_parts in expected.items():
            with self.subTest(filename=filename):
                parsed = _parse_date_from_filename(filename)
                self.assertIsNotNone(parsed)
                self.assertEqual((parsed.year, parsed.month, parsed.day), date_parts)

    def test_resource_without_extension_uses_ckan_zip_format(self) -> None:
        resource = {"name": "Archive OPCVM 2025", "format": "ZIP"}

        self.assertEqual(_resource_filename(resource, 1), "Archive OPCVM 2025.zip")

    def test_reads_xlsx_content_with_xls_extension(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "weekly.xls"
            workbook = Workbook()
            workbook.active.append(["Categorie", "Montant"])
            workbook.active.append(["Actions", 12.5])
            workbook.save(path)

            self.assertEqual(
                _read_sheet(path),
                [["Categorie", "Montant"], ["Actions", 12.5]],
            )

    def test_zip_extraction_flattens_spreadsheets_and_rejects_traversal(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            archive = root / "archive.zip"
            destination = root / "extracted"
            destination.mkdir()
            with zipfile.ZipFile(archive, "w") as workbook:
                workbook.writestr("nested/weekly.xls", b"workbook")

            self.assertEqual(_extract_spreadsheets(archive, destination), 1)
            self.assertEqual((destination / "weekly.xls").read_bytes(), b"workbook")

            with zipfile.ZipFile(archive, "w") as workbook:
                workbook.writestr("../outside.xls", b"unsafe")
            with self.assertRaisesRegex(ValueError, "dangereux"):
                _extract_spreadsheets(archive, destination)


if __name__ == "__main__":
    unittest.main()
