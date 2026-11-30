import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from stage16_audit_xlsx import FIELDS, iter_sheet_rows  # noqa: E402


class Stage16XlsxAuditTests(unittest.TestCase):
    def test_reads_all_cells_even_when_xlsx_dimension_is_wrong(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "broken-dimension.xlsx"
            xml = """<?xml version="1.0" encoding="UTF-8"?>
            <worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
              <dimension ref="A1:A4"/><sheetData>
                <row r="1">{headers}</row>
                <row r="2">{descriptions}</row>
                <row r="3">{units}</row>
                <row r="4">{values}</row>
              </sheetData>
            </worksheet>"""

            def cells(row: int, values: tuple[str, ...]) -> str:
                return "".join(
                    f'<c r="{chr(65 + i)}{row}" t="inlineStr"><is><t>{value}</t></is></c>'
                    for i, value in enumerate(values)
                )

            worksheet = xml.format(
                headers=cells(1, FIELDS),
                descriptions=cells(2, tuple("description" for _ in FIELDS)),
                units=cells(3, tuple("unit" for _ in FIELDS)),
                values=cells(4, ("000001", "2026-11-27", "10", "12", "9", "11", "100", "1100", "0.1", "10")),
            )
            with ZipFile(path, "w") as archive:
                archive.writestr("xl/worksheets/sheet1.xml", worksheet)

            rows = list(iter_sheet_rows(path))

            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[0][1], list(FIELDS))
            self.assertEqual(rows[3][1], ["000001", "2026-11-27", "10", "12", "9", "11", "100", "1100", "0.1", "10"])


if __name__ == "__main__":
    unittest.main()
