# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Everything a reader could copy on its own names Esad Kopru: the documents, the code, the pictures and the pages.

Standard library only. The rules for reuse are in CREDITS.md.
"""
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTHOR = "Esad Kopru"
REFERENCE = "Kopru, Esad (2026). S2S Bias Correction: a Space-Time Transformer for Subseasonal Forecast Calibration. https://github.com/efkopru/s2s-transformer-bias-correction. Licensed CC BY 4.0."
CODE = (".py", ".yml", ".sh")
PICTURES = (".png", ".jpg", ".jpeg", ".webp", ".svg")
# Work by others, and files that cannot carry a line; the documents beside them do.
EXCEPT = ()


def tracked(*endings):
    """The files of the repository with one of these endings, by their path."""
    try:
        names = subprocess.run(["git", "ls-files", "-z"], cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        raise unittest.SkipTest("this check needs the Git checkout")
    found = {}
    for name in names.decode("utf-8").split("\0"):
        if name.lower().endswith(endings) and not name.startswith(EXCEPT) and (ROOT / name).is_file():
            found[name] = ROOT / name
    return found


def words(path):
    return path.read_text(encoding="utf-8", errors="replace")


class Credits(unittest.TestCase):
    def test_the_terms_and_the_reference_name_the_author(self):
        for name in ("CREDITS.md", "README.md"):
            with self.subTest(name):
                self.assertIn(REFERENCE, re.sub(r"\s+", " ", words(ROOT / name).replace("*", "").replace("> ", "")))
        citation = words(ROOT / "CITATION.cff")
        for line in ('  - family-names: "Kopru"', '    given-names: "Esad"'):
            self.assertIn(line, citation)

    def test_every_document_names_the_author(self):
        for name, path in tracked(".md", ".html", ".ipynb").items():
            with self.subTest(name):
                self.assertIn(AUTHOR, words(path))

    def test_every_code_file_begins_with_the_notice(self):
        for name, path in tracked(*CODE).items():
            with self.subTest(name):
                top = "\n".join(words(path).split("\n")[:12])
                self.assertRegex(top, r"Copyright (\(c\) )?[\d-]+ " + AUTHOR)

    def test_every_picture_and_pdf_carries_the_credit_inside_the_file(self):
        for name, path in tracked(*PICTURES).items():
            with self.subTest(name):
                self.assertIn(AUTHOR.encode(), path.read_bytes())
        for name, path in tracked(".pdf").items():
            with self.subTest(name):                    # an edited PDF keeps its old fields too, and the last ones count
                authors = re.findall(rb"/Author ?\(([^)]*)\)", path.read_bytes())
                self.assertEqual(authors[-1:], [AUTHOR.encode()])


if __name__ == "__main__":
    unittest.main()
