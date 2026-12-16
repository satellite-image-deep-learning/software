import csv
import itertools
import unittest
from io import StringIO
from pathlib import Path

import check_usability as checker


URL = "https://github.com/team/tool"
PAPER = "https://example.org/paper"
GREEN = f"* 🟢 [Tool]({URL}) -> Process local images"
NOTE = "Requires an API key."
YELLOW = f"* 🟡 [Tool]({URL}) -> Fetch imagery · *{NOTE}*"
ROW = (URL, "green", "")
CONFIRM = checker.CONFIRMATION + "\n"


def table(*rows):
    data = StringIO()
    writer = csv.writer(data)
    writer.writerow(checker.COLUMNS)
    for url, rating, note in rows:
        writer.writerow(["Tool", url, rating, note, "Read imagery", "pip install tool",
                         "Python", "MIT", "v1", "Reviewed examples", "2026-12-15", url, PAPER])
    data.seek(0)
    return data


def report(url=URL, rating="Green", scope="Tool v1"):
    return f"""URL: {url}
Model: Example
Scope: {scope}
Rating: {rating}
Reason: Checked setup and examples
Licences: MIT
Evidence: {url}
"""


class UsabilityTests(unittest.TestCase):
    def check(self, text, *rows, before=None, previous=(), body=""):
        return checker.validate(text if before is None else before, text, table(*rows),
                                table(*previous), body)

    def test_catalogue(self):
        root = Path(__file__).resolve().parents[2]
        text = (root / "README.md").read_text()
        with (root / "USABILITY.csv").open(newline="", encoding="utf-8-sig") as stream:
            self.assertEqual(checker.validate(text, text, stream, None, ""), [])

    def test_initial_import_checks_catalogue_without_reports(self):
        self.assertFalse(checker.validate("", GREEN, table(ROW), None, ""))
        self.assertTrue(checker.validate("", GREEN, table(), None, ""))

    def test_rating_matrix(self):
        for (rating, light), other in itertools.product(checker.LIGHT.items(), checker.LIGHT):
            note = NOTE if light in ("🟡", "🔴") else ""
            line = f"* {light} [Tool]({URL})" + (f" · *{note}*" if note else "")
            self.assertEqual(bool(self.check(line, (URL, other, note))), rating != other)

    def test_missing_duplicate_stale_and_mismatched_rows(self):
        self.assertTrue(self.check(GREEN))
        self.assertTrue(self.check(GREEN, ROW, ROW))
        self.assertTrue(self.check("", ROW))
        self.assertTrue(self.check(GREEN.replace("Tool", "Other"), ROW))
        self.assertTrue(self.check(GREEN.replace(URL, URL + "/"), ROW))
        self.assertTrue(self.check(f"* [Tool]({URL})", previous=[(URL, "unrated", "")]))

    def test_green_comments(self):
        for suffix in [" · *Works without keys.*", " *(No issues found.)*",
                       " · *Works without keys.* More text"]:
            self.assertTrue(self.check(GREEN + suffix, ROW))
        self.assertTrue(self.check(GREEN, (URL, "green", NOTE)))

    def test_note_boundaries_and_exact_match(self):
        for length in [2, 3, 10, 11]:
            note = " ".join(["word"] * length)
            result = self.check(YELLOW.replace(NOTE, note), (URL, "yellow", note))
            self.assertEqual(bool(result), length in (2, 11))
        self.assertTrue(self.check(YELLOW, (URL, "yellow", "Other valid note.")))
        for suffix in [" trailing text", " · *Another short note.*"]:
            self.assertTrue(self.check(YELLOW + suffix, (URL, "yellow", NOTE)))

    def test_order_and_headings(self):
        lines, rows = [], []
        for rating, light in checker.LIGHT.items():
            url = URL + str(len(rows))
            note = NOTE if light in ("🟡", "🔴") else ""
            lines.append(f"* {light} [Tool]({url})" + (f" · *{note}*" if note else ""))
            rows.append((url, rating, note))
        for order in itertools.permutations(lines):
            self.assertEqual(bool(self.check("\n".join(order), *rows)), list(order) != lines)
        self.assertFalse(self.check("\n### Next\n".join(reversed(lines)), *rows))

    def test_duplicates_and_shared_references(self):
        for alias in [URL, URL.upper().replace("HTTPS", "https") + ".git/tree/main"]:
            self.assertTrue(self.check(GREEN + "\n## More\n" + GREEN.replace(URL, alias), ROW))
        reference = " [Docs](https://github.com/team/docs)"
        self.assertFalse(self.check(GREEN + reference + "\n" + GREEN.replace(URL, URL+"2")
                                    + reference, ROW, (URL+"2", "green", "")))

    def test_two_catalogue_links_to_one_source(self):
        docs = "https://tool.example.org/docs"
        data = table(ROW, (docs, "green", "")).getvalue().replace(
            "," + docs + "," + PAPER, "," + URL + "/tree/v1," + PAPER)
        text = GREEN + "\n" + GREEN.replace(URL, docs)
        errors = checker.validate(text, text, StringIO(data), None, "")
        self.assertTrue(any("duplicate source" in error for error in errors))

    def test_template_and_prompt(self):
        root = Path(__file__).resolve().parents[2]
        template = (root / ".github/pull_request_template.md").read_text()
        self.assertIn(checker.CONFIRMATION.replace("[x]", "[ ]"), template)
        prompt = (root / "CONTRIBUTING.md").read_text()
        for text in (template, prompt):
            self.assertEqual(tuple(next(checker.reports(text))), checker.FIELDS)

    def test_split_or_numbered_entries(self):
        for suffix in ["\n   Broken text", "\n\nClassification", "## Next", " 🟡 " + PAPER]:
            self.assertTrue(self.check(GREEN + suffix, ROW))
        self.assertTrue(self.check("1. " + GREEN[2:], before="", body=CONFIRM + report()))

    def test_new_and_replaced_links(self):
        for body in ["", report(), CONFIRM + report() * 2, CONFIRM + report(rating="Red"),
                     CONFIRM + report().replace("Model: Example", ""),
                     CONFIRM + report().replace("Evidence: " + URL, "Evidence: none"),
                     "<!--" + CONFIRM + report() + "-->"]:
            self.assertTrue(self.check(GREEN, ROW, before="", body=body))
        self.assertFalse(self.check(GREEN, ROW, before="* " + PAPER, body=CONFIRM + report()))

    def test_supporting_resources(self):
        line = GREEN + " [Paper](" + PAPER + ")"
        self.assertTrue(self.check(line, ROW, before=GREEN))
        body = CONFIRM + report(PAPER, "Unrated", "Supporting resource, paper")
        self.assertFalse(self.check(line, ROW, before=GREEN, body=body))
        self.assertFalse(self.check("* " + PAPER, before="", body=body))
        self.assertTrue(self.check("* " + PAPER, before="", body=body.replace(
            "Supporting resource", "Tool")))
        self.assertFalse(self.check("* [Contents](https://github.com/satellite-image-deep-learning/software#x)",
                                    before=""))

    def test_bad_csv(self):
        data = table(ROW).getvalue()
        for bad in ["project,url\n", data.replace("2026-12-15", "2026-13-15"),
                    data.replace("MIT", ""), data.replace(PAPER, "missing"),
                    data.replace("green", "unknown"), data + '"bad']:
            self.assertTrue(checker.validate(GREEN, GREEN, StringIO(bad), None, ""))


if __name__ == "__main__":
    unittest.main()
