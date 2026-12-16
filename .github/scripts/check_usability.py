"""Check software catalogue entries and contributor reports without network access."""

import csv
import io
import json
import os
import re
import sys
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

CONFIRMATION = "- [x] I ran an LLM assessment for every new link and checked the evidence myself."
FIELDS = ("URL", "Model", "Scope", "Rating", "Reason", "Licences", "Evidence")
COLUMNS = ("project", "url", "rating", "comment", "task", "installation", "key_dependencies",
           "licence", "relevant_activity", "assessment", "reviewed_on", "source_revision",
           "supporting_evidence")
LIGHT = {"green": "🟢", "yellow": "🟡", "red": "🔴", "unrated": ""}
URL = re.compile(r"""https?://[^\s<>"'()]+(?:\([^()\s]*\)[^\s<>"'()]*)*""", re.I)
HEADING = re.compile(r"^ {0,3}#{1,6}(?:\s|$)")
BULLET = re.compile(r"^ {0,3}[-*+]\s+")
NOTE = re.compile(r"·\s*\*([^*]*)\*")
SELF = "github.com/satellite-image-deep-learning/software"


def identity(url):
    """Canonical project key. Supporting links are not project identifiers."""
    parsed = urlsplit(url)
    host = (parsed.hostname or "").removeprefix("www.")
    if (not host or parsed.scheme not in ("http", "https")
            or any(c.isspace() for c in url)):
        raise ValueError(f"expected HTTP(S) URL, got {url!r}")
    path = parsed.path.strip("/")
    parts = path.split("/")
    if host == "github.com" and len(parts) >= 2:
        return host + "/" + "/".join(parts[:2]).lower().removesuffix(".git")
    if host.startswith("gitlab."):
        return host + "/" + path.lower().split("/-/")[0].removesuffix(".git")
    return parsed._replace(netloc=host, path="/" + path, fragment="").geturl()


def links(text):
    for match in URL.finditer(text):
        url = match[0].rstrip(".,;:!")
        if identity(url) != SELF:
            yield url


def primary(line):
    if BULLET.match(line):
        return next(links(line), None)


def read_rows(stream, errors):
    records = {}
    sources = {}
    reader = csv.DictReader(stream, strict=True)
    if tuple(reader.fieldnames or []) != COLUMNS:
        errors.append("USABILITY.csv: restore the expected header.")
        return records
    for row in reader:
        where = f"USABILITY.csv line {reader.line_num}"
        if None in row or any(not (row[k] or "").strip() for k in COLUMNS if k != "comment"):
            errors.append(f"{where}: fill all fields except the optional comment.")
            continue
        try:
            key = identity(row["url"])
            source_key = identity(row["source_revision"])
            for source in row["supporting_evidence"].split():
                identity(source)
            if date.fromisoformat(row["reviewed_on"]).isoformat() != row["reviewed_on"]:
                raise ValueError("use YYYY-MM-DD for reviewed_on")
        except ValueError as exc:
            errors.append(f"{where}: {exc}")
            continue
        # A documentation link and a repository link can describe the same tool.
        if source_key in sources:
            errors.append(f"{where}: duplicate source project from line {sources[source_key]}.")
        sources[source_key] = reader.line_num
        if key in records:
            errors.append(f"{where}: duplicate row for {key}.")
        if row["rating"] not in LIGHT:
            errors.append(f"{where}: invalid rating for {key}.")
        records[key] = row
    return records


def reports(body):
    current = None
    for line in body.splitlines():
        key, sep, value = line.strip().partition(":")
        if key == "URL" and sep:
            if current is not None:
                yield current
            current = {}
        if current is not None and key in FIELDS and sep:
            current[key] = value.strip()
    if current is not None:
        yield current


def check_reports(added, body, records, errors):
    supporting = set()
    if not added:
        return supporting
    if CONFIRMATION.lower() not in {line.strip().lower() for line in body.splitlines()}:
        errors.append("Complete the contributor confirmation in the PR template.")
    submitted = list(reports(body))
    for url in sorted(added):
        matches = [r for r in submitted if r["URL"] == url]
        if len(matches) != 1:
            errors.append(f"{url} needs exactly one report.")
            continue
        report = matches[0]
        missing = [k for k in FIELDS if not report.get(k)]
        if missing:
            errors.append(f"{url} needs {', '.join(missing)}.")
            continue
        rating = report["Rating"].lower()
        if rating not in LIGHT:
            errors.append(f"{url} needs a valid rating.")
        if not any(links(report["Evidence"])):
            errors.append(f"{url} needs a source URL in Evidence.")
        row = records.get(identity(url))
        if row and row["url"] == url and row["rating"] != rating:
            errors.append(f"{url}: report rating disagrees with USABILITY.csv.")
        if report["Scope"].lower().startswith("supporting resource") and rating == "unrated":
            supporting.add(url)
    return supporting


def check_catalogue(before, after, records, previous, supporting, errors):
    existing = {url for line in before.splitlines() if (url := primary(line))}
    seen = {}
    last_rank = -1
    last_bullet = None
    for number, line in enumerate(after.splitlines(), 1):
        where = f"README.md line {number}"
        if HEADING.match(line):
            last_rank = -1
            last_bullet = None
            continue
        if not line.strip():
            continue
        if re.match(r"^\s*\d+[.)]\s+", line):
            errors.append(f"{where}: use an unordered bullet for catalogue entries.")
            continue
        if not BULLET.match(line):
            if last_bullet and (number == last_bullet + 1 or line[0].isspace()
                                or not line.rstrip().endswith((".", "!", "?", ":"))):
                errors.append(f"{where}: possible split description after line {last_bullet}.")
            last_bullet = None
            continue
        last_bullet = number
        if re.search(r"#{2,6}\s", line):
            errors.append(f"{where}: put headings on a separate line.")
        text = BULLET.sub("", line)
        light = text[:1] if text[:1] in LIGHT.values() else ""
        if any(symbol in text[1:] for symbol in LIGHT.values() if symbol):
            errors.append(f"{where}: put one light first.")
        url = primary(line)
        if not url:
            if light or NOTE.search(line):
                errors.append(f"{where}: assessment needs an external project URL.")
            continue
        rank = list(LIGHT.values()).index(light)
        if rank < last_rank:
            errors.append(f"{where}: expected 🟢, 🟡, 🔴, then unmarked within each section.")
        last_rank = max(last_rank, rank)
        key = identity(url)
        if key in seen:
            errors.append(f"{where}: duplicate project {key} from line {seen[key]}.")
        seen[key] = number
        row = records.get(key)
        notes = list(NOTE.finditer(line))
        comment = ""
        if light in ("🟡", "🔴"):
            if len(notes) == 1 and not line[notes[0].end():].strip():
                comment = notes[0][1]
            words = sum(any(c.isalnum() for c in w) for w in comment.split())
            if not 3 <= words <= 10:
                errors.append(f"{where}: end with one 3–10 word note, e.g. · *Requires an API key.*")
        elif notes or re.search(r"\*\([^*]+\)\*", line):
            errors.append(f"{where}: remove the assessment comment.")
        if not row:
            if light or key in previous or (url not in existing and url not in supporting):
                errors.append(f"{where}: add a USABILITY.csv row for {url}.")
            continue
        if row["url"] != url or not text.removeprefix(light).lstrip().startswith(
                f'[{row["project"]}]({url})'):
            errors.append(f"{where}: use the exact project name and URL from USABILITY.csv.")
        if light != LIGHT.get(row["rating"]) or row["comment"] != comment:
            errors.append(f"{where}: rating or comment disagrees with USABILITY.csv.")
    for key in sorted(records.keys() - seen):
        errors.append(f"USABILITY.csv: no corresponding README entry for {key}.")


def validate(before, after, csv_file, previous_file, body):
    errors = []
    try:
        records = read_rows(csv_file, errors)
        previous = read_rows(previous_file, errors) if previous_file is not None else {}
        body = re.sub(r"<!--.*?-->", "", body, flags=re.S)
        added = set(links(after)) - set(links(before)) if previous_file is not None else set()
        supporting = check_reports(added, body, records, errors)
        check_catalogue(before, after, records, previous, supporting, errors)
    except (csv.Error, ValueError) as exc:
        errors.append(f"Invalid catalogue data: {exc}")
    return errors


if __name__ == "__main__":
    before, after, current, *old = map(Path, sys.argv[1:])
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    previous = io.StringIO(old[0].read_text(encoding="utf-8-sig")) if old else None
    with current.open(encoding="utf-8-sig", newline="") as stream:
        errors = validate(before.read_text(), after.read_text(), stream, previous,
                          event["pull_request"]["body"] or "")
    if errors:
        for error in errors:
            print("Validation error:", error)
        sys.exit(1)
    print("Catalogue checks passed. Review evidence manually.")
