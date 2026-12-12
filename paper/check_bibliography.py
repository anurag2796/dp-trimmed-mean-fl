#!/usr/bin/env python3
"""Validates references.bib consistency by resolving authoritative identifiers (DOI / arXiv eprint).

Resolves each entry's identifier via authoritative sources (Crossref / doi.org for DOI,
arXiv API / DataCite for eprint), and diffs title, authors (family names), year, and venue.
Entries without identifiers are marked 'unresolved'. Discrepancies are reported as 'mismatch'.

Usage:
    python research/paper/check_bibliography.py [--online]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

_p1 = Path(__file__).resolve().parents[1]
if (_p1 / "paper").exists():
    RESEARCH_DIR = _p1
    REPO_ROOT = _p1.parent
else:
    REPO_ROOT = Path(__file__).resolve().parents[2]
    RESEARCH_DIR = REPO_ROOT / "research"

LATEX_DIR = RESEARCH_DIR / "paper" / "latex"
BIB_PATH = LATEX_DIR / "references.bib"
RESULTS_DIR = RESEARCH_DIR / "results" / "bibliography"
OUTPUT_JSON = RESULTS_DIR / "2026-11-15-bib-check.json"

GENERIC_USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"


def normalize_text(s: str) -> str:
    if not s:
        return ""
    # Strip LaTeX accents and commands
    s = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\['`^\"~c]\s*\{?([a-zA-Z])\}?", r"\1", s)
    s = re.sub(r"[{}\\`'\"~^]", "", s)
    s = unicodedata.normalize("NFKD", s).encode("ASCII", "ignore").decode("utf-8")
    s = re.sub(r"[^\w\s-]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip().lower()


def parse_bib_authors(author_str: str) -> list[str]:
    families = []
    authors = re.split(r"\s+and\s+", author_str.strip(), flags=re.IGNORECASE)
    for a in authors:
        a = a.strip()
        if not a:
            continue
        if "," in a:
            family = a.split(",")[0].strip()
        else:
            family = a.split()[-1].strip()
        family_clean = normalize_text(family)
        if family_clean:
            families.append(family_clean)
    return families


def parse_bib_entries(bib_text: str) -> dict[str, dict]:
    entries = {}
    pattern = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", re.MULTILINE)
    matches = list(pattern.finditer(bib_text))
    for i, match in enumerate(matches):
        entry_type = match.group(1).lower()
        key = match.group(2)
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(bib_text)
        body = bib_text[start:end]

        fields = {}
        for line in body.splitlines():
            m = re.match(r'\s*(\w+)\s*=\s*[\{"](.+)[\}"],?\s*$', line)
            if m:
                val = m.group(2).rstrip('}", ')
                fields[m.group(1).lower()] = val.strip()

        entries[key] = {
            "type": entry_type,
            "fields": fields,
        }
    return entries


def find_citations(tex_text: str) -> set[str]:
    citations = set()
    for m in re.finditer(r"\\cite[a-zA-Z*]*(?:\[[^\]]*\])*\{([^}]+)\}", tex_text):
        for key in m.group(1).split(","):
            cleaned = key.strip()
            if cleaned:
                citations.add(cleaned)
    return citations


def resolve_doi(doi: str) -> dict | None:
    doi_clean = doi.strip()
    # 1. Try Crossref API
    crossref_url = f"https://api.crossref.org/works/{urllib.parse.quote(doi_clean)}"
    req = urllib.request.Request(crossref_url, headers={"User-Agent": GENERIC_USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode())
            item = data.get("message", {})
            title_parts = item.get("title", [])
            subtitle_parts = item.get("subtitle", [])
            title = " ".join(title_parts + subtitle_parts).strip()
            
            issued = item.get("issued", {}).get("date-parts", [[None]])[0][0]
            if not issued:
                issued = item.get("published-print", {}).get("date-parts", [[None]])[0][0]
            if not issued:
                issued = item.get("published-online", {}).get("date-parts", [[None]])[0][0]
                
            authors = [normalize_text(a.get("family", "")) for a in item.get("author", []) if a.get("family")]
            container = item.get("container-title", [])
            venue = container[0] if container else item.get("publisher", "")
            return {
                "source": "Crossref",
                "id": doi_clean,
                "title": title,
                "year": str(issued) if issued else "",
                "authors": authors,
                "venue": venue,
            }
    except Exception:
        pass

    # 2. Try doi.org content negotiation
    doi_url = f"https://doi.org/{urllib.parse.quote(doi_clean)}"
    req = urllib.request.Request(doi_url, headers={"Accept": "application/json", "User-Agent": GENERIC_USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            item = json.loads(resp.read().decode())
            title = item.get("title", "")
            if isinstance(title, list):
                title = " ".join(title)
            issued = item.get("issued", {}).get("date-parts", [[None]])[0][0]
            authors = [normalize_text(a.get("family", "")) for a in item.get("author", []) if a.get("family")]
            venue = item.get("container-title", "")
            if isinstance(venue, list):
                venue = venue[0] if venue else ""
            return {
                "source": "doi.org",
                "id": doi_clean,
                "title": title,
                "year": str(issued) if issued else "",
                "authors": authors,
                "venue": venue,
            }
    except Exception:
        pass

    return None


def resolve_arxiv(eprint: str) -> dict | None:
    aid = re.sub(r"^(?:arxiv:)?", "", eprint.strip(), flags=re.IGNORECASE)
    aid_base = re.sub(r"v\d+$", "", aid)

    # 1. Try arXiv Export API
    arxiv_url = f"https://export.arxiv.org/api/query?id_list={urllib.parse.quote(aid_base)}"
    req = urllib.request.Request(arxiv_url, headers={"User-Agent": GENERIC_USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            root = ET.fromstring(resp.read())
            entry = root.find("{http://www.w3.org/2005/Atom}entry")
            if entry is not None:
                title = entry.find("{http://www.w3.org/2005/Atom}title").text.strip().replace("\n", " ")
                pub = entry.find("{http://www.w3.org/2005/Atom}published").text.strip()[:4]
                authors = [
                    normalize_text(a.find("{http://www.w3.org/2005/Atom}name").text.strip().split()[-1])
                    for a in entry.findall("{http://www.w3.org/2005/Atom}author")
                ]
                jrnl = entry.find("{http://arxiv.org/schemas/atom}journal_ref")
                venue = jrnl.text.strip() if (jrnl is not None and jrnl.text) else "arXiv preprint"
                return {
                    "source": "arXiv API",
                    "id": aid_base,
                    "title": title,
                    "year": pub,
                    "authors": authors,
                    "venue": venue,
                }
    except Exception:
        pass

    # 2. Try DataCite (for arXiv DOIs: 10.48550/arXiv.<id>)
    datacite_url = f"https://api.datacite.org/dois/10.48550/arXiv.{urllib.parse.quote(aid_base)}"
    req = urllib.request.Request(datacite_url, headers={"User-Agent": GENERIC_USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())
            attrs = data.get("data", {}).get("attributes", {})
            titles = attrs.get("titles", [])
            title = titles[0].get("title", "") if titles else ""
            year = str(attrs.get("publicationYear") or "")
            authors = [normalize_text(c.get("familyName", "")) for c in attrs.get("creators", []) if c.get("familyName")]
            return {
                "source": "DataCite (arXiv)",
                "id": aid_base,
                "title": title,
                "year": year,
                "authors": authors,
                "venue": "arXiv preprint",
            }
    except Exception:
        pass

    # 3. Fallback: arXiv abstract HTML page metadata
    abs_url = f"https://arxiv.org/abs/{urllib.parse.quote(aid_base)}"
    req = urllib.request.Request(abs_url, headers={"User-Agent": GENERIC_USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
            tm = re.search(r'<meta\s+name="citation_title"\s+content="([^"]+)"', html)
            title = tm.group(1).replace("\n", " ").strip() if tm else ""
            author_matches = re.findall(r'<meta\s+name="citation_author"\s+content="([^"]+)"', html)
            authors = []
            for a in author_matches:
                fam = a.split(",")[0].strip() if "," in a else a.split()[-1].strip()
                fam_norm = normalize_text(fam)
                if fam_norm:
                    authors.append(fam_norm)
            dm = re.search(r'<meta\s+name="citation_date"\s+content="(\d{4})', html)
            year = dm.group(1) if dm else ""
            return {
                "source": "arXiv abs",
                "id": aid_base,
                "title": title,
                "year": year,
                "authors": authors,
                "venue": "arXiv preprint",
            }
    except Exception:
        pass

    return None


def match_family(a: str, b: str) -> bool:
    if not a or not b:
        return False
    if a == b:
        return True
    # Handle particles like 'el mhamdi' vs 'mhamdi', 'y arcas' vs 'arcas'
    if a.endswith(" " + b) or b.endswith(" " + a):
        return True
    return False


def diff_metadata(key: str, fields: dict, resolved: dict) -> list[str]:
    diffs = []

    # Title check (accept title OR titlealias)
    res_title = normalize_text(resolved.get("title", ""))
    bib_title = normalize_text(fields.get("title", ""))
    bib_alias = normalize_text(fields.get("titlealias", ""))

    matched_title = False
    match_source = None

    if bib_title and res_title:
        bib_words = set(bib_title.split())
        res_words = set(res_title.split())
        overlap = len(bib_words & res_words)
        total = max(len(bib_words), len(res_words))
        if overlap / total >= 0.6:
            matched_title = True
            match_source = "title"

    if not matched_title and bib_alias and res_title:
        alias_words = set(bib_alias.split())
        res_words = set(res_title.split())
        overlap = len(alias_words & res_words)
        total = max(len(alias_words), len(res_words))
        if overlap / total >= 0.6:
            matched_title = True
            match_source = "titlealias"

    if res_title and (bib_title or bib_alias):
        if matched_title:
            if match_source == "titlealias":
                diffs.append(f"matched on titlealias ('{fields.get('titlealias')}')")
        else:
            diff_msg = f"title mismatch: bib='{fields.get('title')}'"
            if bib_alias:
                diff_msg += f" (titlealias='{fields.get('titlealias')}')"
            diff_msg += f" vs res='{resolved.get('title')}'"
            diffs.append(diff_msg)

    # Author check (family names)
    bib_authors = parse_bib_authors(fields.get("author", ""))
    res_authors = resolved.get("authors", [])
    if bib_authors and res_authors:
        # Check first author match
        first_bib = bib_authors[0]
        first_res = res_authors[0]
        if not match_family(first_bib, first_res):
            diffs.append(f"first author mismatch: bib={first_bib} vs res={first_res}")
        else:
            # Check for author set discrepancies
            missing_in_res = [b for b in bib_authors if not any(match_family(b, r) for r in res_authors)]
            missing_in_bib = [r for r in res_authors if not any(match_family(r, b) for b in bib_authors)]
            if missing_in_res or missing_in_bib:
                diffs.append(
                    f"author set discrepancy: bib missing {missing_in_bib or 'none'}, res missing {missing_in_res or 'none'}"
                )

    # Year check
    bib_year = str(fields.get("year", "")).strip()
    res_year = str(resolved.get("year", "")).strip()
    if bib_year and res_year:
        try:
            by = int(bib_year)
            ry = int(res_year)
            if abs(by - ry) > 2:
                diffs.append(f"year mismatch: bib={by} vs res={ry}")
            elif abs(by - ry) > 0:
                diffs.append(f"year difference: bib={by} vs res={ry} (preprint vs publication window)")
        except ValueError:
            if bib_year != res_year:
                diffs.append(f"year mismatch: bib={bib_year} vs res={res_year}")

    # Venue check
    bib_venue = normalize_text(fields.get("booktitle", fields.get("journal", "")))
    res_venue = normalize_text(resolved.get("venue", ""))
    if bib_venue and res_venue:
        bib_words = set(bib_venue.split())
        res_words = set(res_venue.split())
        overlap = bib_words & res_words
        if not overlap and "arxiv" not in bib_venue and "arxiv" not in res_venue:
            diffs.append(f"venue note: bib='{fields.get('booktitle', fields.get('journal'))}' vs res='{resolved.get('venue')}'")

    return diffs


def main() -> int:
    parser = argparse.ArgumentParser(description="Authoritative identifier-based bibliography validation")
    parser.add_argument("--online", action="store_true", default=False, help="Resolve identifiers online via Crossref and arXiv APIs")
    parser.add_argument("--offline", action="store_true", default=False, help="Run offline citation and bib completeness checks only")
    args = parser.parse_args()

    if not BIB_PATH.exists():
        print(f"Error: {BIB_PATH} not found", file=sys.stderr)
        return 1

    bib_text = BIB_PATH.read_text(encoding="utf-8")
    entries = parse_bib_entries(bib_text)
    try:
        rel_bib = BIB_PATH.relative_to(REPO_ROOT)
    except ValueError:
        rel_bib = BIB_PATH
    print(f"Loaded {len(entries)} entries from {rel_bib}")

    # Check LaTeX citations across main.tex and sections/*.tex
    tex_files = sorted([f for f in LATEX_DIR.rglob("*.tex") if not f.name.startswith(".")])
    all_citations = set()
    for tf in tex_files:
        cites = find_citations(tf.read_text(encoding="utf-8"))
        all_citations.update(cites)
        try:
            rel_tf = tf.relative_to(LATEX_DIR)
        except ValueError:
            rel_tf = tf.name
        print(f"Found {len(cites)} citations in {rel_tf}")

    missing_keys = all_citations - set(entries.keys())
    if missing_keys:
        print(f"\n[FAIL] Missing bibliography entries for citations: {sorted(missing_keys)}")
        return 1
    else:
        print(f"\n[OK] All {len(all_citations)} LaTeX citations resolve in references.bib")

    uncited_keys = set(entries.keys()) - all_citations
    if uncited_keys:
        print(f"[NOTE] {len(uncited_keys)} bibliography entries in references.bib are uncited: {sorted(uncited_keys)}")
    else:
        print(f"[OK] All {len(entries)} bibliography entries are cited")

    # Check field completeness
    required_fields = {"title", "author", "year"}
    missing_fields_total = 0
    for key, data in entries.items():
        fields = data["fields"]
        missing = required_fields - set(fields.keys())
        if missing:
            print(f"[FAIL] Entry {key} missing required fields: {missing}")
            missing_fields_total += 1
    if missing_fields_total > 0:
        return 1

    print("[OK] All entries have title, author, and year\n")

    if not args.online:
        print("[OK] Offline bibliography check completed successfully.")
        return 0

    results = []
    resolved_count = 0
    mismatch_count = 0
    unresolved_count = 0
    no_id_count = 0

    print("Resolving authoritative identifiers (DOI / eprint) and diffing metadata:\n")
    print("| Entry Key | Identifier Type | Identifier | Status | Differences |")
    print("|---|---|---|---|---|")

    for key in sorted(entries.keys()):
        data = entries[key]
        fields = data["fields"]
        doi = fields.get("doi")
        eprint = fields.get("eprint")

        identifier_type = None
        identifier_val = None
        resolved_info = None

        if doi:
            identifier_type = "doi"
            identifier_val = doi
            time.sleep(0.4)
            resolved_info = resolve_doi(doi)
        elif eprint:
            identifier_type = "eprint"
            identifier_val = eprint
            time.sleep(0.4)
            resolved_info = resolve_arxiv(eprint)

        if not identifier_type:
            status = "no_identifier"
            no_id_count += 1
            diffs = ["No DOI or eprint identifier specified"]
            print(f"| `{key}` | None | None | **No Identifier** | {diffs[0]} |")
        elif not resolved_info:
            status = "unresolved"
            unresolved_count += 1
            diffs = [f"Identifier {identifier_val} could not be resolved from authoritative source"]
            print(f"| `{key}` | `{identifier_type}` | `{identifier_val}` | **Unresolved** | Resolution failed |")
        else:
            diffs = diff_metadata(key, fields, resolved_info)
            # Filter diffs: fatal mismatches vs minor notes
            fatal_mismatches = [d for d in diffs if "mismatch" in d]
            if fatal_mismatches:
                status = "mismatch"
                mismatch_count += 1
                diff_desc = "; ".join(diffs)
                print(f"| `{key}` | `{identifier_type}` | `{identifier_val}` | **Mismatch** | {diff_desc} |")
            else:
                status = "resolved"
                resolved_count += 1
                diff_desc = "; ".join(diffs) if diffs else "None (clean match)"
                print(f"| `{key}` | `{identifier_type}` | `{identifier_val}` | **Resolved** | {diff_desc} |")

        results.append({
            "key": key,
            "identifier_type": identifier_type,
            "identifier": identifier_val,
            "status": status,
            "bib": {
                "title": fields.get("title", ""),
                "authors": parse_bib_authors(fields.get("author", "")),
                "year": fields.get("year", ""),
                "venue": fields.get("booktitle", fields.get("journal", "")),
            },
            "resolved": resolved_info,
            "diffs": diffs,
        })

    # Summary
    summary = {
        "total_entries": len(entries),
        "resolved": resolved_count,
        "mismatches": mismatch_count,
        "unresolved": unresolved_count,
        "no_identifier": no_id_count,
        "results": results,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    try:
        rel_out = OUTPUT_JSON.relative_to(REPO_ROOT)
    except ValueError:
        rel_out = OUTPUT_JSON
    print(f"\nWrote validation results to {rel_out}")
    print(f"Summary: {resolved_count} resolved, {mismatch_count} mismatches, {unresolved_count} unresolved, {no_id_count} without identifier (Total: {len(entries)}).")

    return 0 if mismatch_count == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
