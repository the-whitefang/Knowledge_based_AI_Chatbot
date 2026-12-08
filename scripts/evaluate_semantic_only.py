"""Evaluate semantic-only retrieval and generated answers against the QA workbook.

Run from the project root with chatbot/.venv/bin/python3. This reads the
knowledge base and calls Ollama; it does not create chat conversations.
"""

import argparse
import difflib
import json
import re
import time
from pathlib import Path
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from chatbot.generator import AnswerGenerator
from chatbot.retriever import LocalRetriever


NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
STOPWORDS = set("a an the is are was were be been being in on at to for with by about against "
                "between into through during before after above below from up down of off over under "
                "again further then once here there when where why how all any both each few more "
                "most other some such no nor not only own same so than too very s t can will just "
                "don should now listed as".split())


def read_cases(path):
    with ZipFile(path) as archive:
        strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            strings = ["".join(t.text or "" for t in item.findall(".//m:t", NS))
                       for item in root.findall("m:si", NS)]
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {item.attrib["Id"]: item.attrib["Target"] for item in relationships}
        sheet = workbook.find("m:sheets/m:sheet", NS)
        target = targets[sheet.attrib["{" + NS["r"] + "}id"]]
        sheet_path = target.lstrip("/") if target.startswith("/") else (
            target if target.startswith("xl/") else "xl/" + target)
        root = ET.fromstring(archive.read(sheet_path))
        rows = []
        for row in root.findall(".//m:sheetData/m:row", NS):
            values = {}
            for cell in row.findall("m:c", NS):
                column = re.match(r"[A-Z]+", cell.attrib["r"]).group()
                value = cell.find("m:v", NS)
                inline = cell.find("m:is", NS)
                if cell.attrib.get("t") == "s" and value is not None:
                    values[column] = strings[int(value.text)]
                elif inline is not None:
                    values[column] = "".join(t.text or "" for t in inline.findall(".//m:t", NS))
                else:
                    values[column] = value.text if value is not None else ""
            rows.append(values)
    headers = rows[0]
    return [{headers.get(col, col): value for col, value in row.items()}
            for row in rows[1:] if row.get("A", "").strip()]


def normalized_url(url):
    if not url or not url.strip().lower().startswith("http"):
        return None
    parts = urlsplit(url.strip())
    return (parts.netloc.lower().removeprefix("www."),
            re.sub(r"/+", "/", parts.path).rstrip("/").lower())


def expected_urls(value):
    return {normalized_url(part) for part in re.split(r"[;\n,]+", value or "")
            if normalized_url(part)}


def similarity(expected, actual):
    """Match the existing sn_automate_tests.py scoring convention."""
    a, b = str(expected).strip(), str(actual).strip()
    if not a or not b or a == "N/A" or b == "N/A":
        return 0.0
    if a.lower() == b.lower():
        return 1.0
    words_a = set(re.findall(r"\w+", a.lower())) - STOPWORDS
    words_b = set(re.findall(r"\w+", b.lower())) - STOPWORDS
    if not words_a or not words_b:
        words_a, words_b = set(re.findall(r"\w+", a.lower())), set(re.findall(r"\w+", b.lower()))
    shared = words_a & words_b
    jaccard = len(shared) / len(words_a | words_b) if words_a | words_b else 0.0
    subset = max(len(shared) / len(words_a), len(shared) / len(words_b))
    proper_a = set(re.findall(r"\b[A-Z][a-z0-9]+\b", a))
    proper_b = set(re.findall(r"\b[A-Z][a-z0-9]+\b", b))
    proper = len(proper_a & proper_b) / min(len(proper_a), len(proper_b)) if proper_a and proper_b else 0.0
    fuzzy = difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()
    return min(1.0, max(0.0, max(subset, proper, jaccard) if proper >= 0.8
                         else jaccard * 0.4 + subset * 0.4 + fuzzy * 0.2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", default="Sumasoft_Knowledge_based_AI_Chatbot_Testing_Results.xlsx")
    parser.add_argument("--output", default="reports/semantic_only_qa_results.jsonl")
    parser.add_argument("--model", default="llama3.2:latest")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    cases = read_cases(args.workbook)
    if args.limit:
        cases = cases[:args.limit]
    output = Path(args.output)
    completed = set()
    if output.exists():
        completed = {json.loads(line)["id"] for line in output.read_text().splitlines() if line.strip()}
    retriever = LocalRetriever(device="cpu")
    generator = AnswerGenerator(retriever=retriever, model_name=args.model)
    for index, case in enumerate(cases, 1):
        case_id = case["TC ID"]
        if case_id in completed:
            continue
        question = case.get("User Question / Input", "").strip()
        expected = case.get("Expected Answer / Validation Criteria", "")
        urls = expected_urls(case.get("Expected Reference URL", ""))
        started = time.monotonic()
        record = {"id": case_id, "suite": case.get("Test Suite", ""),
                  "question": question, "expected_answer": expected,
                  "expected_source": case.get("Expected Reference URL", ""),
                  "model": args.model}
        try:
            evidence = retriever.retrieve(question, top_k=3)
            answer = generator.generate(question, evidence)
            citation_urls = [source["preferred_url"] for source in answer.cited_sources]
            score = similarity(expected, re.sub(r"\s*\[\d+\]", "", answer.answer))
            record.update(answer=answer.answer, raw_answer=answer.raw_response,
                          similarity=round(score, 4), answer_pass=score >= 0.4,
                          evidence=[{"rank": item.final_rank, "url": item.preferred_url,
                                     "title": item.page_title, "chunk_id": item.chunk_id,
                                     "distance": item.semantic_distance, "content": item.content}
                                    for item in evidence],
                          citation_urls=citation_urls,
                          expected_url_in_evidence=any(normalized_url(item.preferred_url) in urls for item in evidence) if urls else None,
                          expected_url_cited=any(normalized_url(url) in urls for url in citation_urls) if urls else None,
                          abstained="does not contain sufficient information" in answer.answer.lower())
        except Exception as exc:
            record.update(error=f"{type(exc).__name__}: {exc}")
        record["elapsed_seconds"] = round(time.monotonic() - started, 2)
        with output.open("a") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"{index}/{len(cases)} {case_id} {record.get('answer_pass', 'ERROR')} {record['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
