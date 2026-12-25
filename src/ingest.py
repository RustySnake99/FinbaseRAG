import json
import re
from pathlib import Path
import pymupdf

MAX_CHARS = 1500
ROOT = Path(__file__).resolve().parent.parent

RUPEE_RE = re.compile(r"(?<![A-Za-z0-9])[I\u25a0](?=\d)")
SECTION_RE = re.compile(r"^Section (\d+(?:\.\d+)?):\s*(.+)$")
SUBSECTION_RE = re.compile(r"^(\d{1,2}\.\d{1,2})\s+([A-Z].+)$")
FAQ_RE = re.compile(r"^Q(\d{3}):\s*(.+)$")

def read_lines(path):
    """Yields (page_number, line) while skipping table-of-contents and blank lines"""
    with pymupdf.open(path) as pdf:
        for n, p in enumerate(pdf, start=1):
            for line in p.get_text(sort=True).splitlines():
                line = " ".join(RUPEE_RE.sub("\u20b9", line).split())
                if line and "](#" not in line and line != "Table of Contents":
                    yield n, line
def split_blocks(path):
    """Group lines under section, subsection or FAQ headings"""
    block = {"section": "Cover", "page": 1, "lines": []}
    parent = "Cover"

    for page, line in read_lines(path):
        section, sub_section, faq = SECTION_RE.match(line), SUBSECTION_RE.match(line), FAQ_RE.match(line)
        if not (section or sub_section or faq):
            block["lines"].append(line)
            continue
        yield block
        if section:
            parent = f"Section {section[1]}: {section[2]}"
            name = parent
        elif sub_section:
            name = f"{parent} > {sub_section[1]} {sub_section[2]}"
        else:
            name = f"{parent} > Q{faq[1]}"
        block = {"section": name, "page": page, "lines": [line]}
    yield block
def clean_faq(lines):
    """Drop case numbers and repetitive templates from FAQ; while keeping only questions and answers"""
    text = re.split(r"\[Reference", " ".join(lines))[0]
    text = re.sub(r"^Q\d{3}:\s*", "Q: ", text)
    return re.sub(r"\s*\([^()]*?(case|query|inquiry) \d+\)", "\nA:", text).strip()
def is_filler(section):
    """Template sections repeat their numbers at the end of the title"""
    match = re.match(r"Section (\d+): .* (\d+)$", section.split(" > ")[0])
    return bool(match) and match[1] == match[2]
def split_oversized_text(txt):
    part = ""
    for i in txt.split("\n"):
        if part and len(part) + len(i) > MAX_CHARS:
            yield part.strip()
            part = ""
        part += f"{i}\n"
    if part.strip():
        yield part.strip()
def chunkify_document(path):
    chunks, seen, filler_kept = [], set(), None
    title = next(line for _, line in read_lines(path))

    for block in split_blocks(path):
        section = block["section"]
        is_faq = bool(re.search(r" > Q\d{3}$", section))
        if is_filler(section):
            top = section.split(" > ")[0]
            filler_kept = filler_kept or top
            if top != filler_kept:
                continue
        text = clean_faq(block["lines"]) if is_faq else "\n".join(block["lines"])
        key = " ".join(text.lower().split())

        if key in seen or (not is_faq and len(block["lines"]) < 2):
            continue
        seen.add(key)
        for i in split_oversized_text(text):
            chunks.append({"document": title, "file": path.name, "section": section, "page": block["page"], "text": f"{title} | {section}\n{i}"})
    return chunks

if __name__ == "__main__":
    chunks = []
    for n, i in enumerate(sorted((ROOT / "data").glob("*.pdf")), start=1):
        found = chunkify_document(i)
        print(f"{n}.\t{i.name} [{len(found)} Chunks]")
        chunks.extend(found)
    if not chunks:
        raise SystemExit("No PDFs found in 'data/' directory....")
    for n, chunk in enumerate(chunks):
        chunk["id"] = f"C{n:04d}"

    result = ROOT / "chunks.json"
    result.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(chunks)} chunks to '{result.name}'!")