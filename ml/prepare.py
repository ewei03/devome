"""Step 1: build the training data.

Downloads:
  - OpenBible.info topic scores (crowd votes linking topics to passages, CC BY 4.0)
  - The World English Bible, verse per line, from eBible.org (public domain)

Writes (to ml/data/):
  - pairs_train.jsonl  {"topic", "passage", "score"}  topic phrase -> passage text it was voted for
  - eval.json          held-out topics, the passage corpus, and which passages each topic was voted for
  - bible_index.json   every passage OpenBible links to anything, across the whole Bible (what the app searches)

Run:  ml\\.venv\\Scripts\\python ml\\prepare.py
"""

import io
import json
import random
import re
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

OPENBIBLE_URL = "https://a.openbible.info/data/topic-scores.zip"
WEB_URL = "https://ebible.org/Scriptures/eng-web_vpl.zip"
WEB_USFM_URL = "https://ebible.org/Scriptures/eng-web_usfm.zip"  # only used for psalm headings
DATA = Path(__file__).parent / "data"
MAX_VERSES = 12  # longer passages are cut to their first 12 verses (the model reads ~250 words at most)
MAX_INDEX_VERSES = 20  # passages longer than this aren't offered in the app (too long for one devotional)
HOLDOUT_FRACTION = 0.1  # share of topics kept back to test the model on
SEED = 42

# OpenBible (OSIS) book codes -> eBible codes
BOOKS = {
    "Gen": "GEN", "Exod": "EXO", "Lev": "LEV", "Num": "NUM", "Deut": "DEU", "Josh": "JOS", "Judg": "JDG",
    "Ruth": "RUT", "1Sam": "1SA", "2Sam": "2SA", "1Kgs": "1KI", "2Kgs": "2KI", "1Chr": "1CH", "2Chr": "2CH",
    "Ezra": "EZR", "Neh": "NEH", "Esth": "EST", "Job": "JOB", "Ps": "PSA", "Prov": "PRO", "Eccl": "ECC",
    "Song": "SOL", "Isa": "ISA", "Jer": "JER", "Lam": "LAM", "Ezek": "EZE", "Dan": "DAN", "Hos": "HOS",
    "Joel": "JOE", "Amos": "AMO", "Obad": "OBA", "Jonah": "JON", "Mic": "MIC", "Nah": "NAH", "Hab": "HAB",
    "Zeph": "ZEP", "Hag": "HAG", "Zech": "ZEC", "Mal": "MAL", "Matt": "MAT", "Mark": "MAR", "Luke": "LUK",
    "John": "JOH", "Acts": "ACT", "Rom": "ROM", "1Cor": "1CO", "2Cor": "2CO", "Gal": "GAL", "Eph": "EPH",
    "Phil": "PHI", "Col": "COL", "1Thess": "1TH", "2Thess": "2TH", "1Tim": "1TI", "2Tim": "2TI",
    "Titus": "TIT", "Phlm": "PHM", "Heb": "HEB", "Jas": "JAM", "1Pet": "1PE", "2Pet": "2PE", "1John": "1JO",
    "2John": "2JO", "3John": "3JO", "Jude": "JUD", "Rev": "REV",
}
BOOK_NAMES = json.loads((Path(__file__).parent.parent / "data" / "books.json").read_text(encoding="utf-8"))["books"]
OSIS = re.compile(r"^([1-3]?[A-Za-z]+)\.(\d+)\.(\d+)(?:-([1-3]?[A-Za-z]+)\.(\d+)\.(\d+))?$")


def download(url: str) -> zipfile.ZipFile:
    print(f"Downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "DevoMe-training-script"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return zipfile.ZipFile(io.BytesIO(r.read()))


def strip_usfm(text: str) -> str:
    text = re.sub(r"\\f .*?\\f\*|\\x .*?\\x\*", "", text)  # footnotes, cross-references
    text = re.sub(r"\\\+?w ([^|\\]*)(\|[^\\]*)?\\\+?w\*", r"\1", text)  # \w word|strong="..."\w*
    text = re.sub(r"\\\+?[a-z0-9]+\*?", "", text)  # any other marker
    return re.sub(r"\s+", " ", text).strip()


def load_psalm_headings() -> dict[tuple[int, int], str]:
    """Psalm headings from the USFM edition, where they're tagged \\d, keyed by the verse they precede.
    Most are before verse 1 ("A Psalm by David."); Psalm 119 has one per section ("ALEPH", "BETH"...)."""
    z = download(WEB_USFM_URL)
    name = next(n for n in z.namelist() if "PSA" in n and n.endswith(".usfm"))
    headings, chapter, pending = {}, 0, None
    for line in z.read(name).decode("utf-8-sig").splitlines():
        if m := re.match(r"^\\c (\d+)", line):
            chapter, pending = int(m[1]), None
        elif line.startswith("\\d ") and chapter:
            pending = strip_usfm(line[3:])
        elif pending and (m := re.match(r"^\\v (\d+)", line)):
            headings[(chapter, int(m[1]))] = pending
            pending = None
    return headings


def load_bible() -> dict[tuple[str, int, int], str]:
    z = download(WEB_URL)
    name = next(n for n in z.namelist() if n.endswith("_vpl.txt"))
    verses = {}
    for line in z.read(name).decode("utf-8-sig").splitlines():
        m = re.match(r"^(\w+) (\d+):(\d+) (.*)$", line)
        if m:
            verses[(m[1], int(m[2]), int(m[3]))] = m[4].strip()

    # In this edition a psalm's heading is glued onto the verse after it. Headings are not the
    # psalm's words and only add noise for matching, so take them off.
    stripped = 0
    for (chapter, verse), heading in load_psalm_headings().items():
        key = ("PSA", chapter, verse)
        if key in verses and verses[key].startswith(heading):
            verses[key] = verses[key][len(heading):].strip()
            stripped += 1
    print(f"Removed {stripped} psalm headings from the verses they were attached to")
    return verses


def passage_text(verses, book: str, chapter: int, start: int, end_chapter: int, end: int) -> str | None:
    """Joins the verses of a reference, following into the next chapter if needed."""
    out, ch, v = [], chapter, start
    while len(out) < MAX_VERSES and (ch, v) <= (end_chapter, end):
        text = verses.get((book, ch, v))
        if text is None:
            if verses.get((book, ch + 1, 1)) and ch < end_chapter:
                ch, v = ch + 1, 1
                continue
            break
        out.append(text)
        v += 1
    return " ".join(out) if out else None


def main():
    DATA.mkdir(exist_ok=True)
    verses = load_bible()
    print(f"Loaded {len(verses):,} verses of the World English Bible")

    z = download(OPENBIBLE_URL)
    rows = z.read(next(n for n in z.namelist() if n.endswith(".txt"))).decode("utf-8").splitlines()[1:]

    links = []  # (topic, passage_id, text, score)
    passages = {}  # passage_id -> text
    index_refs = {}  # passage_id -> {book, chapter, verseStart, verseEnd}
    skipped = 0
    for row in rows:
        parts = row.split("\t")
        if len(parts) < 3:
            continue
        topic, osis, score = parts[0].strip().lower(), parts[1].strip(), int(parts[2])
        m = OSIS.match(osis)
        if not m or m[1] not in BOOKS or (m[4] and m[4] != m[1]):
            skipped += 1
            continue
        book, ch, vs = BOOKS[m[1]], int(m[2]), int(m[3])
        end_ch, ve = (int(m[5]), int(m[6])) if m[4] else (ch, vs)
        text = passage_text(verses, book, ch, vs, end_ch, ve)
        if not text:
            skipped += 1
            continue
        pid = osis
        passages[pid] = text
        links.append((topic, pid, score))
        if end_ch == ch and ve - vs + 1 <= MAX_INDEX_VERSES:
            index_refs[pid] = {"book": BOOK_NAMES[m[1]], "chapter": ch, "verseStart": vs, "verseEnd": ve}

    print(f"{len(links):,} topic-passage links, {len(passages):,} distinct passages ({skipped} skipped)")

    # Hold back some topics entirely, so the test measures topics the model has never seen.
    topics = sorted({t for t, _, _ in links})
    random.Random(SEED).shuffle(topics)
    holdout = set(topics[: int(len(topics) * HOLDOUT_FRACTION)])

    with open(DATA / "pairs_train.jsonl", "w", encoding="utf-8") as f:
        n = 0
        for topic, pid, score in links:
            if topic not in holdout:
                f.write(json.dumps({"topic": topic, "passage": passages[pid], "score": score}) + "\n")
                n += 1
    print(f"Training pairs: {n:,} from {len(topics) - len(holdout):,} topics")

    relevant = defaultdict(list)
    for topic, pid, _ in links:
        if topic in holdout:
            relevant[topic].append(pid)
    with open(DATA / "eval.json", "w", encoding="utf-8") as f:
        json.dump({"corpus": passages, "relevant": relevant}, f)
    print(f"Test topics: {len(relevant):,} (never seen in training)")

    book_order = {name: i for i, name in enumerate(BOOK_NAMES.values())}
    index = [{"id": pid, **ref, "text": passages[pid]} for pid, ref in index_refs.items()]
    index.sort(key=lambda p: (book_order[p["book"]], p["chapter"], p["verseStart"], p["verseEnd"]))
    with open(DATA / "bible_index.json", "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False)
    print(f"Passages for the app to search: {len(index):,}")


if __name__ == "__main__":
    main()
