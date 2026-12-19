"""Fetch plain-text Arabic articles from the official Wikipedia API."""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://ar.wikipedia.org/w/api.php"
UA = "NovaCore-LearningProject/0.1 (personal educational use)"
TITLES = [
    "القاهرة", "مصر", "اللغة العربية", "الرياضيات", "الفيزياء",
    "الكيمياء", "الأحياء", "التاريخ", "الفلسفة", "علم النفس",
    "الحاسوب", "البرمجة", "الذكاء الاصطناعي", "الإنترنت", "كرة القدم",
    "الشمس", "القمر", "الطب", "الموسيقى", "الجغرافيا",
]


def fetch(batch):
    q = {
        "action": "query", "format": "json", "prop": "extracts",
        "explaintext": "1", "redirects": "1", "exlimit": "20",
        "titles": "|".join(batch),
    }
    url = API + "?" + urllib.parse.urlencode(q)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.loads(r.read().decode("utf-8"))
            pages = data.get("query", {}).get("pages", {})
            return [p.get("extract", "") for p in pages.values() if p.get("extract")]
        except Exception as exc:
            print(f"  retry {attempt + 1}/3: {exc}")
            time.sleep(3)
    return []


def main():
    chunks = []
    for i in range(0, len(TITLES), 10):
        batch = TITLES[i:i + 10]
        got = fetch(batch)
        chunks.extend(got)
        print(f"batch {i // 10 + 1}: {len(got)} articles")
    text = "\n\n".join(chunks)
    out = Path("data/raw/arabic.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    nb = len(text.encode("utf-8"))
    print(f"arabic     : {out}  {nb:,} bytes  ({len(chunks)} articles)")
    print("OK" if nb > 20000 else "TOO SMALL - check connection")


if __name__ == "__main__":
    main()
