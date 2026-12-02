"""Build glove/intent/data/words.tsv.gz from the wordfreq package (dev dependency only).

Keeps the most frequent English words made only of a-z, with their frequency.
wordfreq's data is CC BY-SA 4.0 (see NOTICE). Run: uv run python scripts/build_wordlist.py
"""

import gzip
import re
import sys
from pathlib import Path

from wordfreq import top_n_list, word_frequency

N = int(sys.argv[1]) if len(sys.argv) > 1 else 30000
OUT = Path(__file__).resolve().parents[1] / "glove" / "intent" / "data" / "words.tsv.gz"

words = [w for w in top_n_list("en", N * 2) if re.fullmatch(r"[a-z]+", w)][:N]
with gzip.open(OUT, "wt", encoding="utf-8") as f:
    for w in words:
        f.write(f"{w}\t{word_frequency(w, 'en'):.3e}\n")
print(f"wrote {len(words)} words to {OUT} ({OUT.stat().st_size // 1024} KB)")
