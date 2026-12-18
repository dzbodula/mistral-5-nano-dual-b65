#!/usr/bin/env python3
"""Tokenizer parity: compare nemo_tokenize against mistral-common's Tekkenizer.

Runs inside a throwaway python container (see scripts/tokenizer_parity.sh):
  python3 tokenizer_parity.py <tekken.json> <corpus.json> <ours.json>
corpus.json: JSON list of strings. ours.json: JSON list of id lists from
`nemo_tokenize --json-in corpus.json`.
"""
import json
import sys

from mistral_common.tokens.tokenizers.tekken import Tekkenizer


def main() -> int:
    tekken_path, corpus_path, ours_path = sys.argv[1:4]
    tok = Tekkenizer.from_file(tekken_path)
    corpus = json.load(open(corpus_path, encoding="utf-8"))
    ours = json.load(open(ours_path))
    assert len(corpus) == len(ours), "length mismatch"
    bad = 0
    total = 0
    for text, mine in zip(corpus, ours):
        ref = tok.encode(text, bos=False, eos=False)
        total += len(ref)
        if ref != mine:
            bad += 1
            if bad <= 10:
                k = next((i for i, (a, b) in enumerate(zip(ref, mine)) if a != b), min(len(ref), len(mine)))
                print(f"MISMATCH on {text[:60]!r}: first diff at {k}: ref {ref[k:k+6]} ours {mine[k:k+6]}")
                print("   ref pieces :", [tok.id_to_byte_piece(i) for i in ref[max(0,k-2):k+4]])
                print("   ours pieces:", [tok.id_to_byte_piece(i) for i in mine[max(0,k-2):k+4]])
    print(f"{len(corpus) - bad}/{len(corpus)} strings identical ({total} reference tokens)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
