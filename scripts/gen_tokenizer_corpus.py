#!/usr/bin/env python3
"""Writes tests/data/tokenizer_corpus.json: hand-picked edge cases + seeded fuzz."""
import json, random, sys

cases = [
    "Hello, world!", " leading space", "trailing space ", "  two leading", "tabs\tand\t\ttabs",
    "line1\nline2\r\nline3\n\n\nline4", "\n", "\r\n\r\n", "   \n   ", "a  b   c    d", "end with spaces   ",
    "CamelCaseIdentifier and ALLCAPS and lowerUPPERlower", "I'm can't won't y'all", "3.14159 1234567 12 123 1234 99999999",
    "2026-12-17T21:43:36Z", "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/main/params.json",
    "def f(x):\n    return x**2 // 3  # comment\n", "int main() { return 0; }\n", "<div class=\"x\">&amp;</div>",
    "!!!??? ... --- ___ *** /// \\\\ |||", "a/b/c/\n/\n//", "Grüße aus Zürich, ça va? Ñandú", "Привет, мир! Как дела?",
    "你好，世界！我们今天学习分词。", "こんにちは世界、カタカナとひらがな", "안녕하세요 세계", "مرحبا بالعالم", "שלום עולם",
    "नमस्ते दुनिया, क्या हाल है?", "สวัสดีชาวโลก", "Γειά σου Κόσμε", "e\u0301 combining acute, n\u0303",
    "emoji 😀👍🏽 👨‍👩‍👧‍👦 🇨🇭", "math ∑∫√∞ ≤≥ ±×÷", "full-width ＡＢＣ１２３", "١٢٣ ٤٥٦ Arabic-Indic digits",
    "Ⅻ roman numeral letters ⅻ", "ǅungla titlecase ǈ", "zero\u200bwidth\u200djoiners", "nbsp\u00a0here and\u2003em space",
    "", " ", "  ", "x", "1", "12345678901234567890",
]
rng = random.Random(42)
blocks = [(0x20, 0x7E), (0xA0, 0x17F), (0x300, 0x36F), (0x370, 0x3FF), (0x400, 0x4FF), (0x590, 0x5FF), (0x600, 0x6FF),
          (0x900, 0x97F), (0xE00, 0xE7F), (0x2000, 0x206F), (0x3040, 0x30FF), (0x4E00, 0x4FFF), (0xAC00, 0xAD00),
          (0x1F300, 0x1F64F), (0xFF00, 0xFFEF)]
ws = [" ", " ", "\n", "\t", "\r\n", "  ", "\u3000"]
for _ in range(400):
    out = []
    for _ in range(rng.randint(1, 40)):
        r = rng.random()
        if r < 0.15:
            out.append(rng.choice(ws))
        elif r < 0.25:
            out.append(str(rng.randint(0, 10**rng.randint(1, 9))))
        else:
            a, b = rng.choice(blocks)
            out.append("".join(chr(rng.randint(a, b)) for _ in range(rng.randint(1, 8))))
    s = "".join(out)
    s = s.encode("utf-8", "ignore").decode("utf-8", "ignore")
    cases.append(s)
cases = [c for c in cases if not any(0xD800 <= ord(ch) <= 0xDFFF for ch in c)]
if len(sys.argv) > 1:
    cases.append(open(sys.argv[1], encoding="utf-8").read())
json.dump(cases, open("tests/data/tokenizer_corpus.json", "w", encoding="utf-8"), ensure_ascii=False)
print(len(cases), "strings")
