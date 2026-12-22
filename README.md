# Mistral 5 Nano at 200+ tokens/s on two Intel Arc Pro B65s

A 95-billion-parameter model, fast enough to work as a coding agent on two 32 GB workstation cards.

This is a modified copy of [NemoChonkXe2](https://github.com/wiesion/NemoChonkXe2), an inference engine for
[NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) on Intel Arc. It adds a mode tuned for two B65 cards
(`--two-cards`) and a benchmark that measures finished work, not only tokens.

| Two Arc Pro B65, one request at a time | |
|---|---|
| Writing, over HTTP with the model card's sampling (temperature 1) | **206 tokens/s** (median of 30 answers) |
| Writing, prompts nothing was tuned on | **217 tokens/s** |
| Reading a prompt of 8,000 tokens | **1.62 s** (4,847 tokens/s) |
| Next step of an agent, conversation kept | 0.04–0.1 s to the first token |
| Accuracy against full precision, public text | perplexity +0.04%, same top word 98% |
| Memory | 27 GB per card, 2.1 GB of main memory |
| Hard coding jobs finished right | **19 of 24** (Qwen4 35B on the same cards: 17 of 24) |

The closest public result for this model on the same two cards is [116 tokens/s](https://github.com/SergiioB/xe-serve/issues/210), with the same sampling and answer length
but other prompts and drivers ([how they compare](docs/benchmarks.md#speed)).

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/ladder-dark.svg"><img src="docs/img/ladder-light.svg" alt="Writing speed after each group of changes"></picture>

## Does it get real work done?

Tokens per second say little about an agent. So the benchmark hands 22 coding jobs to a stock agent harness and lets it work until it says it is done: fix a
bug, add a feature, rename something across a project, find the cause in a log, write a patch tool, speed up a slow report without changing its output.
Hidden checks then decide. They were proven beforehand: each one refuses the untouched project and accepts a known right answer.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/agent-right-dark.svg"><img src="docs/img/agent-right-light.svg" alt="Coding jobs finished right"></picture>

| Average time for all jobs of a set | Mistral 5 Nano 95B, this engine | Qwen4 35B, same cards |
|---|---|---|
| Everyday, set A (7 jobs) | 99 s | 88 s |
| Everyday, set B (7 jobs) | 43 s | 41 s |
| Hard (8 jobs) | 966 s | 1,226 s |

Everyday jobs are a draw, with Qwen slightly quicker. On the hard jobs Mistral needs a fifth less time, and each of its three rounds was faster than each of Qwen's.
It got two more of the 24 right, which is too few to call it the better coder. Qwen's engine writes more tokens per second; Mistral gets there by writing 28% fewer of them and by
never getting a tool call wrong: 0 of 1,605 calls were malformed, against 25 of 1,008.

Every job, round and caveat: [docs/benchmarks.md](docs/benchmarks.md).

## How it works, in short

1. **Every layer runs on both cards.** They add up their halves through small mailboxes in each other's memory, without the driver or the CPU.
2. **Kernels for 20 cores.** The B65 has a big card's memory with fewer cores, so the older kernels waited for memory. The new ones keep loads in
   flight and spend one matrix row per token where the old ones spent sixteen.
3. **More than one token per pass.** The model's own drafting layer guesses up to five words, for as long as it is confident. Text that repeats is copied ahead.
   Every word is still drawn from the full model.
4. **Reading in chunks of 2,048 tokens**, so a layer's experts are fetched once per chunk.
5. **Nothing is read twice.** Conversations stay in memory, and the work goes before side requests such as session titles.
6. **Tool calls always parse.** Words that would break the JSON or name an unknown argument are never offered.

The full story, with what each step was worth and what didn't work: [docs/how-it-works.md](docs/how-it-works.md).

## Quick start

You need two Intel Arc cards with 32 GB (measured on the B65), Linux with the `xe` driver, Intel oneAPI 2026.2 or newer with `ocloc`, 16 GB of free main memory
and the model (63 GB). The driver packages of Ubuntu 26.04 are enough (compute runtime 26.35); the numbers above were measured with 26.44, and a check with both gave the same speed.

```bash
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ~/models/NemoChonk-Nano

source /opt/intel/oneapi/setvars.sh
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release -DNEMO_AOT_DEVICES=bmg-g31
ninja -C build

NEMO_MODEL=~/models/NemoChonk-Nano scripts/start-two-cards.sh --think-limit 600
```

The server speaks the OpenAI API at `http://127.0.0.1:8000/v1`: streaming, tool calls, `reasoning_effort` (low, high, max) and JSON schemas.

| Option | |
|---|---|
| `--two-cards` | the tuned mode; the start script sets it |
| `--think-limit N` | at low effort, end one stretch of thinking after about N tokens (600 in the benchmarks) |
| `--default-effort low` | effort for requests that name none |
| `--copy-min N` | shortest repeat worth copying ahead (3; 0 turns it off) |
| `--chunk N` | prompt tokens per pass (2,048) |

For one card, other Arc cards, images, or many sessions at once, use the engine's original modes: [docs/upstream-readme.md](docs/upstream-readme.md).

## Run the benchmarks yourself

```bash
python3 bench/speed/http_speed.py --url http://127.0.0.1:8000

npm i -g @deepseek-ai/dsh
cd bench/agent
python3 selftest.py          # proves every check, no model needed
python3 run.py --name mistral --url http://127.0.0.1:8000 --model mistral-5-nano --suite hard --note --rounds 3 --out ../results/mine.jsonl
python3 summarize.py ../results/mine.jsonl --jobs
```

`run.py` works with any OpenAI-compatible server. The jobs run commands on your machine as you, with 4 GB of memory per program and no other fence, so use
a machine or an account where that is fine.

## Limits

- One request at a time in this mode. Subagents wait for each other.
- Text only in this mode.
- Tuned for two 32 GB cards with 20 cores; other pairs should run but have not been measured.
- The model is a preview release.

## Credits

- [NemoChonkXe2](https://github.com/wiesion/NemoChonkXe2) by Thomas Wieser is the engine underneath: loader, tokenizer, model math, server and scheduler.
- [Xenithium](https://github.com/Niluthon/Xenithium) by Niluthon, and [B-Line](https://github.com/nxtlvlyt/b-line) by nxtlvltech, are where the mailbox protocol between the cards comes from.
- The changes were written with AI coding assistants: mostly Claude Code, and an early version of the two-card mode with Google Antigravity.

Apache License 2.0: [LICENSE](LICENSE), [NOTICE](NOTICE). Not affiliated with Mistral AI or Intel. Model weights are not included.
