# Mistral 5 Nano at 200+ tokens/s on two Intel Arc Pro B65s

> [!IMPORTANT]
> ## Vibe coded
> The changes in this copy were written by AI coding agents, mostly Claude, and steered by a person. The speeds and results were measured on real hardware, and the raw numbers are in [bench/results](bench/results). Treat the code as unreviewed: expect rough edges, and check it yourself before you rely on it.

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

## Same prompt, three models

Mistral 5 Nano, Qwen4 35B and Muse Glimmer 1.5, on the same two cards, each asked once for the same [three.js](https://threejs.org) scenes: one request, one HTML file, no
repairs. These are the **first tries** (an answer that a token limit had cut short was asked for again). Click one to run it.

| Mistral 5 Nano 95B, this engine | Qwen4 35B | [Muse Glimmer 1.5 30B](docs/muse-glimmer.md) |
|---|---|---|
| <a href="https://dzbodula.github.io/mistral-5-nano-dual-b65/scenes/#v8/1"><img src="docs/img/scenes/v8-mistral-1.webp" width="270" alt="V8 engine by Mistral 5 Nano, first try"></a><br>V8 engine, 151 s | <a href="https://dzbodula.github.io/mistral-5-nano-dual-b65/scenes/#v8/1"><img src="docs/img/scenes/v8-qwen-1.webp" width="270" alt="V8 engine by Qwen4 35B, first try"></a><br>V8 engine, 116 s | <a href="https://dzbodula.github.io/mistral-5-nano-dual-b65/scenes/#v8/1"><img src="docs/img/scenes/v8-glimmer-1.webp" width="270" alt="V8 engine by Muse Glimmer 1.5, first try"></a><br>V8 engine, 166 s |
| <a href="https://dzbodula.github.io/mistral-5-nano-dual-b65/scenes/#koi/1"><img src="docs/img/scenes/koi-mistral-1.webp" width="270" alt="Koi pond by Mistral 5 Nano, first try"></a><br>Koi pond, 228 s | <a href="https://dzbodula.github.io/mistral-5-nano-dual-b65/scenes/#koi/1"><img src="docs/img/scenes/koi-qwen-1.webp" width="270" alt="Koi pond by Qwen4 35B, first try"></a><br>Koi pond, 93 s | <a href="https://dzbodula.github.io/mistral-5-nano-dual-b65/scenes/#koi/1"><img src="docs/img/scenes/koi-glimmer-1.webp" width="270" alt="Koi pond by Muse Glimmer 1.5, first try"></a><br>Koi pond, 202 s |
| <a href="https://dzbodula.github.io/mistral-5-nano-dual-b65/scenes/#marble/1"><img src="docs/img/scenes/marble-mistral-1.webp" width="270" alt="Marble run by Mistral 5 Nano, first try"></a><br>Marble run, 220 s | <a href="https://dzbodula.github.io/mistral-5-nano-dual-b65/scenes/#marble/1"><img src="docs/img/scenes/marble-qwen-1.webp" width="270" alt="Marble run by Qwen4 35B, first try"></a><br>Marble run, 124 s | <a href="https://dzbodula.github.io/mistral-5-nano-dual-b65/scenes/#marble/1"><img src="docs/img/scenes/marble-glimmer-1.webp" width="270" alt="Marble run by Muse Glimmer 1.5, first try"></a><br>Marble run, 294 s |
| <a href="https://dzbodula.github.io/mistral-5-nano-dual-b65/scenes/#train/1"><img src="docs/img/scenes/train-mistral-1.webp" width="270" alt="Steam train by Mistral 5 Nano, first try"></a><br>Steam train, 397 s | <a href="https://dzbodula.github.io/mistral-5-nano-dual-b65/scenes/#train/1"><img src="docs/img/scenes/train-qwen-1.webp" width="270" alt="Steam train by Qwen4 35B, first try"></a><br>Steam train, 85 s | <a href="https://dzbodula.github.io/mistral-5-nano-dual-b65/scenes/#train/1"><img src="docs/img/scenes/train-glimmer-1.webp" width="270" alt="Steam train by Muse Glimmer 1.5, first try"></a><br>Steam train, 210 s |

[**All three tries of every scene, running side by side**](https://dzbodula.github.io/mistral-5-nano-dual-b65/scenes/)

| Over three tries of these four scenes | Mistral 5 Nano 95B, this engine | Qwen4 35B | Muse Glimmer 1.5 30B |
|---|---|---|---|
| Pages that show a moving scene | **12 of 12** | 10 of 12 | **12 of 12** |
| Average time for a page | 230 s | **131 s** | 207 s |
| Tokens for a page, thinking included | 57,400 | 33,400 | 37,500 |
| Writing speed | 250 tokens/s | 255 tokens/s | 181 tokens/s |

Mistral and Qwen write equally fast here, and Glimmer is slower but needs a third fewer tokens than Mistral, so it is done a little sooner. Qwen is the quickest, but two of its pages show nothing.
"Moving" is all that is counted: one koi pond by Qwen and one by Glimmer show no fish. Which look best is yours to judge: [how it was done](docs/benchmarks.md#threejs-scenes).

## Work that can be checked

Looks can't be marked right or wrong, so a second benchmark hands 22 coding jobs to a stock agent harness and lets it work until it says it is done: fix a bug, find
the cause in a log, write a patch tool, speed up a slow report without changing its output. Hidden checks then decide.

At low effort, the quick setting, Mistral gets 19 of the 24 hard ones right in 16 minutes a round and Qwen 17 in 20 minutes, which is too close to call one the better
coder. On the everyday ones, which Muse Glimmer 1.5 did too, all three
take about the same time. Qwen gets 63 of 63 right, Mistral 62 and Glimmer 59: its misses are all the same job, where it merges the files correctly but saves the result in another folder than the check expects.
Mistral and Glimmer never sent a malformed tool call (0 of 1,605 and 0 of 419); Qwen did in 25 of 1,008.

Every job, round and caveat: [docs/benchmarks.md](docs/benchmarks.md#coding-jobs).

## Muse Glimmer 1.5 on the same cards

[Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) is a 30-billion-parameter model that also sees images. It runs on [B-Line](https://github.com/nxtlvlyt/b-line), another engine, with a
patch, a small library and a start script from [glimmer/](glimmer):

| Two Arc Pro B65, vision loaded | B-Line 1.4.5 | with the patch |
|---|---|---|
| Writing, median of 30 answers | 129.5 tokens/s | **159.2 tokens/s** |
| Error of the image encoder | 0.62–1.80 % | **0.31–0.96 %** |

Part of the gain should interest anyone who runs one model over two Arc cards: the driver stops compressing card memory as soon as a program sees both, which makes reading weights 7 to 27 % slower
on these. [What was found, how to undo it, and when that is safe](docs/muse-glimmer.md).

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
- [Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) is by Meta Superintelligence Labs; B-Line runs it, and [glimmer/](glimmer) is a patch for B-Line.
- The changes were written with AI coding assistants: mostly Claude Code, and an early version of the two-card mode with Google Antigravity.

Apache License 2.0: [LICENSE](LICENSE), [NOTICE](NOTICE). Not affiliated with Mistral AI, Meta or Intel. Model weights are not included.
