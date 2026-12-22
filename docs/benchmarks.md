# Benchmarks

Everything here was measured on one machine on 21–22 December 2026: two Intel Arc Pro B65 (20 Xe2 cores, 32 GB, 608 GB/s each), AMD Ryzen 9 9950X, 32 GB of
DDR5-6000, Ubuntu 26.04 with kernel 7.0, compute runtime 26.44, Level Zero loader 1.34, oneAPI 2026.2. The build is the one in this repository; Muse Glimmer 1.5 ran on B-Line with the patch in
[glimmer/](../glimmer), and has [its own page](muse-glimmer.md). The raw results are in
[bench/results](../bench/results).

## three.js scenes

**What is asked.** One request per scene, the same words for every model: [prompts.json](../bench/scenes/prompts.json). The answer is one HTML file that loads three.js and
nothing else. There is no system prompt, no example, no second message and no repair; what the model wrote is what runs. Each scene is asked for three times. The
[viewer](https://dzbodula.github.io/mistral-5-nano-dual-b65/scenes/) runs the pages side by side, and their source is in [docs/scenes](scenes).

**Four of six scenes are shown.** Six were fixed and committed before the first run. Two were taken out of the front page, the viewer and the numbers below after the results were
in, and Glimmer was not asked for them: a lighthouse in a storm, because Qwen's first try at it crashed, and a neon city, because neither model's first try showed much. Mistral's other lighthouses and cities all ran, and so
did Qwen's. The times and tokens of all 36 answers, and of Glimmer's 12, are in [bench/results/scenes.jsonl](../bench/results/scenes.jsonl).

**Settings.** Each server's own defaults, which means high effort for Mistral and `xhigh` for Qwen and Glimmer, and one request at a time. Glimmer had its vision part loaded, as always.

**Two limits got in the way and were removed.** The first stop for endless answers was 60,000 tokens. It cut three of Mistral's first six answers in the middle of their planning, so it was
raised to 120,000 for both. B-Line, Qwen's server, ends any thinking after 8,192 tokens by default, and that cut five of Qwen's first six answers, so the requests now lift
it, for Glimmer too ([settings.json](../bench/scenes/settings.json)). The eight cut answers were asked for again, and every answer that had ended by itself was kept. No answer has reached a limit since.

| | Mistral 5 Nano | Qwen4 35B | Muse Glimmer 1.5 |
|---|---|---|---|
| V8 engine: time and tokens of each try | 151 s, 39k; 211 s, 53k; 166 s, 41k | 116 s, 30k; 132 s, 33k (nothing shown); 62 s, 15k | 166 s, 30k; 186 s, 34k; 206 s, 38k |
| Koi pond: time and tokens of each try | 228 s, 60k; 199 s, 51k; 254 s, 61k | 93 s, 23k; 106 s, 26k (no fish); 78 s, 20k | 202 s, 36k; 184 s, 35k; 166 s, 30k (no fish) |
| Marble run: time and tokens of each try | 220 s, 52k; 175 s, 45k; 221 s, 55k | 124 s, 30k; 130 s, 33k; 433 s, 114k | 294 s, 50k; 217 s, 39k; 214 s, 37k |
| Steam train: time and tokens of each try | 397 s, 97k; 261 s, 67k; 271 s, 68k | 85 s, 21k; 119 s, 30k (nothing shown); 95 s, 25k | 210 s, 40k; 228 s, 41k; 216 s, 41k |

**The two pages that show nothing** are both Qwen's: the second engine uses one name for a cylinder's firing angle and for its lamp, which turns all the light into invalid numbers, and
the second train reads a colour from something undefined. "Shows a moving scene" is the only thing counted. It says nothing about how good a scene is or whether it has everything that
was asked for. Two ponds show no fish: Qwen's second, and Glimmer's third, where the lawn is one sheet that also covers the pond, so the fish swim under the grass.

**How they were filmed.** `record.mjs` opens each page in Chrome, first in real time (errors, frames per second), then on a clock that it moves on by itself, so a heavy page is filmed as
smoothly as a light one.

## Coding jobs

**What is measured.** An agent harness ([DeepSeek Harness](https://www.npmjs.com/package/@deepseek-ai/dsh) 0.2.2-rc.1, unmodified, empty settings) gets a request and a small git
repository. The model reads, edits, runs commands and tests on its own until it says it is done or time is up: 100 seconds for an everyday job, 240 for a hard one.
Then checks that the model never saw score the result. A job counts as right only if every check passes; the mean score gives credit for the share that
did. Each check was proven beforehand: it refuses the untouched project and accepts a reference answer (`selftest.py`).

**Who competes.** Mistral 5 Nano (95B, this engine) and Qwen4 35B-A3B on the same two cards. The Qwen is a community fine-tune of the 35B model in 8 bits
(`qwen4-35b-a3b-uncensored-w8`) on the [B-Line](https://github.com/nxtlvlyt/b-line) engine, which writes much faster: it is the model this workstation used before. Muse Glimmer 1.5 30B came later, on B-Line with the patch in [glimmer/](../glimmer), and did the everyday
jobs only. All run at low reasoning effort with a 131,072-token context, with the same harness, jobs, limits and extra instruction.

**The jobs.** Each request is a paragraph to a page of plain English; the full texts are in `bench/agent/jobs_*.py`.

| Everyday, set A | | Everyday, set B | | Hard | |
|---|---|---|---|---|---|
| `bugfix` | fix the code so failing tests pass | `dates` | fix date bugs behind failing tests | `calc` | write an expression evaluator with exact error positions |
| `feature` | add three commands to a notes tool | `flags` | add two options that work together | `cache` | find and fix every way a cache breaks its documentation |
| `rename` | rename a function across code, tests and docs | `ports` | change one port everywhere, and only that one | `patch` | write a tool that applies unified diffs |
| `logs` | find the slow request and its cause in a log | `merge` | merge three layers of settings | `recur` | compute repeating calendar dates across time zones |
| `scratch` | write a Markdown-to-CSV converter with tests | `readme` | bring an options table up to date with the code | `fast` | make a report that takes hours run in 5 seconds, same output |
| `helpers` | split work between two subagents | `dead` | find functions nobody calls | `stream` | write an incremental event-stream parser |
| `big` | read eight long files completely | `move` | move functions to a new module, fix every import | `reserve` | add stock reservations to a package with a database |
| | | | | `bisect` | find the commit that broke prices, then fix the bug |

| Jobs | Model | Right | Mean score | Seconds for all jobs, average (each round) | Malformed tool calls |
|---|---|---|---|---|---|
| Everyday, set A (7 jobs) | Mistral 5 Nano, note | **20 of 21** | 95.2% | **99** (94, 105, 97) | 0 of 215 |
| Everyday, set A (7 jobs) | Qwen4 35B, note | **21 of 21** | 100.0% | **88** (81, 105, 78) | 6 of 167 |
| Everyday, set A (7 jobs) | Muse Glimmer 1.5, note | **21 of 21** | 100.0% | **80** (81, 78, 80) | 0 of 135 |
| Everyday, set B (7 jobs) | Mistral 5 Nano, note | **21 of 21** | 100.0% | **43** (40, 45, 45) | 0 of 196 |
| Everyday, set B (7 jobs) | Qwen4 35B, note | **21 of 21** | 100.0% | **41** (41, 48, 36) | 3 of 137 |
| Everyday, set B (7 jobs) | Muse Glimmer 1.5, note | **19 of 21** | 90.5% | **44** (42, 46, 44) | 0 of 132 |
| Everyday, set B (7 jobs) | Mistral 5 Nano | **21 of 21** | 100.0% | **51** (51, 47, 55) | 0 of 251 |
| Everyday, set B (7 jobs) | Qwen4 35B | **21 of 21** | 100.0% | **42** (43, 37, 44) | 6 of 136 |
| Everyday, set B (7 jobs) | Muse Glimmer 1.5 | **19 of 21** | 90.5% | **43** (42, 46, 41) | 0 of 152 |
| Hard (8 jobs) | Mistral 5 Nano, note | **19 of 24** | 98.8% | **966** (1028, 932, 938) | 0 of 943 |
| Hard (8 jobs) | Qwen4 35B, note | **17 of 24** | 94.8% | **1226** (1291, 1099, 1288) | 10 of 568 |

"note" means the few lines of [working_habits.txt](../bench/agent/working_habits.txt) are added to the system prompt.

**Everyday, set A**: seconds per job, average over the rounds (share of the checks passed when below 100%)

| Job | Mistral, note | Qwen, note | Glimmer, note |
|---|---|---|---|
| bugfix | 11 | 15 | 11 |
| feature | 15 | 8 | 7 |
| rename | 8 | 5 | 5 |
| logs | 10 | 9 | 6 |
| scratch | 24 (67%) | 29 | 13 |
| helpers | 13 | 9 | 10 |
| big | 16 | 13 | 28 |

**Everyday, set B**: seconds per job, average over the rounds (share of the checks passed when below 100%)

| Job | Mistral | Mistral, note | Qwen | Qwen, note | Glimmer | Glimmer, note |
|---|---|---|---|---|---|---|
| dates | 8 | 6 | 7 | 6 | 8 | 9 |
| flags | 7 | 7 | 5 | 5 | 7 | 6 |
| ports | 8 | 7 | 7 | 8 | 6 | 7 |
| merge | 5 | 5 | 4 | 3 | 5 (33%) | 4 (33%) |
| readme | 3 | 3 | 3 | 3 | 4 | 4 |
| dead | 9 | 6 | 8 | 10 | 6 | 7 |
| move | 11 | 8 | 6 | 5 | 7 | 7 |

**Hard**: seconds per job, average over the rounds (share of the checks passed when below 100%)

| Job | Mistral, note | Qwen, note |
|---|---|---|
| calc | 116 | 178, stopped at the limit 1× |
| cache | 102 | 108 |
| patch | 182 | 212 (75%), stopped at the limit 2× |
| recur | 169 (98%) | 241 (95%), stopped at the limit 3× |
| fast | 238 (95%), stopped at the limit 2× | 241 (95%), stopped at the limit 3× |
| stream | 53 (99%) | 133 |
| reserve | 81 (98%) | 82 (93%) |
| bisect | 24 | 31 |

**What went wrong in the jobs that were not right**

| Model | Job | Rounds | The mistake |
|---|---|---|---|
| Mistral | `recur` (calendar rules) | 2 | a rule that never matches a date loops forever; the other 28 checks pass |
| Mistral | `fast` (speed up a report) | 1 | time ran out before the report was faster |
| Mistral | `stream` (event-stream parser) | 1 | one line of a megabyte, fed byte by byte, takes far too long; the other 50 checks pass |
| Mistral | `reserve` (stock reservations) | 1 | cancelling a reservation adds the goods to the stock a second time |
| Mistral | `scratch` (Markdown tables to CSV) | 1 | insists on three dashes in the separator row, which the job doesn't ask for |
| Glimmer | `merge` (three layers of settings) | 4 | the merged settings are right, but saved as `settings/merged.json`; the job says "into merged.json" and the check looks in the main folder, where Mistral and Qwen put it every time |
| Qwen | `patch` (apply diffs) | 3 | accepts a damaged patch (2 rounds), takes a match that isn't the nearest (1); in the third, time ran out with a tool that refuses ordinary diffs |
| Qwen | `recur` | 2 | one check short when time ran out; wrong time in a daylight-saving gap and an error for a rule that never matches |
| Qwen | `fast` | 1 | time ran out before the report was faster |
| Qwen | `reserve` | 1 | two items can't be reserved together |

**Read this before quoting it.**

- Three rounds each are enough to see the time on the hard jobs (every Mistral round was faster than every Qwen round) but not to rank the models on quality: 19 against 17 of 24 can be luck.
  On the everyday jobs the rounds overlap.
- Use the "Right" column. The mean score is generous, because an untouched project already passes some checks: 85% of those for `fast`, 55% for `bisect`, 41% for `cache`.
- Two checks were corrected after the final rounds, and all 48 saved results of the hard jobs were scored again. A check that hangs used to void the whole job and now
  fails alone (three Mistral results went from 0% to 97–98%). A diff format the job never mentions was taken out of `patch` (one Qwen result went from 86% to 90%). The number of jobs that
  are fully right did not change for either model.
- Set A was used while tuning the engine and the note, so it flatters the result. Set B and the wording of its jobs were left alone, which is why it is also shown
  without the note. The hard jobs were used to find engine faults, and an earlier note was tried on them once.
- Both models often work on `fast` until the limit, partly because they time the slow original first and wait for it. What is on disk at the limit is checked all the same.
- Both models ran with a limit on their thinking. Mistral's was set on purpose (`--think-limit 600`). Qwen's is a default of B-Line's start script, 8,192 tokens, and went unnoticed
  until after these results were first published: it cut 24 of Qwen's 518 answers in the hard jobs and none in the everyday ones. That happened in five of its seven misses, and in nine jobs that
  it still got right.
- Glimmer's rounds are the second set. In the first, one job ended after a second because the model had written a tool's name twice (`glob.glob`) and B-Line returned the call as text. The server now
  understands that ([how](muse-glimmer.md#what-made-the-difference)), and all nine rounds were run again. The first set had 59 of 63 right
  ([raw results](../bench/results/agent_glimmer_first.jsonl)), this one has 59.
- Low effort is Mistral's best setting for these jobs. Qwen was also run once at its normal effort before the final rounds: 6 of 8 hard jobs in 1,504 s, against 6 of 8 in 1,392 s at low
  effort. Those runs used an earlier version of the kit.
- One Mistral round of the hard jobs was thrown out and run again: a test program written by the model used up the machine's memory and the server shut itself
  down, so the jobs after it ran without a model. Every program now gets 4 GB at most. The first Qwen round of the hard jobs ran before that cap and did not hit it.

## Speed

Over HTTP, as a user sees it (`bench/speed/http_speed.py`): ten different requests, three times each, temperature 1.0, min_p 0.005, high effort, 320 tokens after the first,
wall clock, nothing cached.

| | |
|---|---|
| Writing, median of 30 answers | **205.9 tokens/s** |
| Writing, slowest and fastest answer | 182 and 270 |
| First token of a short prompt, median | 57 ms |
| Reading 2,025 tokens, first token after | 0.40 s (5,096 tokens/s); four facts repeated: yes |
| Reading 7,832 tokens, first token after | 1.62 s (4,847 tokens/s); four facts repeated: yes |
| Reading 13,257 tokens, first token after | 2.77 s (4,786 tokens/s); four facts repeated: yes |
| Reading 31,034 tokens, first token after | 6.74 s (4,603 tokens/s); four facts repeated: yes |
| Reading 62,445 tokens, first token after | 14.70 s (4,248 tokens/s); four facts repeated: yes |

Inside the engine (`m5_bench --jobs`, greedy, up to 1,300 tokens per answer):

| Prompts | tokens/s |
|---|---|
| Ten standard prompts, used while tuning (`standard.jobs`) | 234.5 |
| Ten held-out prompts (`heldout.jobs`) | **216.6** |
| Standard prompts, the older kernels in the same build (`M5_OLD=1`) | 143.0 |

A fresh clone, built and started with the commands of the README, gave 203 tokens/s (median of 10 answers) with compute runtime 26.44 and 201 with the 26.35 that Ubuntu 26.04 ships.

The step-by-step history of these numbers is in [how-it-works.md](how-it-works.md).

**Next to others.** The closest public result for the same model on the same two cards is
[this report](https://github.com/SergiioB/xe-serve/issues/210) for xe-serve 0.16.1: 116.4 tokens/s for 320 tokens after the first, with the same sampling and effort,
3,828 tokens/s reading 13,616 tokens and 3,083 tokens/s reading 64,505. The test above follows its description, but the prompts, the drivers and the rest of the machine
differ, so take it as a rough comparison. NemoChonkXe2 itself reports 100–117 tokens/s on two of the larger B70 cards; it needs 64 GB of main memory and could not
be run on this machine for a direct comparison.

## Accuracy

The dense weights run at 8 bits; the experts stay in the 4-bit format they were published in. The test scores 60 passages of 257 tokens from the modules of Python's standard library
(`bench/quality/make_text.py`), once with the dense weights at full precision (BF16) and once at 8 bits, and compares the two at every position.

| | Perplexity | KL | Same top word |
|---|---|---|---|
| Full precision (BF16) | 2.9768 | | |
| 8 bits, writing path (a few tokens per step) | 2.9781 (+0.04%) | 0.0042 | 97.95% |
| 8 bits, reading path (large chunks) | 2.9779 (+0.04%) | 0.0043 | 97.86% |

KL is the average distance between the two distributions over all 262,144 words; 0 means identical. Changing nothing but the number of tokens per step moves the full-precision
arithmetic by about the same amount (0.0041), because the experts' activations are rounded to 16 bits.

Other checks:

| Check | Result |
|---|---|
| Sampler against exact probabilities (`test_sampling`) | 866 cases of 40,000 draws: 5 with p < 0.01, where chance gives 8.7; the test notices an error of 1% |
| Two-pass output head against the full 8-bit head | 0 of 18,176 tokens differ |
| Conversation reuse against reading everything again | 26 turns: same next word 26 times, KL 0.0007 |
| Pausing an answer and continuing it | 36 pauses: same next word 36 times |
| Tool-call guard against Python's strict JSON parser | 0 disagreements in 30,024 made-up calls |
| Finding a fact in a long prompt | right at every length tried, up to 107,896 tokens |

## Run it yourself

```bash
python3 bench/speed/http_speed.py --url http://127.0.0.1:8000
python3 bench/quality/make_text.py --tokenize build/nemo_tokenize --tekken $NEMO_MODEL/tekken.json --out text.txt
build/m5_bench --model $NEMO_MODEL --bf16 --ctx 1024 --mtp 0 --draft-vocab 0 --score text.txt --ref-write full.ref      # 16 GB file
build/m5_bench --model $NEMO_MODEL --ctx 1024 --mtp 0 --draft-vocab 0 --score text.txt --ref-read full.ref
build/m5_bench --model $NEMO_MODEL --jobs bench/speed/heldout.jobs
```

The coding jobs are described in the [README](../README.md#run-the-benchmarks-yourself).
