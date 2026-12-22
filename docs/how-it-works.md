# How it reaches 200+ tokens/s

The model is [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) ("Mistral 5 Nano"): 95 billion
parameters, 6.7 billion of them used per token. The hardware is two Intel Arc Pro B65 cards (20 Xe2 cores, 32 GB and 608 GB/s each).

## The budget

One token reads about 4.6 GB of dense weights (at 8 bits) and 0.94 GB of experts (at the 4 bits they ship in). Two cards read 1,216 GB/s at best, so
**4.5 ms per token is the floor, about 220 tokens/s, if memory ran at its limit all the time and nothing else cost anything.** Real kernels don't get there. So
three things have to happen together:

1. both cards must work on every layer at once, or half the bandwidth is idle;
2. every kernel must run close to memory speed on a card with only 20 cores;
3. one pass over the weights must produce more than one token.

Measured now, on prompts nothing was tuned on: a round takes 8.83 ms (0.79 ms drafting, 8.04 ms checking) and yields 1.92 tokens, which is 217 tokens/s.

## 1. Every layer on both cards

Each matrix is cut in two and each card computes half of every layer. After each half the cards add up their partial results. Going through the driver for
that would cost more than the layer itself, so the cards talk directly: each has a small mailbox in its memory that the other card writes into. Mailbox
words hold a value that no result can have until the data arrives, so a waiting kernel sees the data land without any signal, and the whole pass runs as one
recorded command list without the CPU. The protocol comes from [Xenithium](https://github.com/Niluthon/Xenithium) / [B-Line](https://github.com/nxtlvlyt/b-line).

## 2. Kernels for 20 cores

The B65 has the memory of the larger B70 with fewer cores (20 against 32). Kernels written for the B70 were waiting for memory here, not for math. The same model on the
same two cards, ten mixed prompts, greedy:

| Step | tokens/s |
|---|---|
| Starting point: working split across two cards, draft depth fixed at 3 | 146.9 |
| Dense, expert and recurrent kernels rewritten around load latency | 194.8 |
| 4-bit draft head, two-pass output head | 206.9 |
| Small steps fused | 223.4 |
| Draft depth from the drafter's own confidence | 230.9 |
| Release | 234.5 |

- **Loads in flight.** A thread asks for its next blocks of weights several steps before it needs them, and owns one contiguous slice, so no cache line is
  fetched twice (`gemm_fast_esimd.hpp`).
- **Experts as the other operand.** The 4-bit experts are re-ordered so the systolic unit takes the *weights* as its fixed operand and the *tokens* as the repeat
  count. One token then costs one row, not sixteen (`expert_packed_esimd.hpp`). The weights stay bit-exact.
- **Undo without copies.** The recurrent layers (GDP) carry a state that a rejected draft would spoil. Saving it for every token cost 1.2 MB of writes per
  layer and step. Now each step keeps a short log of what it did and leaves the base state alone; the next step replays only what was accepted (`gdp_fast_esimd.hpp`).
- **Two-pass output head.** The head scores 262,144 words. A 4-bit copy screens them all, then the 8-bit head re-scores every word that came close
  (`lm_fast_esimd.hpp`). Against the full 8-bit head: 0 of 18,176 tokens differ.
- **Fusion.** Normalizing, scaling, quantizing and routing used to be separate launches. They now come out of one pass per vector (`small_fast_esimd.hpp`).

## 3. More than one token per pass

The model ships with a small drafting layer (MTP). It guesses the next words one after another; the full model then checks all guesses in one pass.

- **Depth from confidence.** The drafter continues while its running probability is worth the extra row, up to five words, and drops a weak tail before the
  check. Easy text gets long drafts, hard text gets short ones.
- **Copying ahead.** An agent repeats itself: file names, code it just read, edits of what it just wrote. When the last few tokens have appeared before and the
  drafter agrees with the next one, the engine proposes the words that followed last time, up to 11 of them. On 40 recorded agent steps: 242.9 tokens/s against
  227.9.
- **Still exact sampling.** Every token is drawn from the full model's own distribution and a draft survives only if it *is* that token. Drafting changes the
  speed, never the odds of a word. (Words less than a ten-thousandth as likely as the best one are never drawn; the model card's `min_p` already cuts far above that.)

## 4. Reading long prompts

An agent reads far more than it writes. Reading twelve tokens per pass fetched the same experts over and over: 8,001 tokens took 10.5 s.

| 8,001 tokens | seconds |
|---|---|
| 12 tokens per pass | 10.50 |
| 1,024 per pass: a layer's experts are read once per chunk | 2.00 |
| Attention on the systolic units, 256 registers per thread | 1.81 |
| 2,048 per pass | 1.65 |

One trap: the ahead-of-time compiler ignores the per-kernel request for large registers without a word. Such kernels live in a library of their own, built
in large-register mode (`big_regs.hpp`).

## 5. Not reading twice

- **Many conversations.** The attention cache is kept in shared, counted pages; the recurrent state is saved at the end of every prompt and answer and at the end of a
  shared system prompt. Up to 24 conversations wait beside the current one. The next step of an agent starts in 0.04–0.1 s. In the job runs, 89% of all
  prompt tokens were reused.
- **The work first.** Agent harnesses ask for a session title at the same moment as the first step. The engine puts such a request aside in the middle of its
  answer, does the step, and picks the title up again. 36 pauses in 6 answers: same next word every time.

## 6. Tool calls that parse

While the model writes a tool call, words that would break the JSON, name an argument the tool doesn't have, or end the call without a required one are
not offered to the sampler; the rest keep their odds (`tool_guard.hpp`). It agrees with Python's strict parser on 30,024 made-up calls.

## 7. Less, not only faster

After all of this, the largest savings on real jobs came from writing and reading *less*. Two settings, both optional:

- `--think-limit 600` ends one stretch of thinking after about 600 tokens at the next line break (low effort only).
- [`working_habits.txt`](../bench/agent/working_habits.txt), a few lines for the system prompt: decide in a few sentences, look at the size of a file before opening it, ask for several
  files at once. The effect on jobs it was not written for is in the [benchmarks](benchmarks.md).

## What went wrong

**26 GB of main memory, gone.** For the mailboxes, the first version gave each card access to *all* memory of the other. The driver took that at its word and mapped all
57 GB of weights a second time; past 16 GB per card, Linux backed it with main memory, and the workstation ran out twice. Now only the mailbox is shared, and the
loaded server uses 2.1 GB of main memory. The start script also stops the server if less than 5 GB is free.

**A model's endless loop.** In one hard job the model wrote a loop that never ended and kept adding to a list. Its own test took 28 GB of main memory before Linux
stopped it, and an unrelated service went down with it. The benchmark now gives every program a model runs 4 GB at most. The round was
run again, because the server had stopped itself and the remaining jobs ran without a model.

**Ideas that didn't pay:**

| Idea | Result |
|---|---|
| Drafts drawn at random and coupled to the target, to accept more of them | 193 tokens/s against 228: more accepted, but weaker guesses |
| Retuning the draft thresholds | worth about 4% at most, in a replay of recorded answers |
| Thinking limit of 300 in place of 600 | same time on the easy jobs |
| Prompt chunks beyond 2,048 | the kernels' work-group limit |

## What limits it now

- **Reading.** The int8 products are quick, but each one is followed by a conversion and two multiplications for its scales, which keeps the systolic units at
  about a third of their peak.
- **One request at a time.** In two-card mode, subagents wait for each other. The upstream engine's layer split serves many sessions at once.
- **Text only** in two-card mode.
