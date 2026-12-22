# Muse Glimmer 1.5 on two Arc Pro B65s

[Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) is a dense 30-billion-parameter model that also sees images. It doesn't run on the engine in this
repository but on [B-Line](https://github.com/nxtlvlyt/b-line) 1.4.5, which was written for the larger B70. The folder [glimmer](../glimmer) holds a patch for B-Line, a small
library and a start script that make it faster on two B65s, and more exact with images.

| Same machine, vision loaded, one request at a time | B-Line 1.4.5 | with this folder |
|---|---|---|
| Writing, median of 30 answers | 129.5 tokens/s | **159.2 tokens/s** |
| Writing, all 30 answers together | 136.6 tokens/s | **159.0 tokens/s** |
| One step (a check of 16 tokens and a new draft) | 26.6 ms | **22.2 ms** |
| Giving back a file of 1,700 tokens with one name changed | 709 tokens/s¹ | **1,247 tokens/s** |
| Reading a prompt of 7,800 tokens | 2,896 tokens/s² | **3,020 tokens/s** |
| Power, both cards | 342 W | 350 W |
| Perplexity on the same 1,670 tokens (lower is better) | 3.993 | 3.985 |
| Error of the image encoder, four test images³ | 0.62–1.80 % | **0.31–0.96 %** |
| Card memory, 131,072 tokens of context | | 15.2 and 11.1 GB of 32 |

Measured over HTTP on 22 December 2026 with `bench/speed/http_speed.py`: ten different requests, three times each, 321 tokens, high effort, the model card's sampling (temperature 1.0, top_p 0.95,
top_k 64). Answers differ a lot in speed (99 to 330 tokens/s), because it depends on how well the draft model guesses; the time per step is the steadier number.
The raw numbers are in [speed_glimmer.json](../bench/results/speed_glimmer.json).
¹ With this folder's kernels but copying ahead turned off. ² With this folder's kernels but B-Line's chunk of 1,024 tokens. ³ One minus the cosine similarity to the same encoder in 32-bit arithmetic with Meta's original weights.

## What made the difference

Each change added to the one before, one run of 1,000 tokens each, timed from outside:

| | Time per step |
|---|---|
| B-Line 1.4.5 | 27.6 ms |
| + memory compression back on | 26.0 ms |
| + a kernel for 20 cores | 24.5 ms |
| + loading ahead while waiting | **23.1 ms** |

**1. The driver had turned memory compression off.** Intel's driver can store card memory compressed, and reading weights is faster that way, even though 4-bit weights hardly
shrink. When one program sees two cards that can read each other's memory, the driver stores *everything* uncompressed, including memory that the other card never touches, and it ignores a
program that asks for compression. The exception is a Linux kernel that can decompress while it maps memory; the driver
tries that at start, and 7.0 can't. In a small program that runs only the
multiplications of one step:

| | one card visible | two cards visible | two cards, [keepcomp](../glimmer/keepcomp.c) |
|---|---|---|---|
| oneDNN | 15.3 ms | 16.5 ms | 15.5 ms |
| this folder's kernel | 14.05 ms | 17.9 ms | 14.1 ms |

The driver decides at start, by sharing one 64 KB buffer between the cards. `keepcomp.so` is loaded into the server only and makes that one attempt fail. Nothing on the system changes.
With one card per process the driver doesn't do this, so nothing is needed there.

> [!WARNING]
> **Don't load `keepcomp.so` into another program, or use it for another model, without checking the code.** It is only safe if all the memory that the other card reads or writes is allocated uncompressed.
> Otherwise the cards can exchange garbage, or a card can fail. B-Line does it right for Muse Glimmer, **but not for Qwen4**: there it copies prompt data straight into the other card's ordinary memory.
> With `keepcomp.so` loaded, one card's copy engine failed on the first prompt of 2,000 tokens and the server hung. (Tested on a B-Line copy from 8 December 2026. Version 1.4.5 still makes these copies.)

**It doesn't make every model faster.** On Qwen4 35B it brought nothing. For that test only the weights stayed compressed and everything else was forced uncompressed, which is safe: 22,289 word probabilities
and six answers came out identical, without card errors. Writing varies more between two runs of the same version than between the versions, a step takes 2 % longer, and reading is the same to within 1 %:

| Qwen4 35B in 8 bits, two runs each | As it is | Weights compressed* |
|---|---|---|
| Writing, median of 30 answers | 226 and 235 tok/s | 232 and 239 tok/s |
| Time per step | 9.4 and 9.4 ms | 9.6 and 9.6 ms |
| Reading a prompt of 32,000 tokens | 7,943 and 7,986 tok/s | 7,936 and 7,919 tok/s |

\* First run: only the experts' weights, 30 of the 33 GB. Second run: all of them.

Other programs that run one model over two of these cards may be losing speed to the driver's rule too. Measure it before you count on it.

**2. A kernel for 20 cores.** A step is one pass over 6.3 GB of 4-bit weights per card, and the B65 reads them with fewer cores than the B70. The new kernel
(`qat_fast_esimd.hpp`) gives each thread one run of columns, keeps two blocks of weights on their way while it computes, and folds the zero-point correction into the same pass, where oneDNN needs a second one.

**3. Loading ahead while waiting.** The cards add up their halves 104 times per step, and wait for each other a few microseconds each time. In that time every thread
now pulls part of the next matrix into the cache: 10 MB of its 18.

**4. Copying ahead** is an option of B-Line that is off by default. Text that repeats something in the conversation is proposed from there instead of by the draft model, and checked like any draft.

**5. Vision with more exact arithmetic.** The encoder's 50 layers kept their running sum in 16 bits and used 8-bit weights. The sum now has 32 bits, and `pack_vision.py` takes Meta's original
weights. An image takes as long as before (0.3 s for a small one, 1.7 s for one of 2,200 × 1,450 pixels), and images may have the model's full 4,096 tokens instead of B-Line's default of about a third of that.

**6. A tool call that came back as text.** The model's template teaches tool names of the form `group.tool`, and in 3 of 439 calls the model wrote a plain tool that way, `glob.glob` instead of `glob`.
B-Line then returns the call as text, and an agent takes that for the final answer. The patch reads a doubled name as the tool, if the request has that tool.

## What didn't help

- **A larger draft tree** (23 instead of 15 guesses): 5 % more tokens per step for 21 % more time.
- **Loading more or less ahead** (5 or 14 MB): 0.3 to 0.6 ms slower than 10.
- **Blaming the kernel.** It won every race on one card and lost inside the engine. The cause was the driver's rule above, and it took a copy of the engine's step, rebuilt piece by piece, to see it.

## Is it still the same model?

One text of 1,670 tokens was scored one token at a time. A more exact variant (exchange in 32 bits, conversation memory in 16) is the yardstick:

| | Perplexity | KL to the exact variant | Same top word |
|---|---|---|---|
| exact variant | 3.988 | | |
| B-Line 1.4.5 | 3.993 | 0.0039 | 97.8 % |
| with this folder | 3.985 | 0.0042 | 97.6 % |

Both are equally far from it, which is what rounding does. Four pictures with known answers (an invoice, a bar chart, shapes to count, one line hidden in a page of small print) were all read
correctly, by B-Line as it comes too.

## How it does against the others

Muse Glimmer 1.5 got the same [three.js scenes](benchmarks.md#threejs-scenes) and the same everyday [coding jobs](benchmarks.md#coding-jobs) as Mistral 5 Nano and Qwen4 35B. The hard jobs were
not run.

## Run it

```bash
git clone --branch v1.4.5 https://github.com/nxtlvlyt/b-line && cd b-line
git apply /path/to/this/repository/glimmer/b-line-1.4.5-two-b65.patch
source /opt/intel/oneapi/setvars.sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx && cmake --build build --target bline-server

mkdir models && cd models
hf download nxtlvltech/Muse-Glimmer-1.5-30B-B-Line-W4-g32 --local-dir w4g32
hf download nxtlvltech/Muse-Glimmer-1.5-30B-B-Line-DBlaze-P8 --local-dir p8 --exclude "*.gguf"
hf download nxtlvltech/Muse-Glimmer-1.5-30B-B-Line-Vision-Q8 --local-dir vision-q8
hf download meta-models/Muse-Glimmer-1.5-30B-INT4 --local-dir int4
python3 ../scripts/muse/build_qat_pack.py --src int4 --dst pack && mv pack/qat qat
hf download meta-models/Muse-Glimmer-1.5-30B model-00012-of-00012.safetensors --local-dir original
python3 /path/to/this/repository/glimmer/pack_vision.py original/model-00012-of-00012.safetensors vision-q8 vision-full

BLINE=/path/to/b-line MODELS=$PWD /path/to/this/repository/glimmer/start.sh
```

B-Line is by nxtlvltech and builds on [Xenithium](https://github.com/Niluthon/Xenithium) by Niluthon, both under the Apache License 2.0, as is the patch. The model is by Meta Superintelligence Labs.
