# engine-ds4: DeepSeek V4 Flash on two Tesla P100

Our own CUDA engine for DeepSeek V4 Flash (284B, 43 layers of 256 experts, 6 a token) as Unsloth's `UD-Q2_K_XL` GGUF (97 GB) on two 16 GB
P100s, with the experts in RAM and a CPU that helps. Written from scratch with what engine-q4e (Qwen4) and engine-m5n (Mistral 5 Nano) taught us.

> ⚠️ **Test build, measured on one machine only.** Nobody else has run it yet. Reports are welcome in the
> [issues](https://github.com/Megla123/Scream-P100/issues): your cards, CPU and RAM, the engine's first lines and its tok/s.

![DeepSeek V4 Flash on two Tesla P100: 619 tok/s reading, 50 tok/s writing](../docs/ds4-1223.jpg)

## Speed (23 Dec 2026)
Two P100 16 GB (PCIe x16, card to card), i9-10900X, 147 GB of RAM in unequal DIMMs, one conversation, greedy.

| Reading | s | tok/s | | Writing, 200-300 tokens | tok/s | with the model's draft head |
|---|---:|---:|---|---|---:|---:|
| 30,855 tokens | 56.9 | **543** | | code | 38.8 | **49.9** |
| 8,192 | 13.2 | **619** | | an essay | 40.4 | **49.3** |
| 3,648 | 6.1 | **602** | | reasoning | 38.6 | **50.3** |
| 1,000 | 2.9 | 346 | | after 30,855 tokens | 38.5 | **52.6** |
| 300 | 1.5 | 197 | | | | |
| 26 to 56 | 0.46 to 0.72 | | | | | |

Short prompts are bound by the experts they miss, not by arithmetic: a new subject brings in 1,800 to 3,000 of them. Loading takes ~150 s.

**Right?** Logits against llama.cpp's CPU path on the same file:

| | Tokens | mean KL | the same top-1 | the text's mean -log p, llama.cpp / ours |
|---|---:|---:|---:|---|
| token by token | 456 | 0.019 | 428 | 2.281 / 2.286 |
| windows of 4 | 456 | 0.020 | 427 | 2.281 / 2.289 |
| one chunk, shared with the CPU | 456 | 0.019 | 428 | 2.281 / 2.283 |
| one chunk | 3,973 | 0.015 | 3,750 | 1.867 / 1.869 |

llama.cpp's CPU path rounds activations to 8 bits itself, so part of this is its own. No speed-up below moved these numbers.

## How it works
- **Half of everything on each card.** Every layer runs on both: 32 of the 64 heads, half of every expert's hidden units, half of the output
  vocabulary. Partial sums meet twice a layer, card 0's + card 1's on both, so both hold the same bits (`--check`).
- **FP16 pairs** (m5n's trick): the experts' and a chunk's dense products run two at a time, FP32 sums, a flush every 256 columns.
- **Experts** (89 GB) lie as two halves in page-locked RAM; ~2,780 slots a card (25 %) hold the ones in use (LRU). One guess a layer, by the
  layer's own router on the streams before the attention, is copied ahead: its first guess is right in 99.7 % of the cases, its sixth in 59 %.
- **A missing expert** goes over PCIe (0.36 ms, both halves at once) or is computed by the CPU (~0.24 ms), whichever is done first.
- **RAM by its speed.** With unequal DIMMs only part of the RAM lies on all channels: here 55 GB read at 58 GB/s, 33 GB at 31, 20 GB at 16. The
  engine takes more 2 MiB pages than it needs, times each, keeps the fastest and puts the most missed experts there (`DS4_HEAT`, learned
  while it runs). For ~40 s at the start this uses all free RAM but 10 GB; `DS4_RAM_PROBE=0` turns it off.
- **Prompts in chunks** of 8,192. From 768 tokens on all experts travel ahead of the compute; shorter chunks copy what was picked and give the
  least picked experts to the CPU. The chunk's buffers are the memory of the last expert slots, only as many as its length needs.
- **Drafts**: the model's own MTP head (from the original release, below) or the conversation itself, checked in windows of up to 4 tokens. 85 to
  95 % of the head's first drafts stand, but a window of two tokens takes ~40 % longer than one (the second brings its own experts), so one draft a window is about best.
- **Going back** in a conversation: the compressed rows only grow, the short rings come from a copy in host memory, one a chunk (`DS4_CHUNK=4096`:
  6 % slower reading, twice as many places to go back to).

## What it needs
- **Two Tesla P100 16 GB**, both free, on PCIe 3.0 x16 for these speeds. Card to card (P2P) is tried first, host memory is the fallback.
- **128 GB of RAM.** 93 GB of it is page-locked for the experts, so 96 GB is not enough. The engine
  checks this first and stops with a message.
- Linux, CUDA 12.x (the last with Pascal), g++-13 (or `CXX=g++-14`), cmake, Python 3 with `jinja2`, 101 GB of disk.
- **A CPU with AVX-512 and VNNI** for the CPU's share. On an older one the engine leaves everything to the cards: the same quality, but slower, and
  not timed with this version (an early build wrote 19 tok/s without the CPU).

## Try it
```bash
git clone -b ds4-test https://github.com/Megla123/Scream-P100.git && cd Scream-P100/engine-ds4
ARCH=sm_60 bash build.sh                                   # the engine: ./ds4 (nvcc on the PATH)

# the tokenizer, with llama.cpp as a library (tested with commit 18e1bd7, 20 Dec 2026; no CUDA needed)
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp && L=~/llama.cpp
cmake -S $L -B $L/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON && cmake --build $L/build -j --target llama
g++ -O2 -std=c++17 -I$L/include -I$L/ggml/include serve/ds4_tok.cpp -o serve/ds4_tok \
    -L$L/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin

# the model (97 GB), and its draft head from the original release (3.6 GB, nothing is rounded): a quarter faster writing
hf download unsloth/DeepSeek-V4-Flash-GGUF --include "UD-Q2_K_XL/*" --local-dir /data/ds4
hf download deepseek-ai/DeepSeek-V4-Flash model-00046-of-00046.safetensors --local-dir /data/ds4
g++ -O2 -std=c++17 -o mtp_to_gguf tools/mtp_to_gguf.cpp
./mtp_to_gguf /data/ds4/model-00046-of-00046.safetensors /data/ds4/mtp.gguf

# an OpenAI-compatible server on 127.0.0.1:8080, ready after about 150 s
DS4_MTP=/data/ds4/mtp.gguf serve/run_server.sh --port 8080 -c 64k \
    --model /data/ds4/UD-Q2_K_XL/DeepSeek-V4-Flash-UD-Q2_K_XL-00001-of-00003.gguf
```
`python3 serve/test_http.py http://127.0.0.1:8080` then checks it. The server has no password: `--host` opens it to a network, so do that only
on one you trust.

## Switches
| Variable | Default | |
|---|---|---|
| `DS4_MTP` / `DS4_SPEC` | none / 1 | the draft head's file; its drafts a window (server) |
| `DS4_LOOKUP` | 3 | drafts from the conversation itself (server; 0: none) |
| `DS4_CHUNK` / `DS4_CHUNK_MIN` | 8192 / 32 | a prompt's chunks; shorter reads go in windows of 4 |
| `DS4_HEAT` / `DS4_HEAT_KEEP` | `~/.cache/ds4/heat.bin` (server) / 0 | how often each expert was missed; 1: only read |
| `DS4_RAM_PROBE` / `DS4_RAM_KEEP_GB` | 1 / 10 | the experts in RAM by its speed; what the probing leaves free |
| `DS4_RAM_LEAVE_GB` | 3 | the engine does not start when less than this would stay free beside its experts |
| `DS4_CPU_THREADS` / `DS4_CPU_MS` | cores - 1 / 2.2 / threads | the CPU's experts (0: none); ms each, for the split |
| `DS4_CPU_BITS` | 16 | 8: 0 to 6 % faster writing, a CPU expert's error 1.7 % instead of 0.01 % |
| `DS4_PF_CPU` / `DS4_PF_SPEC` | 1.3 / 768 | the CPU's share of a short chunk (0: none); from this length on none |
| `DS4_GUESS` / `DS4_FILL` | 1 / 0 | copies ahead a layer; copies behind for experts the CPU computed |
| `DS4_SLOTS` / `DS4_VRAM_KEEP_MIB` | what fits / 150 | expert slots a card; VRAM left free |
| `DS4_P2P`, `DS4_PF_HALF`, `DS4_OUT4`, `DS4_FUSE` | 1 | 0: through host memory; FP32 reading; the output in 8 bits; separate join kernels |
| `DS4_EFFORT`, `DS4_TEMP`, `DS4_TOP_P` | high, 0.6, 0.95 | the server's defaults (ours, not DeepSeek's recommendation) |

## What was tried, and what it brought
Every idea was measured alone, on the real model where not said otherwise.

| Kept | |
|---|---|
| The model's draft head, one draft a window | writing +22 to 30 % |
| Short chunks shared with the CPU | 26 to 56 tokens: 0.70-0.89 -> 0.46-0.57 s; 300: 2.26 -> 1.75; 600: 2.83 -> 2.36 |
| Chunk buffers in lent expert slots | 2,261 -> 2,688 slots, writing +5 % |
| The experts' RAM by its speed | writing +3 to 5 % with miss counts from the same texts, +1 to 2 % with counts from other texts, nothing without counts; ~25 s more loading |
| Chunks of 8,192 instead of 4,096 | reading 30,855 tokens +6.6 % |
| Only as many lent slots as a chunk needs | short prompts 6 % faster, writing after them +1 to 2 % |
| Join, the streams' 24 mixes and their reading in one kernel | 24.8 -> 14.9 us a sublayer |
| The output matrix in its own Q4_K | 479 -> 296 us a token, 499 -> 399 for two; 116 MB a card for slots |
| 150 MiB of VRAM left free instead of 300 | +40 slots, writing +0.8 % |
| A dense product's x in shared memory | 2 to 4 tokens: 58 / 117 / 170 -> 45 / 52 / 58 us |
| An exchange inside one 64 KiB page | below |
| A chunk's exchange in slices while the next layer starts | reading +1 % |

| Not kept | |
|---|---|
| Row-pair FP16 products for reading (HFMA2 with `.H0_H0`) | +4 %, 1.5 times the error |
| Norm to values of the attention in one kernel | 41 instead of 45 us, no faster writing |
| One kernel for all dense products (a smaller instruction cache footprint) | nothing; the footprint was not the limit |
| Two copies ahead, or none | the PCIe time of the second eats what it saves; none is slower |
| Other rules for what leaves the slots (frequency, long-term popularity) | LRU is as good or better; knowing the future would give 91 instead of 82 % |
| Two drafts a window | -6 to +2 % against one |
| 16 rows side by side for the CPU, magnitudes and signs apart | 3 times faster from the cache, but 1.5 times the bytes: slower from RAM |
| Grid lookups without gathers on the CPU | slower |
| An expert's quarters split between the CPU and the cards | 0 to 2 %, more trouble than it is worth |
| Sharing chunks of 1,000 and 1,900 tokens with the CPU | 10 % slower than copying all ahead |
| Larger groups, passes and attention tiles in chunks | 0 to -1 % |

Not tried: DeepSeek's DSpark drafter (~7 GB, which would have to come out of the slots), V4.1 (its smallest file is too large here).

**Peer writes: keep a kernel's to one 64 KiB page.** A kernel that writes into the other card's memory across two 64 KiB pages took 86 to 126 us
instead of 12 to 13. The exchange packs two 24-bit floats a word so that 4 tokens fit one page.

**Page-lock RAM in blocks.** Locking or freeing tens of GB in one call keeps the driver to itself for seconds; a thermal watchdog that asks
`nvidia-smi` meanwhile takes that for a fault. The engine works in 256 MB blocks with pauses, on every way out.

## Not there yet
- One conversation at a time. Another chat in between throws the first one's state out, and it is read again.
- No pictures. Only `UD-Q2_K_XL` has been run. No other cards than the P100 on the real model.
- The last layer of a prompt is computed for every token, though only the last one's is needed.

## Tests
- `ref/ref_dump.cpp` (llama.cpp's logits) and `tools/cmp.cpp`: the table above. `tools/make_tiny.cpp`: a small synthetic model with every tensor type.
- `serve/test_engine.py`: replies, going on, going back, right and wrong drafts, sampling, STOP. `serve/test_parts.py`: templates, tokens, tool calls.
- `serve/test_http.py`: the server on the real model: arithmetic, a reply in another language, code that runs, a second turn, thinking, a tool call and its result,
  streaming, a client that leaves, a fact in 19,806 tokens (read at 569 tok/s). All passed on 23 Dec 2026 with the draft head on.
- `bench/mb_*.cu`, `bench/cpu_*.cpp`: the parts one by one, each with its build line or `-Isrc`.
