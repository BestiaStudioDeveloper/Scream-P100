# engine-m5n — Mistral 5 Nano on two Tesla P100

Our own engine for Mistral AI's **Mistral 5 Nano** preview (`NemoChonk-Nano-95B-A7B-Preview`: 95.2B parameters, 6.7B active,
512 experts a MoE layer in MXFP4, gated-delta-product and MQA layers, three hyper-connection streams, a multi-token-prediction
head), written from scratch for two Tesla P100 16 GB (sm_60). Not a Strata fork; the model's math follows llama.cpp's
`src/models/nemochonk.cpp`, written from its description.

## Status (21 Dec 2026, two P100 at 125 W)

| | |
|---|---|
| Output | the same as llama.cpp within float error. With the current upload (Q8_0 dense weights, see [the model](#requirements)) prompt logits mean KL 0.0003–0.0023 against llama.cpp on the same file, the same top-1 on 151/152 (code), 40/41 (short prose) and 62/64 positions (a 4,198-token document); llama.cpp itself moves that much between the two uploads (its CPU path rounds the activations to 8 bits against Q8_0 weights, `m5n` keeps them in f32), and against llama.cpp on the BF16 upload `m5n` on the Q8_0 one is the closer of the two (top-1 20/20, 39/41, 152/152 against llama.cpp's own 18/20, 38/41, 151/152). With revision `5b23cec` (BF16): KL 0.0001–0.0016, top-1 152/152, 40/41, 62/64 |
| Writing | **90 tok/s** one token at a time (code, 128 tokens) on the current upload, its Q8_0 dense weights read as stored (21 Dec evening; 70–72 with them in BF16, as on revision `5b23cec`), with the host CPU at its full clock (55–59 under a powersave governor on BF16, see [Host CPU clock](#host-cpu-clock)); after a 33,577-token prompt 60 (44 in BF16); through the server 65.6 tok/s after a 223,936-token document (52 in BF16, 33 before 21 Dec) and 48 after a 459,080-token one (42.5 in BF16, 22 before 21 Dec); sampled replies (temperature 0.7) as fast as greedy since 21 Dec evening (the pick from the cards' top-k, the same tokens; 6–14 % faster through the server) |
| Reading | prompts in chunks of 2,048, read layer by layer in groups of 4 chunks: from empty expert slots a 4,198-token prompt at **717 tok/s** (551 chunk by chunk) and a 33,577-token one at **642 tok/s** (532); through the server a 16,951-token document at 673 (533 chunk by chunk). Long prompts: a 131,072-token prompt in 194 s (**677 tok/s**; 263 s before the faster indexer of 21 Dec). The Q8_0 upload reads at the same speed (125 W, from empty slots, the same file both ways: 4,198 tokens 657–710 tok/s with the Q8_0 weights kept, 671–694 rounded to BF16; 33,577 tokens 703 and 700). A conversation's next turn reads only its new tokens. (The 665 / ~600 given before 20 Dec evening were measured with the prompt's experts already in the VRAM slots from an earlier run of the same prompt.) |
| Context | **128k, 256k or 512k** with `-c` (see [Context sizes](#context-sizes)); the model is trained for 1M (1,048,576). Each position takes ~13 KB on each card (K/V and the indexer's keys, the same on both), taken from the expert slots: with the Q8_0 upload 128k leaves 45 % of the experts in VRAM, 256k 39 %, 512k 28 % (36, 31 and 19 % with BF16 dense weights). Through the server at 125 W: a 223,936-token document read in 350 s (**640 tok/s**) and a 459,080-token one in 12.9 min (**593 tok/s**), both with two facts hidden at 5 % and 60 % found (552 s and 27.6 min before the faster indexer of 21 Dec); writing at those depths 65.6 and 48 tok/s (52 and 42.5 in BF16, 33 and 22 before 21 Dec). 1M would need the K/V split across the cards |
| Pictures | with the model's mmproj, encoded on the CPU by llama.cpp's mtmd (`serve/m5n_vis`): a 644×504 picture is 431 rows in ~24 s on 14 cores, then read like text; a later turn with the same picture reuses it (tested: the 1969 front page read right, its headline quoted) |
| Not yet | drafts that pay: the MTP head is exact and the server checks prompt-lookup drafts in windows, but a window still costs ~3 tokens' time (see below), so both are off by default; several conversations at once |

## How it works

- **Every layer on both cards.** GDP heads 12 / 12, MQA query heads 8 / 8 (the single K/V head and the indexer on both), every
  FFN's hidden width halved (dense, shared expert, experts), `latent_up` split by its input, the output vocabulary halved.
  Partial sums meet in 8-byte words (a count and the float) written card to card over P2P (probed at start; mapped host memory
  otherwise): both cards add card 0's + card 1's, so both hold the same bits.
- **Experts that do not fit.** 48 GB of experts: each card keeps its half of every expert in page-locked RAM on its own NUMA node
  and 40–46 % of them in VRAM slots under one LRU (both cards take the same decisions from the same picks). The router reads the
  block's input before the mixer (the model's shortcut), so a missing half is on its way while the mixer runs; the router, the
  latent down projection and the routed experts run on a second stream beside the mixer, the resident halves at once.
- **Attention at depth.** The scores of all 8 query heads of a key in one warp over many blocks, the V sum only over the indexer's
  2,048 positions in order, and the indexer's top-2,048 by a multi-block radix select past 8k: the same bits as one block a
  head, and writing after 33k tokens twice as fast (21 -> 43 tok/s).
- **The indexer on long prompts.** Each new token's indexer scores every earlier position (4 heads of 128), so long reads grow
  with the square of the length. A thread takes a key (its 128 values in registers) and does a warp's arithmetic alone in the
  same order: each lane's four products, then `warp_sum`'s xor tree, the lanes taken in bit-reversed order on a stack of five
  partial sums. No shuffles, the same bits, 3.5x faster. The top-2,048 comes from one pass instead of five: a sample of 2,048
  scores gives a lower bound, the keys above it (and the first 2,048 equal to it) are collected in position order, and the old
  radix select runs on those few thousand (all keys when the sample misleads): the same lists, 5-6x faster. Each card lists
  half of a chunk's tokens and copies them to the other. A 459,080-token document: 27.6 -> 12.9 min.
- **Writing deep in the context.** A written token's attention scored every position (writing -inf for those the indexer left
  out), and its softmax went over all of them three times in 8 blocks: ~2.9 ms a layer at 460k. Now the indexer's flags become a
  list of its 2,048 positions (`k_flag_cnt`, `k_flag_list`), only those keys are scored (`k_attn_scl`), each head's weights and
  sum are taken over the list (`k_attn_el`: thread t still adds the positions p % 256 == t in ascending order, the others added
  zeros), and the V rows go through shared memory in tiles once for all 8 heads (`k_attn_vx`, each head's chain in list order).
  The same bits (all 64 written tokens' logits compared after a 131,072-token prompt); a layer at 460k 3.6 -> 0.44 ms.
- **Q8_0 dense weights as stored** (21 Dec evening). Writing one token reads every dense matrix once: on a card ~2.4B weights a
  token, more than half of a token's time in BF16. The current upload has them in Q8_0 (blocks of 32 int8 and an f16 scale), and
  `m5n` keeps them so on the cards (int8 rows and the scales in two arrays: 2.34 instead of 4.24 GiB a card, so 54 instead of
  46 % of the experts fit in VRAM at an 8k context). A weight is built from its byte in one exact `fmaf`: byte u = q + 128 in bits
  8..15 of 2^23 gives b = 2^23 + 256u, and fmaf(b, d / 256, -(2^15 + 128) d) is q·d before its single rounding (both constants are
  exact, and q·d is a float), the value llama.cpp dequantizes. A lane takes 16 columns a chunk (one 16-byte load), 4 rows a warp
  share each x load; the kernels (`k_mv3q`, `k_mvTq` for windows, `k_q8_f32` for chunked reading) are checked bit for bit against
  a host emulation of their order (`bench/mb_q8.cu`, every dense shape). The dense mat-vecs 1.5x faster, writing code 70–72 ->
  90 tok/s on the same file, the activations kept in f32 (llama.cpp's CPU path rounds them to 8 bits).
- **MXFP4 without a table.** A nibble goes straight to f32 bits (magnitude into exponent/mantissa, the sign to bit 31) against x
  scaled by 2^100, so every product is exact and every sum is the table version's times a power of two: the same bits, no
  conversion instruction. All sums are f32 in a fixed order (a warp a row, then one shuffle tree).
- **Prompts in chunks.** Dense matrices through cuBLAS SGEMM (BF16 or Q8_0 widened to f32 exactly), the experts as an MXFP4 GEMM layer by layer
  (32 sums a thread) with the halves not in VRAM copied over PCIe, GDP's recurrence and attention token by token in the
  one-token path's arithmetic (2 query heads a block share each K/V row; the indexer reads each key row once for 8 queries). The same KL against llama.cpp as reading one token at a time; the last chunk leaves its experts in the VRAM slots.
- **The exchange under the GEMM** (`M5N_XS`, 21 Dec). The cards meet two or three times a block of a chunk: each copies its
  partial sums (2,048 x 3,072 floats, 25 MB) to the other over P2P, and that copy held the compute stream 4.5 s of a 48 s read
  of 33,577 tokens. Now the last GEMM before an exchange runs in two halves of 1,024 tokens, the first half copied while the
  second computes (in MoE blocks the shared expert's down GEMM goes last: latent_up first, then += shared down, one float
  addition either way). cuBLAS takes the same kernel for 1,024 tokens as for 2,048, so the logits stay the same (checked at
  4k and 33k); smaller slices change them and are not used. Cold, 125 W: 4,198 tokens 670 -> 723 tok/s, 33,577 700 -> 718.
- **Prompts layer by layer** (`M5N_LM`, 20 Dec). A chunk of 2,048 tokens picks nearly every expert of a layer, so reading
  chunk after chunk copied ~70 % of all expert halves over PCIe again for every chunk. Now a group of up to 4 chunks goes
  through block l chunk by chunk before block l + 1: a block's missing halves are copied once a group, into the VRAM slots,
  and the group's other chunks find them there. Each chunk keeps its HC streams and next reads (5 rows of 3,072 floats a token)
  between blocks in slots borrowed from the end of the expert pool for the group, given back empty afterwards. As soon as the
  first chunk has run block l, block l + 1's picks for it are known (the router reads the block's input before the mixer), so
  those halves are copied on their own stream while the group's other chunks still run block l (`M5N_LM_PF`). Snapshots for
  prefix reuse that fall inside a group are written block by block as their chunk passes. The same kernels on the same rows
  in the same order: the same bits as chunk by chunk (checked with `cmp` on the logits and written tokens at 4k and 33k, and
  through the server: the same answers).
- **Verify windows.** Up to 4 tokens through the trunk at once with the one-token path's bits (tested: the same tokens and
  logits). The MTP head (`blk.40`) drafts for them exactly (the written tokens never change), but on these two cards a window
  costs ~2.3 tokens' time and the drafts are accepted 58 % of the time on code and far less on prose, so it is off by default.
  Since 21 Dec the server checks prompt-lookup drafts (the conversation's own earlier tokens, `M5N_LOOKUP=3`) in windows too,
  with the same answers as without (greedy and seeded sampling, checked). A window's mat-vecs now load each piece of the T
  vectors once for all rows (a window of 4: 0.55 of four single products instead of more than 0.8), and its rows past 2,048
  positions take the token path's list attention. With every draft accepted, code writes 117–121 tok/s instead of 89–93; but a
  window of 4 still costs about 3 tokens' time (the experts of four tokens, the joins), so lookup drafts pay only where the reply
  copies the prompt (quoting a document +4–6 %) and lose up to 11 % on short replies: off by default.
- **Sampled picks from the cards** (21 Dec). A sampled token's draw needs only the 64 highest logits (top-k / top-p / min-p over
  them, as Strata's sampler), but every token copied the whole 262,144-logit row to the host and searched it there. Now each card
  sorts its half's highest logits (`k_top_keys`: 64-bit keys, value bits made ordered and the lower id first, a bitonic sort
  of 2,048 a block, level after level) and the host merges the two lists. The ids a request moves (logit_bias, penalties) get
  their own raw values; with 64 + that many from the cards, every token outside the list ranks below at least 64 unmoved ones,
  so the draw is the same token as from the whole row (seeded replies checked word for word). Sampled writing (temperature
  0.7) 6–14 % faster, now as fast as greedy (`Q4E_PICK_TOP=0`: the whole row as before).
- **Serving.** `m5n --serve` speaks the line protocol of our `engine-q4e` (`src/q4e_serve.cpp`, from `engine-q4e`; since 21 Dec with the picker's card path above): one
  conversation, prefix reuse through snapshots of the recurrent states. `serve/m5n_server.py` is an OpenAI-compatible server in
  front of it: the GGUF's own Jinja chat template, llama.cpp's tokenizer as a resident process (`serve/m5n_tok.cpp`),
  `[THINK]` as `reasoning_content`, `[TOOL_CALLS]name[ARGS]{...}` as tool calls, and llama-server's `/health`, `/props`,
  `/slots`, `/tokenize`, `/apply-template`.
- **Pictures** (`--mmproj`). `data:` URL pictures in the messages go to `serve/m5n_vis`, llama.cpp's mtmd with the model's
  Pixtral-style encoder on the CPU (the cards hold the model): a picture becomes its encoder rows (each row of patches, then an
  `[IMG_BREAK]` row) and `[IMG_END]`. The server puts a run of `[IMG]` tokens in its place and sends the rows with q4e's GENI
  request; the engine reads a picture cell's row as that position's input vector. Each picture is encoded once (cached by its
  hash, and `img_keys` let a later turn's prefix match it). `--vis-max-tokens` (1024) scales big pictures down, since the CPU
  encode takes about 60 ms a row.

## Requirements

- Two Tesla P100 16 GB, CUDA 12 (nvcc + cuBLAS), g++-13 (or `CXX=...`), about **52 GB of free RAM** for the pinned experts
  (2 × 24.8 GB with the MTP head's) besides the model file's page cache. Our machine has 99 GiB.
- The model: ggml-org's `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` from `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` on
  Hugging Face, under the Mistral 5 Ecosystem Open-Weight License. For pictures also
  `mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (1.83 GB, the same repository). Which upload:
  - **The current upload** (revision `f3fb9c7`, since 19 Dec, 53.4 GB) keeps the dense weights in **Q8_0** and has the MTP head
    in its own `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (3.5 GB). The experts are the same bytes as before. **We
    recommend it since 21 Dec evening:** `m5n` reads its Q8_0 weights as stored, which halves the dense bytes a token (writing
    code 90 tok/s instead of 70–72, see [How it works](#how-it-works)). Its logits are within KL 0.00001 (median) of the same
    file with the weights rounded to BF16, and the written tokens the same. Put the `mtp-` file beside the model to have the MTP
    head (the server runs without it anyway).

    ```bash
    hf download ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
        mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf --local-dir /data
    ```

  - **Revision `5b23cec`** (18 Dec, 59.9 GB: BF16 dense weights, the MTP head inside) still works, with the BF16 kernels as
    before (70–72 tok/s writing); the numbers before 21 Dec evening were measured on it (add
    `--revision 5b23cecc099385045e5a93341377e3996b42a536` to the line above, without the `mtp-` file).
- For the server and the checks: a llama.cpp that knows NemoChonk (`b8cf501a3` or newer) built as a library, and Python 3 with
  llama.cpp's `gguf-py`, `jinja2` and `numpy`.

## Build

```bash
bash engine-m5n/build.sh                       # -> engine-m5n/m5n (~1 minute; waits while free RAM is low)
L=/path/to/llama.cpp
g++ -O2 -std=c++17 -I$L/include -I$L/ggml/include -o engine-m5n/serve/m5n_tok engine-m5n/serve/m5n_tok.cpp \
    -L$L/build/bin -lllama -Wl,-rpath,$L/build/bin
g++ -O2 -std=c++17 -I$L/include -I$L/ggml/include -I$L/tools/mtmd -o engine-m5n/serve/m5n_vis engine-m5n/serve/m5n_vis.cpp \
    -L$L/build/bin -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin   # pictures (a CPU build of llama.cpp is enough)
g++ -O2 -std=c++17 -I$L/include -I$L/ggml/include -o engine-m5n/ref/ref_dump engine-m5n/ref/ref_dump.cpp \
    -L$L/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin
```

## Run

```bash
# an OpenAI-compatible server on :8080 (loads in ~2 minutes); -c 128k, 256k or 512k (see "Context sizes" below)
PY=python3 bash engine-m5n/serve/run_server.sh --model /data/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
    --alias mistral5-nano --host 127.0.0.1 --port 8080 -c 128k \
    --mmproj /data/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf      # (optional: pictures)
python3 engine-m5n/serve/test_picture.py 8080 picture.jpg               # a picture, then the next turn
# the test program: token ids (int32) in, greedy tokens out
engine-m5n/m5n --model NANO.gguf --tokens prompt.bin --gen 64 [--dump DIR] [--ctx 8192]
```

### Context sizes

`-c` takes `128k` (the default), `256k` or `512k` (or a count of positions from 8,192 to 524,288). Every position takes ~13 KB
on each card (K/V and the indexer's keys, the same on both cards) from the expert slots, so a longer context leaves fewer
experts in VRAM and writes a little slower. Measured at 125 W, the current upload (Q8_0 dense weights; BF16 in brackets):

| `-c` | Experts in VRAM | Writing, short prompt | Long prompts |
|---|---|---|---|
| `128k` | 45 % (36) | ~90 tok/s at an 8k context (70–71) | 65,536 tokens read in 97 s (672 tok/s) and 33,577 at 700 tok/s (test program), then 60 tok/s writing (44) |
| `256k` | 39 % (31) | (54, the first answer after loading) | 131,072 tokens read in 194 s (test program); through the server a 223,936-token document in 350 s (640 tok/s), then 65.6 tok/s writing (52) |
| `512k` | 28 % (19) | (43, the first answer after loading) | through the server a 459,080-token document in 12.9 min (593 tok/s), then 48 tok/s writing (42.5) |

Both server documents had two facts hidden at 5 % and 60 % of the text; the model found both. Before 21 Dec the indexer made long
reads much slower (552 s and 27.6 min for the two documents); see [How it works](#how-it-works). The model is trained for 1M (1,048,576), which would need the K/V
split across the cards.

## Checking a change

```bash
bash engine-m5n/tools/test_ref.sh NANO.gguf                 # llama.cpp's reference for tools/prompts/*.txt (CPU)
GEN=64 bash engine-m5n/tools/test_m5n.sh NANO.gguf c_code   # KL, top-1 and the text against the reference
GEN=64 bash engine-m5n/tools/sweep.sh NANO.gguf c_code "old;dec=1"   # one load, several kernel settings, cmp of their logits
```

A change meant to keep the bits shows "the same logits" in `sweep.sh`; one that changes the order of a sum is checked by KL
and top-1 on all four prompts (`d_long` with `LAST=64`).

Reading speed from a cold cache is compared in one process, every run from empty expert slots (separate processes vary by
±10 %: the CPU clock comes up only seconds after the cards start). Layer by layer the test program writes the logits of a
group's last chunk only, so give `LAST`:

```bash
M5N_SWEEP_COLD=1 GEN=4 LAST=4 M5N_CHUNK=2048 bash engine-m5n/tools/sweep.sh NANO.gguf d_long "x;lm=1;lm=4;lm=4,lp=0"
```

## Switches

| Variable | Default | What it does |
|---|---|---|
| `M5N_CHUNK` | 0 (test program), 2048 (`run_server.sh`) | prompts in chunks of this many tokens; 0: one token at a time |
| `M5N_XS` | 2 | reading: the GEMM before each exchange in this many token slices of 1,024 or more, each copied while the next computes (1: one GEMM, then the copy); the same logits |
| `M5N_LM`, `M5N_LM_PF` | 4, 1 | up to this many chunks a group read layer by layer (1: chunk by chunk, the same bits); the next block's experts copied while the group's other chunks run (0: off) |
| `M5N_POOL` | 1 | card 1's work on one thread bound to its NUMA node once (0: a new thread a token, as before; writing 1–9 % slower, the same logits) |
| `M5N_GRAPHS`, `M5N_EMB_RAM` | 1, 1 | the one-token path as CUDA graphs a card between the host's expert decisions and the attentions (+1.9 %; 0: launched one by one); the token table (1.6 GB) copied out of the model file's mapping at load, so a new token's row is no page fault between two tokens (0.69 -> 0.13 ms of idle cards a token; writing 69.5 with jitter -> 70.7 steady) |
| `M5N_READ_POWER` | off (the engine and `run_server.sh` leave the power limits as you set them) | opt-in, e.g. `185:2048`: the cards' power limit while a long prompt is read (`sudo -n nvidia-smi -pl`) |
| `M5N_PF_GEMM` | 2 | the chunk's experts as a GEMM (2: 32 sums a thread; 1: the first version, the same bits); 0: the one-token path's bits |
| `M5N_OVL` | 1 | a MoE block's router, latent down and routed experts on a second stream beside the mixer (they need only the block's input) |
| `M5N_ATTN2`, `M5N_TOPK2`, `M5N_GDP2`, `M5N_ATTNT` | 1, 1, 1, 2 | the faster attention and indexer top-k when writing, the chunk's GDP steps and attention (2 query heads a block); 0 (or 1 for `M5N_ATTNT`): the first kernels. All of them keep the bits |
| `M5N_ATTNL`, `M5N_DIDX` | 2, 1 | writing past 2,048 positions: the attention over the indexer's list only (2: `k_attn_el` + `k_attn_vx`; 1: `k_attn_vl`, one kernel; 0: `k_attn_sc` + `k_attn_v` over every position), the indexer's scores with `k_idx_score_T3` (0: `k_idx_score`). The same bits; `bench/mb_dec.cu` checks and times them on one card |
| `M5N_IDX2`, `M5N_TKL`, `M5N_IDXSPLIT` | 2, 2, 8192 | reading: the indexer's scores with a thread a key (`k_idx_score_T3`; 1: a warp a key, 0: the first kernel), its top-2,048 from a sample's candidates (`k_topk_list_T2`; 1: four radix passes over all scores), each card listing half of a chunk's tokens from this position on (0: both cards all). The same bits; `bench/mb_idx.cu` checks and times them on one card |
| `M5N_MV3`, `M5N_ROUTER2` | 1, 1 | writing: matrix x vector with x through L1 (+2.9 %), the router's top-10 merged by one warp (the same picks); 0: the first kernels |
| `Q4E_PICK_TOP` | 1 | a sampled pick from the cards' top-k (`k_top_keys`) instead of the whole logits row on the host: the same token |
| `M5N_LOOKUP` | 0 (`run_server.sh`) | the server: prompt-lookup drafts checked in windows of up to 4 (3: up to 3 drafts); the same answers, but they pay only on quoting |
| `M5N_MVTQ_R` | 4 | rows a warp of the windows' Q8_0 mat-vecs from 1024 rows (2: the first setting) |
| `M5N_Q8`, `M5N_MVQG`, `M5N_MVQ_MID` | 1, 1, 1024 | the Q8_0 upload: dense weights kept Q8_0 on the cards (0: rounded to BF16 at load, the BF16 kernels; 70–72 instead of 90 tok/s); two chunks a lane loaded ahead (2; the same bits, no faster); 4 rows a warp from this many rows, else 2 (from `bench/mb_q8.cu`) |
| `M5N_VIS_THREADS`, `M5N_VIS_MAX_TOKENS` | 14, 1024 | the server's picture encoder: CPU threads, a picture's most rows |
| `M5N_XCHG=host` | P2P | the exchange through mapped host memory |
| `M5N_SNAPS`, `M5N_SNAP_EVERY` | 12, 4096 | snapshots of the recurrent states for prefix reuse |
| `M5N_MTP=0` | head loaded (`run_server.sh`: 0) | skip the MTP head (saves ~265 MB VRAM for expert slots, and 1.7 GB RAM) |
| `M5N_EFFORT`, `M5N_TEMP`, `M5N_TOP_P` | high, 0.7, 0.95 | the server's defaults when a request sets none |
| `M5N_WIN`, `M5N_DRAFTS`, `M5N_MTP_K`, `M5N_SWEEP`, `M5N_OLD` | – | the test program: verify windows, known drafts, MTP drafts, several runs, phase 1 kernels |
| `M5N_PICK_TRACE=FILE` | – | the test program: card 0 writes each MoE layer's picks (for `tools/sim_cache*.py`) |

Tried and left off (each keeps the bits; measured on 20 Dec, kept for later machines):

| Variable | What it does | Why it is off |
|---|---|---|
| `M5N_PREFETCH=1` | the next MoE block's router on this block's streams, its predicted halves copied in a block ahead | demand misses halved (87.6 → 94.1 % hits), writing the same: the copies do not bound it. Again on 20 Dec evening at full CPU clock: 96.5 % hits, 68.6 against 69.9 tok/s (the extra router work costs more than the misses it saves) |
| `M5N_DEVCACHE=1` | the expert cache decided on the card (`k_cache_pick`, `k_cache_copy` reading the page-locked RAM through the mapping), no host between the router and the experts | 60.7 against 66.3 tok/s: the pick kernel (17 µs a layer) and two more launches lengthen the expert path each MoE block waits for |
| `M5N_DN128=1` | the chunk's DOWN experts with 128-row tiles (twice the blocks) | 648 tok/s either way |
| `M5N_BAL=1`, `M5N_PF_RES=1` | equal chunks; the chunk's resident experts first | slower (the last chunk warms the cache; the copies overlap less) |
| `M5N_MVU=8/12/16`, `M5N_MVB=64/128` | writing: the short matrix x vector products unrolled deeper, or in smaller blocks | within the noise (±1 %) |

Cold reads, 125 W, from empty expert slots each run (`M5N_SWEEP_COLD=1`, one process, so the CPU clock is up in every run):

| Prompt | chunk by chunk | groups of 8, no prefetch | groups of 8 with `M5N_LM_PF` | groups of 4 |
|---|---|---|---|---|
| 4,198 tokens, chunks of 2,048 | 551 tok/s | 666 | 717 | (the whole prompt is one group) |
| 4,198 tokens, chunks of 1,024 | 421 | 612 | 634 | |
| 33,577 tokens, chunks of 2,048 | 532 | | 647 | 642 |

On the traces of `M5N_PICK_TRACE`, ARC beats the engine's LRU by 0.1–0.6 points of hit rate and LRU-2 loses; only Belady's
optimum (the future known) would reach 94–96 %.

## Host CPU clock

The host thread of each card waits on its card between kernel launches and at each MoE block's router, so a powersave
governor keeps its core near the floor. On our Xeon Bronze 3106 (1.7 GHz, no turbo) intel_pstate's floor (`min_perf_pct`
47 = 0.8 GHz) gave 58.95 tok/s and the full clock 67.36 (1,024 tokens of code, the same tokens). `tools/cpu_clock_while_busy.py`
raises `min_perf_pct` to 100 while a card works and puts the floor back after 60 s of rest (a systemd unit is in its header);
`performance` as the governor does the same all the time.

## Files

`src/m5n.cu` (loader, both cards, the token / chunk / window paths, serving), `src/m5n_kern.cuh` (one-token kernels),
`src/m5n_pf.cuh` (chunk kernels), `src/m5n_win.cuh` (window and MTP kernels), `src/m5n_power.hpp` (read power, from
`engine-q4e`), `src/gguf_min.*` and `src/q4e_serve.*` (from `engine-q4e`), `serve/` (server, tokenizer, picture encoder `m5n_vis.cpp`, tests; `test_lm.py`: a long document twice, the second going back to a snapshot), `tools/`
(reference, comparison, sweeps; `trace_gaps.py` and `trace_tokens.py` read `nvprof --print-gpu-trace --csv` files: a chunk
read's idle gaps, the last tokens' timeline; `trace_timeline.py` and `trace_idle.py` the same for writing: each card's busy
and idle time a token, each kernel's time alone on the card, and the idle gaps by the kernels around them; `sim_cache*.py`
replay a pick trace through cache policies;
`cpu_clock_while_busy.py`), `bench/mb_gemm.cu` (cuBLAS FP32 / FP16 on a chunk's biggest GEMM), `bench/mb_idx.cu` and
`bench/mb_dec.cu` (the indexer and writing's attention at depth), `bench/mb_q8.cu` (the Q8_0 dense kernels: bits against a host
emulation for every dense shape, and their time against BF16).
