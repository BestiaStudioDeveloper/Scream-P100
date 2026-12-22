# engine-mg: Muse Glimmer 1.5 30B on two Tesla P100

Our own CUDA engine for Meta's Muse Glimmer 1.5 on two P100 16 GB cards (sm_60), written from scratch on 20 Dec 2026.

- The model is a dense 30B in the `muse-glimmer` GGUF, with INT4 weights stored losslessly as Q4_K.
- The math follows llama.cpp's `src/models/muse-glimmer.cpp`.
- It comes with an OpenAI-compatible server that keeps a conversation and reads only what a new turn adds.

## Speed (20 Dec 2026)

| | 125 W (the cards' own limit here) | 185 W (opt-in `MG_READ_POWER`) |
|---|---|---|
| writing, short context | **48 tok/s** | 49.3 tok/s ¹ |
| writing after 3.6k tokens | 46.5 tok/s | 47.7 tok/s ¹ |
| reading 3,635 tokens (chunks of 1024) | **345 tok/s** | 399 tok/s |
| reading 32,715 tokens | 321 tok/s | 373 tok/s |
| through the server: a 3,758-token document | | 401 tok/s (with `MG_READ_POWER=185:1024`) |
| through the server: the next question on it | | 3,800 tokens reused, 214 read, answer in 7 s |

¹ Measured before the writing attention was split into head groups (20 Dec evening: 125 W 46.5 -> 48.05 short, 45.3 -> 46.5 at 3.6k, the same bits).

- **Context:** the full 1,048,576 tokens fit (13.66 GiB a card, f16 K/V). The 39 sliding-window layers keep a ring of window +
  chunk rows; only the 13 global layers keep every position.
- **Reading is at the card's limit.** The product runs at cuBLAS HGEMM's speed on this card (`tools/gemmbench.cu`, below), and a
  dense 30B costs ~25 GFLOP a card a token. The f16 peak of two P100s therefore caps reading at ~740 tok/s even at 100 %
  efficiency.
- **Correctness** against llama.cpp on the CPU (`ref_dump`, Q8_K activations), `tools/compare.py`:

  | Test | KL mean | Same top-1 |
  |---|---|---|
  | 18 tokens | 0.0009 | 18/18 |
  | 24 tokens | 0.003 | 23/24 (one near tie) |
  | last 64 of 3,635 tokens | 0.0013 | 62-63/64 |

  Reading in chunks writes the same tokens as reading one token at a time.
- **Not yet:** pictures (the mmproj) and the DFlash drafter.

## Layout on the cards

- Card c holds:
  - query heads 16c..16c+15 and KV head c (one GQA group each), and the gate rows of its heads;
  - the input columns of Wo for its heads;
  - half of the FFN's hidden width (gate | up rows, Wdown's columns);
  - half of the vocabulary.
- After Wo and after Wdown the partials meet. Both cards add card 0's and card 1's in the same order, so both keep the same hidden
  state bit for bit.
  - Writing: 8-byte words (a count and the float) go card to card over P2P (`k_join`, which also makes the next RMS norm).
  - Reading: a copy engine moves the f32 partials (`k_join_dma`).

## Kernels (`src/`)

### `mg_kern.cuh`

- **`k_mv16`**: the one-token mat-vec (DT 2, the default).
  - The products are f16 (HFMA2). A nibble pair masked out of a qs word (`w & 0x000F000F`, `>> 8`, `>> 4`, `>> 12`) is already a
    half2 of subnormals q 2^-24, exactly, so there is no permute and no subtraction.
  - x is scaled by 2^S (|x 2^S| < 2^14), rounded to f16, and staged in the pairs the masks give. An f16 sum keeps 8 products
    before it goes to f32 and is scaled back by 2^(24 - S).
  - In mvbench it runs close to the memory bound (gu 499 GB/s, head 494).
  - KL against llama.cpp: 0.00092 on 18 tokens, 0.00305 on 24, 0.00133 3.6k deep. The f32 dots give 0.00090, 0.00304 and 0.0013,
    and both write the same tokens.
- **`k_mv2`**: the f32 mat-vec (`MG_DOT=0|1`).
  - x is staged in shared memory with a pad after every 64 values, and the 32-value sums of x are made once a block.
  - The Q4_K scales are unpacked in registers. Unpacking them from the bytes of a register uint4 put that uint4 on the stack,
    which cost 20-25 %.
  - DT 1 puts the nibble byte under 0x43 with one byte_perm (128 + q), sums (128 + q) x, and takes 128 sum(x) off at the end.
- **`k_qk`**: the q/k norms, RoPE (on the window layers only), and the K/V rows.
- **`k_attn_part` / `k_attn_comb`**: split attention for writing, with an online softmax. Splits are 128 positions, and the card's
  16 query heads run in 4 groups of 4, a group a block (a split's K rows are read once a group). Below ~14k positions a token has
  only a few splits, so the groups put 4x the blocks to work; each query's operations and their order stay the same.
- **`k_fa`**: causal attention for reading, FlashAttention style in HFMA2.
  - A block takes 4 tokens x 16 heads = 64 query rows (one KV head: GQA) over tiles of 32 positions, with the online softmax in f32.
  - The next tile's K / V rows load while the current tile is used.
  - KL 0.00128. A 32.7k-token read went from 228 to 285 tok/s.
- **`k_join`**, **`k_join_dma`**: the exchanges.
  - `MG_XSPLIT=4` runs the product that makes the partials in 4 parts of the chunk's tokens. Each part's copy overlaps the next
    part's product, with the same bits.

### `mg_pf.cuh`

engine-q4e's `k_gemm` for a dense Q4_K problem.

- Weights are decoded to f16 and multiplied with HFMA2; the sums fold into f32 every 64 columns.
- The default tile is 256 threads, 128 rows x 128 tokens, 8 x 8 outputs a lane. It was +4 % over q4e's tile, with the same bits
  (every output is the same sum in the same order).

### `mg.cu`

Loading, the exchange, the engine, the command line, and the serving side (`MgServe`, q4e's line protocol from
`q4e_serve.hpp`).

## Serving (`serve/`)

`mg_server.py` is an OpenAI-compatible server. It also answers what a llama-server client asks: `/health`, `/props`, `/slots`,
`/tokenize`, `/apply-template`, `/metrics`, `/v1/models`, and `/v1/chat/completions` (with and without streaming).

- **Template:** the GGUF's own Jinja chat template (`<|start|>ROLE<|message|>...<|eot|>`), with reasoning strength low / medium /
  high / xhigh. The default is `MG_EFFORT=high`; the template's own default is xhigh.
- **Reply:**
  - `to=self` messages stream as `reasoning_content`;
  - `to=commentary` and `to=user` messages stream as `content`;
  - any other recipient is a tool call: an `<atem:function_calls>` block, its parameters typed by the tool's schema.
- **Sampling:** the GGUF's defaults (temperature 1.0, top_p 0.95, top_k 64) unless the request sets its own.
- **One conversation:** a new prompt goes on from the longest prefix it shares with the last one. The ring of the window layers
  still holds what it needs when the conversation went at most one chunk past that point; otherwise the prompt is read again.
- **Tokenizer:** engine-m5n's `m5n_tok` (llama.cpp's tokenizer).
- **Power:** the cards' limits stay as you set them. `MG_READ_POWER=185:1024` (opt-in) raises them to 185 W while a read of
  1024+ tokens runs (needs password-less `sudo -n nvidia-smi -pl`).
- `make_mg_server.py` shows how `mg_server.py` was made from engine-m5n's `m5n_server.py`: the template, the reply's parser and
  the defaults change; the rest is the same.

```
serve/run_server.sh --model Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --alias muse-glimmer-1.5 --host 127.0.0.1 --port 8080 -c 262144
python3 serve/test_chat.py http://127.0.0.1:8080      # a question, a stream, the next turn, a tool call
python3 serve/test_long.py http://127.0.0.1:8080 DOC  # a document and a question on it
```

Through the server:

- writing is 44.0-44.7 tok/s at 125 W;
- a 4k-token next turn reused 3,800 tokens;
- the tool call came back as `get_weather {"city": "Ljubljana", "days": 3}`, with `days` typed as an integer.

## Build and test

```
./build.sh [OUT]          # nvcc sm_60; refuses under 30 GiB free RAM, stops nvcc under 20 GiB
./mg --model Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --tokens prompt.bin [--gen N] [--chunk 1024] [--ctx N] [--dump DIR] [--last N]
VOCAB=202048 python3 tools/compare.py REF_DIR DUMP_DIR 0
```

- `--tokens` takes int32 token ids. llama.cpp's `ref_dump` (`engine-m5n/ref/`) writes them, along with the reference logits.
- `--chunk 1` reads one token at a time.

### Switches (environment variables)

| Switch | Default | What it does |
|---|---|---|
| `MG_MV_QKVG`, `MG_MV_O`, `MG_MV_GU`, `MG_MV_D`, `MG_MV_HEAD=warps,rows,dot` | 8,4,2 / 16,4,2 / 32,4,2 / 16,4,2 / 8,4,2 | the mat-vec tiles and dot |
| `MG_DOT=0\|1\|2` | per matrix | one dot for all. `MG_DOT=1` (f32) is 40.7 tok/s with the f16 tiles; the best f32 tiles (16,2 / 8,4 / 32,4 / 32,4 / 32,8) give 42.75 |
| `MG_CHUNK` / `--chunk` | 1024 | tokens read in one chunk |
| `MG_AHG` | 4 | writing's attention: the card's 16 query heads in 4 groups of blocks (2, 1: fewer). Each query's operations stay the same, so the same bits; +3.4 % short, +2.6 % at 3.6k |
| `MG_POOL`, `MG_EMB_RAM` | 1, 1 | card 1 on one thread for the whole run instead of a new thread a token (+0.6 %); the token table copied out of the model file's mapping at load (no page faults between tokens) |
| `MG_GEMM=0..5` | 4 | tile shapes for reading (0-3 are q4e's) |

Tried and left off:

| Switch | What it does | Result |
|---|---|---|
| `MG_FOLD` | the f16 -> f32 folds of reading | +1.5 %, not the same bits |
| `MG_SEND=1` | the producers send their rows to the other card themselves | slower |
| `MG_GRAPH=1` | one token as a CUDA graph | the same bits, no gain |
| `-DMG_SWZ=1` | another shared-memory swizzle | the same bits, 277 vs 347 tok/s |

Other switches:

- `MG_XDMA=0`: reading's exchange by `k_join` instead of the copy engine.
- `MG_XCHG=host`: the exchange through mapped host memory.

### Benchmarks (`tools/`)

- **`tools/gemmbench.cu`** times the reading product alone (1024 tokens, 125 W, ~1,170 MHz), in TFLOPS:

  | Variant | TFLOPS |
  |---|---|
  | the engine's `k_gemm` | 10.3-10.8 |
  | the same loop without Q4_K decoding and without f32 folds | 11.0-11.2 |
  | cuBLAS HGEMM, all f16 (qkvg / gu / down) | 7.7 / 11.0 / 11.55 |
  | cuBLAS with f32 accumulation | 5.0-6.5 |

- **`tools/mvbench.cu`** times the mat-vec kernels alone. At 125 W the P100 drops to ~860-1000 MHz under the mat-vec (power cap).
  Tune the tiles in the engine, though: alone, the kernels favoured smaller blocks than a whole token does.

## Credits

- The model's graph comes from llama.cpp.
- `k_gemm` and the Q4_K f16 decoder come from engine-q4e (`q4e_pf.cuh`), as does the serving protocol (`q4e_serve.*`).
- The split-card exchange, the server and the tokenizer come from engine-m5n; the GGUF reader comes from the Hy4 / q4e engines.
