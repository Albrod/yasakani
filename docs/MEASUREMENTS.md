# Measurement conditions and records

日本語は [MEASUREMENTS.ja.md](MEASUREMENTS.ja.md)。

The conditions, the alternative tallies and the limits of the numbers in [README.md](../README.md). The content is based on the same
records as the section "技術情報と測定条件" of the CAMPFIRE project page. The launch settings, prompts, measurement scripts and the raw
records themselves are in [`bench/`](../bench/).

## Which builds were measured

* The speed tables are the saved records of the quality model (12.37 GB), the fastest model (10.31 GB) and the eight other engines.
  YASAKANI's thinking-off rows were measured on November 15, 2026 with the `yskn.dll` of 0.1.4 (sha256
  `bae77ae6e73369dee5d33490b1ff2093f88ab57c02efa06912db6246efffaa09`; 0.1.5, 0.1.6 and the 0.1.7 test build have the same GPU code) and its Python package; its thinking-on rows on November 8 with the
  `yskn.dll` built on November 7 (sha256 `0f5d973b791c8d66034d87bdfc7f2c018718dc0e851b9a6ee6dc1eb275150bbb`, the engine of 0.1.0 to 0.1.2).
  The thinking-on table was not measured again with 0.1.4.
* 0.2.0 changes how a prompt is read and adds the edit copy. On the 15 tasks of the speed tables (thinking off, one request at a time,
  3 runs per version) it wrote the same tokens as 0.1.7. The summed speed differed by +0.37 % (quality model) and +0.45 % (fastest
  model) with the edit copy on, the default, and by +0.15 % and -0.21 % with it off ([0.2.0](#measurements-020)). The rows of the
  speed tables were not measured again with 0.2.0.
* The quality table evaluates the same two models with an FP16 key-value (KV) cache. That is not the KV condition of the speed tables, which
  use KV5. YASAKANI's two rows of that table were measured with a research build of the engine, which can use an FP16 KV cache and return
  the distribution over the whole vocabulary; the weights are the same data as in the released model files. The `yskn.dll` of this
  release was not used for the quality table. It was measured with the released `yskn.dll` afterwards (November 14, 2026): see
  "The released engine" at the end of the section on quality.
* "16.78 GiB" comes from the long-context test of the fastest model.
* The code-edit demonstration (the uncut screen recording) was made with the fastest model on November 8: 5.56 s from sending the input to the
  arrival of the last output.

## Conditions and tallies of the speed tables

One RTX 5090 at its stock 600 W, no overclocking. One request at a time on the same PC. The tasks are 12 published prompts (code, story,
translation and structured output, 3 each) and 3 additional tasks (code edit, JSONL edit, long JSONL). The output limit is 4,096 or 8,192
tokens.

Thinking off is greedy, 2 runs each. The table in the README is the average after runs with a repetition loop or an unrequested tool call are
left out by one saved rule shared by all engines. The exclusion can change the number of tasks in a category. For the fastest model's "Code",
the value is 1,089 tok/s before the exclusion and 512 tok/s after it (0.1.4; in the records of November 8, 900 and 529). We do not use the
former as a representative figure for practical code generation. The table before the exclusion is kept below.

On November 14, 2026 the rule for repetition was tightened and the table of the README was made again: for story and translation, a run is
also left out when lines that occur more than once make up 20% or more of its lines, for every engine alike. Only the "Story" column
changed (fastest model 285 -> 201, mkyt 204 -> 181, vLLM 150 -> 148, llama.cpp 139 -> 133). The table is the output of
[`tools/speed/tables_strict.py`](../tools/speed/tables_strict.py);
[`tools/speed/SPEED_TABLES_STRICT.md`](../tools/speed/SPEED_TABLES_STRICT.md) also lists the 12 prompts one by one. The first tally is kept in
[`bench/20261108/tables/`](../bench/20261108/tables/).

On November 15, 2026 YASAKANI's thinking-off rows were measured again with 0.1.4, with the same clients and rules (records in
[`bench/20261115/`](../bench/20261115/); the table is the output of [`tools/speed/tables_0114.py`](../tools/speed/tables_0114.py),
[`tools/speed/SPEED_TABLES_0114.md`](../tools/speed/SPEED_TABLES_0114.md)). The other engines' rows are the records of November 3 and 6, unchanged.
0.1.2 and 0.1.3 were measured in the same sitting; see the last section.

Thinking on uses temperature 1.0, top-p 0.95, top-k 20, min-p 0. It is a comparison of records: the fastest run of each task is chosen and
averaged per category. YASAKANI's value is chosen from 5 runs and the other engines' from 2, so the number of tries is not equal. The table
tallied by plain averages is also given below. Many runs ended at the output limit, so this is not a comparison of the time to reach an answer
or of accuracy.

Speed is (output tokens - 1) / (time from the first to the last content chunk). Reading the input is not included. Weights, quantization, KV
cache and speed-up settings are each engine's own; this is not a comparison with every setting made equal. For an engine measured with
several settings, the fastest setting of each category is used.

The engines compared are MegaCapybara 1.39 Tiny, mkyt v0.3.2, ignis v0.9.6, the November 2 build of NInfer, vLLM 0.31.0, SGLang 0.5.22,
llama.cpp b11700 and TensorFold 0.6.6. MegaCapybara with thinking off was measured on November 3; its thinking-on runs and the other engines on
November 6. This does not rank the latest version of every program, or every use.

## Thinking off: the table of the README (average without repetition loops etc., tok/s)

YASAKANI: 0.1.4, November 15, 2026.

| Engine | Code | Story | Translation | Structured | Code edit | JSONL edit | Long JSONL |
|---|---|---|---|---|---|---|---|
| YASAKANI fastest model | 512 | 195 | 479 | 882 | 2,025 | 2,298 | 1,214 |
| YASAKANI quality model | 468 | 172 | 464 | 892 | 2,008 | 2,243 | 1,115 |
| MegaCapybara 1.39 Tiny | 465 | 164 | 268 | 599 | 441 | 658 | 666 |
| mkyt v0.3.2 | 395 | 181 | 374 | 555 | 423 | 634 | 639 |
| ignis v0.9.6 | 330 | 167 | 298 | 439 | 331 | 510 | 514 |
| NInfer (November 2 build) | 264 | 123 | 257 | 386 | 295 | 443 | 438 |
| vLLM 0.31.0 | 290 | 148 | 261 | 354 | 241 | 426 | 431 |
| SGLang 0.5.22 | 252 | 129 | 246 | 371 | 430 | 466 | 451 |
| llama.cpp b11700 | 242 | 133 | 232 | 337 | 244 | 360 | 362 |
| TensorFold 0.6.6 | 181 | 104 | 172 | 405 | 383 | 408 | 261 |

## Thinking on: the table of the README (fastest run of each task, tok/s)

YASAKANI's values are chosen from 5 runs, the others' from 2. YASAKANI: November 8, 2026, the engine of 0.1.0 to 0.1.2 (the build of November 7; not
measured again with 0.1.4).

| Engine | Code | Story | Translation | Structured | Code edit | JSONL edit | Long JSONL |
|---|---|---|---|---|---|---|---|
| YASAKANI fastest model | 337 | 287 | 497 | 536 | 667 | 1,108 | 704 |
| YASAKANI quality model | 299 | 242 | 428 | 480 | 743 | 1,053 | 634 |
| MegaCapybara 1.39 Tiny | 290 | 206 | 308 | 429 | 550 | 663 | 516 |
| mkyt v0.3.2 | 244 | 196 | 348 | 384 | 378 | 603 | 454 |
| ignis v0.9.6 | 211 | 130 | 276 | 277 | 278 | 485 | 327 |
| NInfer (November 2 build) | 172 | 140 | 258 | 263 | 263 | 404 | 322 |
| vLLM 0.31.0 | 131 | 112 | 197 | 195 | 187 | 369 | 253 |
| SGLang 0.5.22 | 157 | 124 | 206 | 230 | 257 | 402 | 282 |
| llama.cpp b11700 | 140 | 122 | 184 | 197 | 206 | 349 | 221 |
| TensorFold 0.6.6 | 134 | 79 | 167 | 183 | 439 | 360 | 268 |

## Alternative tally: thinking off, average before the exclusion (tok/s)

These values include the runs with repetition loops and unrequested tool calls. YASAKANI: 0.1.4, November 15, 2026.

| Engine | Code | Story | Translation | Structured | Code edit | JSONL edit | Long JSONL |
|---|---|---|---|---|---|---|---|
| YASAKANI fastest model | 1,089 | 281 | 479 | 882 | 2,025 | 2,298 | 1,214 |
| YASAKANI quality model | 468 | 262 | 464 | 892 | 2,008 | 2,243 | 1,115 |
| MegaCapybara 1.39 Tiny | 465 | 164 | 268 | 599 | 441 | 658 | 666 |
| mkyt v0.3.2 | 438 | 204 | 374 | 555 | 423 | 634 | 639 |
| ignis v0.9.6 | 330 | 167 | 298 | 439 | 331 | 510 | 514 |
| NInfer (November 2 build) | 282 | 123 | 257 | 386 | 295 | 443 | 438 |
| vLLM 0.31.0 | 312 | 150 | 261 | 354 | 241 | 426 | 431 |
| SGLang 0.5.22 | 270 | 129 | 246 | 371 | 430 | 466 | 451 |
| llama.cpp b11700 | 242 | 143 | 232 | 337 | 244 | 360 | 362 |
| TensorFold 0.6.6 | 181 | 104 | 172 | 405 | 383 | 408 | 261 |

## Alternative tally: thinking on, average of all runs (tok/s)

Here too YASAKANI has 5 runs and the others 2 (YASAKANI: November 8, the engine of 0.1.0 to 0.1.2). Both tables are kept so that the table of records and the table of averages are not confused.

| Engine | Code | Story | Translation | Structured | Code edit | JSONL edit | Long JSONL |
|---|---|---|---|---|---|---|---|
| YASAKANI fastest model | 324 | 273 | 467 | 471 | 627 | 1,073 | 657 |
| YASAKANI quality model | 282 | 234 | 407 | 432 | 626 | 1,013 | 568 |
| MegaCapybara 1.39 Tiny | 285 | 192 | 298 | 418 | 508 | 662 | 508 |
| mkyt v0.3.2 | 242 | 193 | 340 | 361 | 357 | 597 | 448 |
| ignis v0.9.6 | 208 | 128 | 268 | 273 | 270 | 472 | 316 |
| NInfer (November 2 build) | 167 | 136 | 245 | 252 | 254 | 396 | 280 |
| vLLM 0.31.0 | 128 | 109 | 192 | 189 | 168 | 365 | 246 |
| SGLang 0.5.22 | 153 | 122 | 202 | 217 | 250 | 400 | 274 |
| llama.cpp b11700 | 136 | 122 | 180 | 184 | 197 | 346 | 219 |
| TensorFold 0.6.6 | 127 | 77 | 152 | 175 | 320 | 356 | 232 |

## Quality on thinking text

Twenty thinking transcripts of our own, not used for the statistics with which the models were made, were used as windows of 2,048 tokens
each; the last 1,023 positions of every window (20,460 positions in total) were compared with the same reference, the original BF16 model. The
evaluation covers our own thinking text, and we do not generalize it to quality for every use or to the rate of correct answers on tasks.

| Engine / model | File size, GB | KV cache | KL on thinking text (smaller is closer) | Top-1 agreement (higher is closer) |
|---|---|---|---|---|
| YASAKANI quality model | 12.37 | FP16 | 0.0122 | 95.24% |
| NInfer, official NVFP4 | 23.72 | FP8 | 0.0178 | 94.67% |
| Unsloth UD-Q3_K_XL (llama.cpp) | 12.80* | FP16 | 0.0204 | 94.32% |
| llama.cpp, GSQ-RCO IQ3_S | 12.12 | FP16 | 0.0229 | 93.64% |
| SGLang, NVIDIA NVFP4 | 21.92 | FP8 (e4m3) | ≥0.0283 | 92.70% |
| YASAKANI fastest model | 10.31 | FP16 | 0.0304 | 93.01% |
| MegaCapybara, Tiny | 16.59 | 6/4 | 0.0321 | 92.80% |
| TensorFold, MLX 4-bit | 16.05 | BF16 | 0.0353 | 92.05% |
| mkyt, gdnfp4 | 19.50 | NVFP4 | ≥0.0362 | 92.17% |
| Unsloth UD-IQ3_XXS (llama.cpp) | 10.93 | FP16 | 0.0458 | 91.32% |
| ignis, NVFP4full-v2 | 19.41 | hq-e8-2b | 0.0473 | 91.09% |
| vLLM, NVFP4 LMHead4 | 18.77 | FP8 | ≥0.0509 | 90.22% |
| llama.cpp, GSQ-RCO IQ3_XXS | 10.44 | FP16 | 0.0518 | 91.22% |

KL is the divergence of the predicted distribution; top-1 agreement is how often the most likely next token is the same. The quality model's
KL is 0.0122198812 and that of the GSQ-RCO IQ3_S (llama.cpp) configuration is 0.02288, so the former is 46.59% smaller. The KV cache of YASAKANI
and of llama.cpp is FP16.

For SGLang, mkyt and vLLM the KL is that of a distribution made of the top 100 tokens (64 for mkyt) plus everything else as one bucket, which
is a lower bound of the KL over the whole vocabulary. SGLang's lower bound of 0.0283 alone cannot settle its order against the fastest model's
0.0304. We did not use the approximation gap observed on YASAKANI as an error bound for the other engines. Because the quality model's value
is smaller than every configuration's lower bound, the conclusion that it is the smallest of the thirteen listed configurations stands.

For MegaCapybara the distribution over the whole vocabulary was obtained at all 20,460 positions, giving KL 0.0321 and top-1 agreement 92.80%
against the same BF16 reference. In a check of the read-out, the top candidate of the distribution agreed with the server's actual reply at
all 20,289 positions where the two could be compared. That number of positions belongs to this check and is separate from the 20,460 positions
of the quality figures. The feature that lowers the probability of certain words during thinking (thinking penalty) was turned off so that the
model's own distribution was evaluated.

The KV format is as given in each row. YASAKANI is evaluated on its verification path in units of 16 rows; the other configurations mostly on
their prompt-processing path. SGLang's row in the quality table is NVIDIA NVFP4, not the LMHead4 configuration of the speed tables. Read the
table as a comparison of whole configurations (weights, KV cache and arithmetic), not as a ranking of weight-quantization methods alone.

Sizes are in GB (10^9 bytes) and are, as a rule, the whole model file that is loaded. Only UD-Q3_K_XL, marked *, shows the size of the main
model without its auxiliary layers. Some configurations include a vision part or auxiliary weights, so the sizes are not the compression
ratio of the main model alone, nor the VRAM needed. The GSQ-RCO files used here include about 0.35 GB of auxiliary layers; the main model
alone is 11.77 GB for IQ3_S and 10.09 GB for IQ3_XXS. As that main model is itself smaller than YASAKANI's, we do not describe this as a
compression comparison at strictly equal size. In an additional evaluation on general text, the new conversion of the quality model showed a
KL 3-10% larger than the earlier conversion in some results; this is stated together with the result on thinking text.

The two Unsloth configurations were also measured with llama.cpp and an FP16 KV cache. The 12.80 GB* of UD-Q3_K_XL is the main model without
auxiliary layers; the whole file is 13.15 GB. For UD-IQ3_XXS the whole file, 10.93 GB, is shown; the main model is 10.58 GB.

The score of every configuration, the logs, the scoring scripts and how the distribution of each engine was obtained are in
[`bench/20261108/quality/`](../bench/20261108/quality/), together with two more Unsloth files that are not in the table above. The twenty
transcripts are in [`tools/quality/`](../tools/quality/) (added on November 14, 2026), together with a program that makes the reference from
the original model and a program that measures a released model with the released engine. The reference file of this table itself (about
10 GB) is not published; a reference made with that program from the original model gives the same distributions (KL divergence between
the two: less than 0.000001).

### The released engine (added November 14, 2026)

The two YASAKANI rows above were measured with a research build and an FP16 KV cache. The released `yskn.dll` always rounds the KV
cache with KV5 and has no FP16 cache, so those rows cannot be repeated with the released engine; a measurement build of the source with an
FP16 cache repeats them (below). On the
same 20 windows and against the same reference, the engine of release 0.1.1 gives:

| Model | KV cache | KL on thinking text↓ | Top-1 agreement↑ |
|---|---|---|---|
| quality model | KV5 (the engine as the package starts it) | 0.0126 | 95.35% |
| quality model | KV5 values kept unpacked in 8-bit form (`YSKN_TB_CAP=0`) | 0.0125 | 95.23% |
| fastest model | KV5 (the engine as the package starts it) | 0.0309 | 92.98% |
| fastest model | KV5 values kept unpacked in 8-bit form (`YSKN_TB_CAP=0`) | 0.0307 | 93.06% |

In the rows with `YSKN_TB_CAP=0` the keys and values are still rounded by KV5; they are only kept unpacked, in 8-bit form, and read by
another attention kernel. They are not a measurement of a plain 8-bit cache, which the released engine cannot run. (Until 0.1.3 these
rows were labelled "8-bit, without the KV5 compression", which was not correct.)

Against a reference made from the original model with Hugging Face transformers (`tools/quality/make_reference.py`), the two KV5 rows
are 0.0126 / 95.35% and 0.0309 / 92.98%. How to repeat this: [`tools/quality/README.md`](../tools/quality/README.md).

**For comparison: a plain 8-bit and an FP16 cache (added November 15, 2026).** The released `yskn.dll` cannot run either of them. We
measured them with two measurement builds: `YSKN_KVX_MODE=2` (a plain rotated 8-bit cache) and `YSKN_KVX_MODE=0` (FP16). Since 0.1.4 the
published source builds both ([BUILDING.md](../BUILDING.md), "Measurement builds"; up to 0.1.3 they also needed a three-line change in
`src/engine35.cpp`). Builds of the 0.1.2 source with that change and builds of the 0.1.4 source gave the same values to every digit. The
builds are not released. Same 20 windows, same reference, a context of 2,048 tokens:

| Model | KV cache | Engine | KL on thinking text↓ | Top-1 agreement↑ |
|---|---|---|---|---|
| quality model | KV5 (default) | released `yskn.dll` (0.1.0 to 0.1.2) | 0.0126 | 95.35% |
| quality model | plain 8-bit | measurement build (`YSKN_KVX_MODE=2`) | 0.0122 | 95.31% |
| quality model | FP16 | measurement build (`YSKN_KVX_MODE=0`) | 0.0122 | 95.24% |
| fastest model | KV5 (default) | released `yskn.dll` (0.1.0 to 0.1.2) | 0.0309 | 92.98% |
| fastest model | plain 8-bit | measurement build (`YSKN_KVX_MODE=2`) | 0.0304 | 93.14% |
| fastest model | FP16 | measurement build (`YSKN_KVX_MODE=0`) | 0.0304 | 93.01% |

With KV5 the KL is about 3% higher than with the plain 8-bit cache for the quality model (+0.0004) and about 2% higher for the fastest
model (+0.0005); with both models KV5 was higher in 18 of the 20 windows. The plain 8-bit and the FP16 cache differ only within the noise of
this measurement. The FP16 build gives the values of the two YASAKANI rows of the table above, to every digit. Longer contexts were not
compared this way. The records of these runs are not in the repository. The KV5 rows were measured with the `yskn.dll` of 0.1.0 to
0.1.2; in our checks on the RTX 5090 the `yskn.dll` of 0.1.3 wrote the same tokens (see the 0.1.3 fix below).

## KV5 (the compressed key-value cache) with the fastest model

With the same 10.31 GB weights, four fixed sequences of 131,072 tokens (thinking and answers joined) were evaluated. The last 1,023 positions
at each context length, 4,092 positions in total, were compared with the BF16 reference. The input is fixed text that the engine reads; it is
not an independent corpus that was never used before.

The FP16 KV cache was measured with a research build and KV5 with a distribution build, so the difference includes the difference of
implementation paths. Over the 7 bands from 2K to 128K, the mean KL of KV5 minus that of FP16 was about 0.000034 to 0.000516. At 128K, FP16
was 0.02646 and KV5 0.02687; the mean difference at the same positions was +0.000412 (95% interval +0.000177 to +0.000674). We do not treat
a small difference as proof of equivalence.

With 256K reserved, the engine's memory is 27.12598 GiB with FP16 and 16.78320 GiB with KV5. Per token the KV cache takes 64.25 KiB against
21.875 KiB, about 66% less; for the whole engine it is about 38% less. These are the amounts reserved at start; they are not the peak during
generation, not the whole setup with the helper model, and not a measurement of quality at 256K. A plain 8-bit (INT8) KV
cache was measured only at a context of 2,048 tokens (see above), not at long contexts.

## Supported environment

This release covers text chat with Qwen3.8-27B on Windows 11. Every measurement on this page is from the RTX 5090. Since 0.1.3 the engine
is also built to run on other RTX 30, 40 and 50 series cards with 16 GB or more, but it is not optimized or tested on them: nothing on this page was
measured on them, and neither speed nor operation is promised there. On those cards the context is chosen from the free GPU memory with
a rule calculated from RTX 5090 measurements (`python/yasakani/gpu.py`). Image input is optional since 0.1.2 (a community contribution, [#4](https://github.com/yasakani-dev/yasakani/pull/4)); we have not measured image quality, and it is not part of the measurements on this page. Tool calling through the API is in the package since 0.1.1; it is not part of the measurements on this page.
Which configurations and context lengths really work on each 24 GB and 16 GB card will be checked on the actual card; operation is not
promised from the file size alone, and the conversation history and working memory are included in that check. The executables are not code-signed, so
Windows may show a warning.

## The uncut screen recording of November 8 (fastest model)

The same fastest model as in the comparison tables (10.311344128 GB) and the `yskn.dll` built on November 7 (the engine of 0.1.0 to 0.1.2) were used. One RTX 5090 at stock
600 W, maximum context 262,144, thinking off, temperature 0, output limit 8,192. The target input was sent once to a new process that had
been warmed up twice with a different short text. The prompt cache was empty.

In the 19:22 recording with a clock, the first output arrived after 1.281498 s, the last output after 5.555668 s, and the transfer completed
after 5.556058 s. The output was 4,712 tokens and the generation speed 1,102.202299 tok/s. Speed is (output tokens - 1) / (arrival of the
last output - arrival of the first). These are values measured while the screen was recorded, the clock was displayed and the CPU was
encoding; they do not replace the values of the speed tables. The effect of the recording load was not measured separately. The earlier
recording of 19:01 is also kept as an original record.

The generated file matched the expected file (apart from the final newline). It passed the syntax comparison and the behaviour comparison on
17,701 inputs, with 0 mismatches against the original. Python's own standard test suite was not run because it is not available in the
environment. The result of this one task is not treated as a general rate of correct code generation.

The video is a direct recording of one screen that shows the application connected to the API and a command prompt running as a separate
process. 1800x1000, 30 fps, no sound, 17.000 s, 510 frames. No cuts, no speed-up and no composited numbers were applied after recording, and
no dropped frames were detected. JST is the current time, ELAPSED the seconds running on from the start of the clock, REQUEST the seconds
from sending to completion. The clock log, the receive log and the hashes of the original recording, the output and the verification results
can be checked against each other. The clock is that of the same PC, and these records do not replace a third party's presence or
replication.

## Checks on this release (November 10, 2026)

Checked with the files that are published: the `yskn.dll` above, the Python package and the two model folders.

* `yasakani verify`: in both folders every file matches the checksums in `yasakani.json`.
* `yasakani selfcheck`: the reference (`selfcheck.json`) was written, then reproduced in a new process with the default context length and
  with 16,384 (both models).
* `yasakani bench` (256 tokens x 2 runs; explain / code / story / proof): fastest model 358 / 600 / 239 / 633 tok/s, quality model
  353 / 575 / 203 / 480 tok/s.
* The same request repeated (`repeat_probe.py` in `bench/`: one engine in one process, the same request generated 8 or 12 times, 256 tokens
  each, greedy and seed 1234, with the default settings and with speculative decoding switched off, one token per pass):
  * with nothing else using the GPU (utilisation 0% for 30 s before the start): **240 of 240 runs** gave the same tokens as the other runs
    of their group (fastest model; 48 runs with the default settings, 192 with speculative decoding off);
  * while other programs were using the GPU (the desktop was drawing; utilisation 3-5% before the start): with the default settings
    1 of 190 runs differed from the most common output of its group, with speculative decoding off 21 of 432 (both models; none of 16 further runs with only part of it switched off). A run that differs
    has the same tokens up to one position and continues differently from there; where the same position came up more than once, it was
    the same pair of tokens each time. While another process used the GPU without pause, it was 8 of 60 runs;
  * the three requests of `yasakani selfcheck` were identical in 180 of 180 repeats, and the command passed 12 of 12 times in new
    processes (both while other programs were using the GPU).
* Speculative decoding on against off (`onoff_eq.py` in `bench/`; 34 inputs, greedy and seed 1234, 62 cases, on / three kinds of off / on
  again; run while other programs were using the GPU): fastest model 171 of 174 comparisons identical, quality model 170 of 174. The
  differences: fastest model - one greedy case (first different token #143) and two sampled cases (#152, #97); quality model - one sampled
  case (#110) and one greedy case in which all three kinds of off differed from the first run at token #67. A repeated run with the same
  settings differed from the first run in one case per model (#115; #67). With speculative decoding off the engine needed at least 1.5 times as
  many passes in all 62 cases, so "off" really ran differently.
* What this meant for 0.1.0 to 0.1.2: when nothing else used the GPU, the same request gave the same tokens every time. When other
  programs used the GPU at the same time, a token now and then came out differently, more often in plain decoding (one token per pass)
  than with the default settings. It was not the hardware: the same computations repeated in PyTorch on the same GPU and compared bit for
  bit (about 540,000 repeats, including four minutes at the 600 W power limit with two processes at once) showed no difference. The cause
  and the fix in 0.1.3 are in the next section.

## The cause, and the fix in 0.1.3 (added for 0.1.3)

* **The cause** (found on November 11, 2026). `q35_attn_post_kernel` and `wk_attn_post_kernel` apply the position rotation to queries and
  keys. The rotation reads values of other threads from shared memory, and the next step (`kvx_rotate`) wrote into the same memory
  without waiting for those reads: one `__syncthreads()` was missing. When the timing of the threads shifted, for example because another
  program was using the GPU, a key could be computed from a value that had already been overwritten. The first layer that differed was
  always one of the 16 attention layers (177 of 177 cases that could be traced).
* **Passes compared bit for bit** (the same pass repeated, its result compared with a run alone; the shipping settings; another process
  kept the GPU busy): without the fix 6 of 3,200 differed (the released engine 5 of 2,400, an unchanged rebuild 1 of 800); with the fix
  0 of 2,800.
* **Repeated generation** (November 11 and 12, one engine, the desktop drawing): the engine of 0.1.0 to 0.1.2 differed in 10 of 593
  runs (11 at most: one test kept the result of only one of two repeats); builds with the fix 0 of 272 each. An unchanged rebuild of the same source also gave 0 of 272 in this test,
  so this test alone does not show the fix; the comparison of passes above does.
* With the fix, the text written alone was the same as with the released engine (8 runs of 256 tokens), and a one-row pass took about
  as long (8.01 ms against 7.98 ms).
* These tests used test builds of the engine with the fix (November 11 and 12, 2026), not the 0.1.3 release files. We do not promise
  bit-identical output in every condition.
* **The `yskn.dll` of 0.1.3** (tested on the RTX 5090 on November 15, 2026). 0.1.3 also gives every engine its own scratch buffer for
  the KV5 encoder; before, two engines in one process shared it. With two engines writing at the same time in one process (fastest
  model, greedy), the 0.1.3 engine gave the same text as one engine alone in 32 of 32 runs, the engine of 0.1.0 to 0.1.2 in 0 of 8.
  In 240 repeated runs of one engine (fastest model, 768 tokens each) neither engine differed this time, so that test shows no
  difference between them. With both models the 0.1.3 engine wrote the same tokens as the engine of 0.1.0 to 0.1.2 (`yasakani
  selfcheck`, 48 runs of the look-ahead check, 12 benchmark texts), and its speed was the same within our measurement noise.

## 0.1.4: wide copy passes and saved prompt states (added for 0.1.4)

Measured on November 15, 2026 on the RTX 5090 of the other measurements, with the same model files: 0.1.2, 0.1.3 and 0.1.4, each with its own
Python package and `yskn.dll`, `yasakani serve` with its default settings. One server at a time; before each step the GPU was checked to be idle.

### The answers stay the same

* **Passes.** On compute capability 12.x the passes of 17 to 64 rows have matrix kernels of their own in 0.1.4 (the same integer sums as
  the 16-row kernels, added in the same order). A single pass of 17 to 64 rows (12 sizes) gave the same chosen tokens, the same NLL bits
  and, after confirming, the same state as passes of 16 rows over the same tokens, with these kernels and with them switched off;
  confirming 0 to 63 tokens after a 64-row pass, the last part of a prompt read in 17, 40 or 64 rows, and passes of 32, 48 and 64 rows with
  a fixed sampling seed gave the same too: 90 of 90 checks with each model (contexts of 2K, 16K and 40K). The integer sums of the new
  kernels were the same as those of the 16-row kernels, bit for bit, for every kind of matrix of both models (27 matrices, 12 sizes, three
  kernels, two ways of splitting the work: 1,944 of 1,944 per model). A second check with other sizes and splits (7,200 of 7,200 per model)
  and with prompts read, partly confirmed and sampled in passes of 17 to 64 rows (25 of 25 and 21 of 21) found no difference either.
* **Generations.** 297 of 297 runs with copying gave the same tokens as decoding one token per pass (58 of them used passes wider than 16
  rows, up to 64). Fastest model: 21 tasks (the 12 published prompts, the 3 tasks of the tables, a longer JSONL edit and 5 tasks with
  thinking on), greedy and with a fixed seed, with the 0.1.4 settings twice, with the new kernels switched off, with 16-row copy passes,
  with the copy lookup of 0.1.3, and with an earlier build of 0.1.4 without the new kernels (252 runs). Quality model: 15 tasks, greedy, with
  the 0.1.4 settings, with the new kernels switched off and with the earlier build (45 runs).
* **The speed measurement below.** Its 32 answers per model were the same text with 0.1.3 and 0.1.4 (64 of 64), and 63 of 64 with 0.1.2:
  the second run of `scenario_code_python` of the quality model with 0.1.2 differs from character 1,348 on (its first run is the same text),
  the rare change part-way through that 0.1.3 fixed (see the 0.1.3 section).
* **Saved prompt states.** A prompt continued from a saved state gave the same output and the same state hash as the same prompt read from
  the start: 37 of 37 cases (documents of 5K, 51K and 229K tokens: the same input three times, a new question, the document in the system
  message, a continued conversation, an edited last message, an unrelated request in between), with the first build of 0.1.4; with the
  final build 34 of 34 cases of the 5K and 51K documents.
* `yasakani selfcheck` 3 of 3 with both models; tool calls through the server 8 of 8 with both models (streaming and not, thinking on and off).
* **The self-check on other GPUs** (new in 0.1.4). The package was shown a stand-in nvidia-smi that names an RTX 4090; the engine ran
  on the RTX 5090. Numbers: mean / largest NLL difference at the 195 positions of the reference output, and the share of the 285
  positions with the same most likely token. Passed: both models as released (exit code 0, no difference); the 8-bit key-value cache
  instead of KV5 (quality model 0.0056 / 0.081 / 99.6 %, fastest model 0.0051 / 0.060 / 99.3 %; the output was the same, exit code 0);
  a copy of the quality model with one of its 400 matrices scaled by 1.01, as a stand-in for a small difference in the computation
  (the output differed from token 29 on; 0.0048 / 0.077 / 99.3 %, exit code 3). Failed (exit code 1): the quality model's weights
  against the fastest model's reference and the other way round (0.030 / 0.53 / 96.8 % and 0.028 / 0.53 / 97.2 %), a copy whose 64
  `mlp.down_proj` matrices were scaled by 1.1 (the output was the same; 0.019 / 0.41 / 96.8 %) and a copy with one bit changed in
  every 64th byte of those matrices (0.028 / 0.91 / 96.8 %). As the RTX 5090 (the real nvidia-smi) the same runs gave exit code 0 when
  the output was the same and 1 when it differed, as before. The tolerances were chosen on the RTX 5090, and the comparison has not been
  run on another GPU. It is not sensitive to everything: one matrix scaled by 1.25, all 400 layer matrices scaled by 1.02, and one bit
  changed in every 4,096th byte of the 64 `mlp.down_proj` matrices passed it.
* **The self-consistency check of every GPU** (new in 0.1.4, also on the RTX 5090). The self-check then generates the answer of a prompt
  that copies its input (60 short JSON lines with two values changed) and reads prompt + answer again in passes of 16 rows: every generated
  token must be the most likely token there, and where wider passes are used, passes of 64 rows must give the same most likely tokens and
  NLL bits as passes of 16. With both models on the RTX 5090 (also with a stand-in nvidia-smi naming an RTX 4090, and an RTX 5080 for the
  fastest model): prompt 1,127 tokens, answer 1,080 tokens in 27 passes (15 of them wider than 16 rows, up to 64), every generated token
  the most likely one, and the same predictions in passes of 64 and 16 at all 2,206 positions; 3.5 s (fastest model) and 3.7 s (quality model).
* **Requests cut by the thinking budget.** 0.1.4 makes the cut depend only on the generated tokens. Fastest model: three requests with a
  thinking budget of 64, 200 and 600 tokens and one whose thinking ends before the budget (also compared with no budget), greedy and with a
  fixed seed, with the settings of 0.1.4 (twice), 16-row copying and one token per pass: the same answers in 8 of 8 groups (42 runs).

### Speed, thinking off

The clients and rules of the speed tables (2 runs per task, greedy, the stricter rule for repetition). The long JSONL edit is an extra task
(160 records returned with three fields changed, [`bench/20261115/prompts/cases_plus.json`](../bench/20261115/prompts/cases_plus.json)).
Order: fastest model 0.1.2, 0.1.3, 0.1.4, then quality model 0.1.4, 0.1.3, 0.1.2 (14:51 to 15:17), with the final `yskn.dll` of 0.1.4. tok/s:

| | Code | Story | Translation | Structured | Code edit | JSONL edit | Long JSONL | Long JSONL edit |
|---|---|---|---|---|---|---|---|---|
| fastest model, 0.1.2 | 515 | 195 | 499 | 911 | 1,210 | 1,125 | 1,218 | 1,141 |
| fastest model, 0.1.3 | 514 | 195 | 479 | 878 | 1,188 | 1,124 | 1,221 | 1,137 |
| fastest model, 0.1.4 | 512 | 195 | 479 | 882 | 2,025 | 2,298 | 1,214 | 2,099 |
| 0.1.4 / 0.1.2 | 0.99 | 1.00 | 0.96 | 0.97 | 1.67 | 2.04 | 1.00 | 1.84 |
| quality model, 0.1.2 | 464 | 175 | 478 | 902 | 1,128 | 1,146 | 1,155 | 1,096 |
| quality model, 0.1.3 | 468 | 172 | 465 | 893 | 1,089 | 1,103 | 1,117 | 1,059 |
| quality model, 0.1.4 | 468 | 172 | 464 | 892 | 2,008 | 2,243 | 1,115 | 2,056 |
| 0.1.4 / 0.1.2 | 1.01 | 0.98 | 0.97 | 0.99 | 1.78 | 1.96 | 0.97 | 1.88 |

* One by one, the 9 published prompts of the fastest model's table were 0.958 to 1.003 times as fast with 0.1.4 as with 0.1.2 (mean -2.4%);
  the 11 prompts of the quality model: 0.961 to 1.030 times (mean -1.3%).
* In this sitting 0.1.3 was also slower than 0.1.2 on the tasks without copying (0.96 to 1.01 times; translation and structured output most), and
  0.1.4 ran at 0.99 to 1.00 times the speed of 0.1.3 there. In the morning of the same day (03:42 to 04:07, the same files for 0.1.2 and 0.1.3, the
  first build of 0.1.4) the three versions were within 1% of each other on these tasks. We do not know the cause; the order of the
  versions was reversed for the quality model, and 0.1.2 was faster on translation and structured output in both orders.
* 0.1.4 checks copied text in passes of up to 64 rows with kernels of their own (TECHNOLOGY.md, 5.4). Measured with the first build of
  0.1.4, which had these passes without the new kernels (thinking off, 03:42 to 04:07 the same day): code edit 1.36 and 1.46 times, JSONL
  edit 1.55 and 1.56 times as fast as 0.1.2 (fastest and quality model).
* Measured with the first build of 0.1.4 only, not again: with a fixed sampling seed (temperature 1.0) one structured prompt of the fastest
  model (CSV) ran at 0.93 times the speed of 0.1.3 (both runs; as fast as 0.1.3 with the new copy lookup switched off; the cause in detail is
  not known). With thinking on, the first 1,536 tokens of the edit tasks (mostly thinking) ran at 0.99 to 1.02 times; the answer part was
  not measured.
* The code edit of the quality model differs from the expected file in one place with all three versions (as on November 8); the other edit
  answers are the expected files.
* Not measured: the thinking-on table, the speed of writing after a long prompt, GPUs other than the RTX 5090.

### Reading a prompt again

Through the server, fastest model, thinking off, greedy, 32 tokens per answer. The document is Python source text cut to the given number of
tokens. Seconds from sending the request to the first token of the answer (that token included); in brackets
`usage.prompt_tokens_details.cached_tokens`:

| Request after a 229,376-token document | 0.1.1 | 0.1.2 | 0.1.3 | 0.1.4 |
|---|---|---|---|---|
| first request | 115.69 (0) | 115.58 (0) | 115.83 (0) | 115.64 (0) |
| the same request again | 0.35 (229,398) | 0.36 (229,398) | 0.37 (229,398) | 0.35 (229,398) |
| the conversation continued | 0.38 (229,435) | 0.38 (229,435) | 0.38 (229,435) | 0.36 (229,435) |
| the same document, a different question | 115.63 (0) | 115.61 (0) | 115.73 (0) | **0.37 (229,376)** |
| with `tools`, first request | 116.15 (0) | 115.98 (0) | 116.15 (0) | 115.87 (0) |
| the tool result sent back | 0.38 (229,701) | 0.38 (229,701) | 0.38 (229,701) | 0.38 (229,701) |

With documents of 65,536 and 8,192 tokens it is the same: the first request about 20.0 s and 2.0 s; the same request, the continued
conversation and the tool result 0.04 to 0.15 s; a different question 20.0 s and 1.96 s with 0.1.1 to 0.1.3, 0.12 s and 0.09 s with 0.1.4.
The answers of a continued read and of a fresh read were the same. The GPU memory after loading did not change between the versions.
A different question reuses the document when the document comes before it, the question part is up to about 4,000 tokens and no other
request comes in between (0.1.4 to 0.1.7). With the new prompt reading of 0.2.0 a long first read (in our measurements 32,768 tokens and
more) also saves states in the middle of the prompt, so a prompt changed further back is read again from the last of them before the change
([0.2.0](#measurements-020)).

## Several requests at once (experimental)

These measurements are of `yasakani serve --parallel N` (new in 0.1.7, experimental). They are not compared with other engines. The tables of one request at a time above are not changed by them.

### Builds and common conditions

* GPU: one RTX 5090 (32 GB), Windows 11. Other programs (the desktop and so on) used about 1.8 to 2.7 GB of GPU memory.
* Engine library: the same `yskn.dll` for all runs of builds A to C below, SHA-256 starting `25610427`. The comparison for one request at a time is the 0.1.5 library, SHA-256 starting `918560d6`.
* Python package (builds A to C): development builds of 0.1.7 on top of 0.1.5. Three versions were measured. They differ only in how the scheduler waits and keeps places, not in the engine:
  * build A, November 17, 21:41 to November 18, 03:11;
  * build B, November 18, 05:26 to 08:56;
  * build C, November 18, 10:10 to 11:47. Its scheduler and server are those of 0.1.7.
* The `yskn.dll` of 0.1.7 has the GPU code of the library above, function by function (compared with `cuobjdump`). Its host code adds the GPU selection of 0.1.6 ([#20](https://github.com/yasakani-dev/yasakani/issues/20)), also for the new entry points, the weight upload of [#25](https://github.com/yasakani-dev/yasakani/pull/25) and the wide copy passes per GPU ([BUILDING.md](../BUILDING.md)).
* Speed runs: no other GPU job, one uncounted warm-up request first.
* "Same" means the same token ids, finish reason, tool calls (names and argument strings), text, thinking and token counts as the same conversation sent alone to a new server with the same settings and seed. Timings and tok/s are not compared.

### One request at a time is unchanged

`--parallel 1` (and `--parallel 4` with one request at a time) against the 0.1.5 server. The 3 own tasks and the 12 published prompts, thinking off, temperature 1.0, top-p 0.95, top-k 20, seed 1, context 32,768. Three runs of each server in the order 0.1.5, 1, 4, 4, 1, 0.1.5, 0.1.5, 1, 4. Speed = all completion tokens / engine generation time, summed over the tasks, mean of the three runs.

| Build | Model | `--parallel 1` vs 0.1.5 | `--parallel 4`, one at a time, vs 0.1.5 | Token ids |
|---|---|---|---|---|
| A | fastest | +0.06% | +0.03% | same, 15 of 15 in every run |
| A | quality | -0.04% | -0.02% | same, 15 of 15 |
| B | fastest | -0.5% | -0.9% | same, 15 of 15 |
| B | quality | +0.42% | -0.03% | same, 15 of 15 |

Build A: 717 to 719 tok/s (fastest) and 623 to 625 tok/s (quality) across all runs. Build B, fastest: the first 0.1.5 run directly after the warm-up was slow (672 tok/s); the row leaves it out (with it: +1.68% and +1.28%). Build C was not timed this way; it changes only the scheduler, which `--parallel 1` does not use.

Also on 35 prompts per model, `--parallel 1` gave the same token ids as 0.1.5 and read each prompt the same way (builds A and B).

The `yskn.dll` of 0.1.7 (SHA-256 starting `2d64c3b4`) with the 0.1.7 Python package, November 19, against the released 0.1.6, with the same tasks and settings and one uncounted pass of all tasks first. The speed, join-and-leave, cancellation and failure runs used a copy of the package that differed only in its version strings. `--parallel 1` differed by -0.03% for the fastest model (0.1.6 697.5, 0.1.7 697.3 tok/s) and by -0.08% for the quality model (0.1.6 606.0, 0.1.7 605.5 tok/s). `--parallel 4` with one request at a time differed by +0.14% and -0.13%. The token ids were the same, 15 of 15 in every run. On 35 prompts per model, `--parallel 1` gave the same token ids as 0.1.6, before and after the check of the wide copy passes on the card. Several at once, fastest model: no compared request differed from the same conversation sent alone, in requests that join and leave (`--parallel 4` and `8`, 123 requests), cancellation (21), engine failures (10) and a 30-minute mixed run with tools and images (`--parallel 8`, 4,948 requests: 3,880 same, 1,047 read another way with the same output, 21 not sent, 0 different; none stuck; the server's GPU memory grew by 6.0 MiB).

### Speed with several requests at once

Build A, fastest model, `--parallel 16 --max-ctx 16384`, thinking off, temperature 1.0, top-p 0.95, top-k 20, streamed. Each task has 16 requests with seeds 1 to 16. The published prompts have an output limit of 768 tokens, the own tasks 8,192 tokens. For each task the 16 requests were sent one by one, then the first N of them at once, on the same server. Throughput = all completion tokens / (time from the first send to the last end). The table gives throughput at once / throughput one by one, mean of 2 runs (the task order and the order of "one by one" and "at once" reversed in the second run). In brackets: throughput at N = 16 in tok/s. Every request at once gave the same token ids as one by one (962 requests).

| Task | N = 2 | N = 4 | N = 8 | N = 16 |
|---|---|---|---|---|
| Code edit (`edit_code`) | 0.42 | 0.54 | 0.55 | 0.53 (1,037) |
| JSONL edit (`edit_jsonl`) | 0.59 | 0.55 | 0.52 | 0.50 (1,099) |
| Long JSONL (`jsonl_orders_8k`) | 0.96 | 0.95 | 0.93 | 0.92 (1,103) |
| Mixed (4 code edits, 4 JSONL edits, 8 published prompts) | | | | 0.99 (1,040) |
| structured_jsonl | 1.15 | 1.17 | 1.16 | 1.11 (1,110) |
| code_typescript | 1.07 | 1.67 | 2.00 | 2.53 (1,066) |
| structured_csv | 1.51 | 1.85 | 1.85 | 2.03 (1,185) |
| translation_zh_en | 1.48 | 1.88 | 2.10 | 2.17 (1,165) |
| structured_sql | 1.52 | 1.94 | 2.15 | 2.19 (1,184) |
| translation_en_zh | 1.41 | 2.00 | 2.42 | 2.54 (1,149) |
| code_cuda | 1.45 | 1.96 | 2.51 | 2.63 (1,100) |
| code_python | 1.37 | 2.14 | 2.68 | 2.98 (1,181) |
| translation_markdown | 1.44 | 2.18 | 2.67 | 3.02 (1,165) |
| story_en_mystery | 1.41 | 2.48 | 3.49 | 4.11 (1,173) |
| story_zh_scifi | 1.45 | 2.73 | 4.42 | 6.12 (1,157) |
| story_zh_dialogue | 1.42 | 2.69 | 4.61 | 6.56 (1,156) |

* With N = 4 or more, all 12 published prompts were faster than one by one. The two edits, the long JSONL and the mixed load were not.
* A shared pass carries at most 16 rows for all requests together, while one request alone checks up to 64 copied tokens per pass (where the check on the card opened the wide copy passes). We think this is why the edits are slower at once.
* We do not give N = 1: for the edits it changed between runs (1.54 and 1.55 in the first run, 0.67 and 0.65 in the second), most likely because the second read of the same prompt used a saved state.
* Not measured: the quality model, thinking on.

### The same answers

Requests compared with the same conversation sent alone. "Read another way" means the prompt was read differently (for example from the start instead of continuing the previous answer); the output was still the same, but the promise does not cover this case.

| Build | Same | Read another way, same output | Not sent (a planned tool turn; neither run made the tool call) | Different |
|---|---|---|---|---|
| A | about 12,000 | about 1,960 | 41 | 0 |
| B | about 11,200 | about 1,450 | 19 | 0 |
| C | 7,328 | 1,277 | 21 | 0 |

The loads: requests that join and leave while others run, prompts that cross position 4,096, contexts up to 229,376 tokens, server features (tools, images, thinking budget), cancellation, engine failures, next turns sent 0 to 45 ms after a tool-call answer, and long mixed runs (below). Both models in most loads; the long runs and the keep comparison with the fastest model only.

### Context and GPU memory

Build A, quality model, context chosen by the server. "Used" is the highest GPU memory during the load minus the use before the start. "Estimate" is the server's own estimate. All requests answered 200, none ran out of memory.

| N | Context per request | Used | Estimate |
|---|---|---|---|
| 2 | 196,608 | 29,770 MiB | 30,067 MiB |
| 4 | 114,688 | 29,831 MiB | 30,202 MiB |
| 8 | 65,536 | 29,670 MiB | 30,194 MiB |
| 16 | 16,384 | 26,505 MiB | 26,960 MiB |

Fastest model: 229,376 tokens at N = 2 and 131,072 at N = 4. The length depends on the free memory: in an earlier run of the same test, with other programs using about 1.1 GB instead of 1.8 to 1.9 GB, N = 2 got one step more, 245,760. The server reserves N + 1 contexts of 22,400 bytes per token and about 256 MiB per request beside the model.

### Reading a prompt

`--parallel 1`, the server reset before every request, median of 3 runs (a first run not counted). All prompts were read from the start. Seconds. These are times of the prompt reading of 0.1.7; for 0.2.0 see [0.2.0](#measurements-020).

| Tokens | Fastest model | Quality model |
|---|---|---|
| 468 | 0.133 | 0.136 |
| 996 | 0.241 | 0.243 |
| 2,028 | 0.471 | 0.473 |
| 4,110 | 0.952 | 0.958 |
| 8,255 | 1.973 | 1.983 |
| 16,533 | 4.122 | 4.143 |
| 33,149 | 8.898 | 8.940 |
| 66,416 | 20.47 | 20.55 |
| 132,876 | 51.58 | 51.79 |
| 202,775 | 95.70 | 96.12 |

With `--parallel 4` (fastest model, up to 66,416 tokens) reading took the same time within 1%. While a prompt is read, all other requests pause. `--keep-turn auto` keeps a place about as long as this table says reading the conversation again would take (at least 1, at most 30 seconds).

### Keeping places for the next turn

Fastest model, `--parallel 4 --max-ctx 65536`, thinking off. 6 agents, each reads a file in 8 parts through a tool (one call per turn). Tool times 0.05, 0.5, 3 and 15 seconds, each twice per agent in a shuffled order. The next turn is sent as soon as the answer ends. Conversations grow to 8,719 to 40,957 tokens. Half greedy, half seeded. 3 chat users send short streamed requests (48 to 160 tokens) every 1 to 6 seconds until the agents finish. Build B, 3 runs per setting, the order reversed between runs, mean. Every request was compared with the same request alone: 0 differences.

| Setting | All agents done | Read again | Next turns that continued | Chat, first token, p95 | Total tok/s |
|---|---|---|---|---|---|
| keep nothing | 178.1 s | 41 times, 154.0 s | 7 of 48 | 21.8 s | 22.6 |
| keep 2 s, no wait limit | 123.3 s | 24 times, 84.6 s | 24 of 48 | 25.8 s | 31.7 |
| `auto` / `auto` (default) | 94.2 s | 19 times, 45.9 s | 29 of 48 | 17.2 s | 42.3 |
| `auto`, no wait limit | 94.3 s | 19 times, 45.9 s | 29 of 48 | 17.2 s | 42.6 |

Build C changed how the wait limit counts. The same load, 3 runs each:

| Setting (build C) | All agents done | Read again | Chat, first token, mean / p95 | Total tok/s |
|---|---|---|---|---|
| `auto` / `auto` (default) | 100.6 s | 23 times, 56.5 s | 3.85 s / 15.6 s | 40.6 |
| `auto`, no wait limit | 96.1 s | 19 times, 47.4 s | 4.51 s / 19.2 s | 40.7 |

* The chat p50 jumps between about 0.3 seconds and several seconds with one or two requests, so we do not compare it.
* A fixed keep of 30 seconds was best for the agents (74.1 s, read again 10 times) in 2 runs, but the chat p50 differed widely between them (0.47 and 1.73 s). We have not made it the default.

The wait limit, build C: `--parallel 2 --max-ctx 32768`. Agents call a tool 30 times in a row and send each next turn 20 ms after the answer; new requests arrive meanwhile. Longest wait of a new request:

| Model | `auto` | `--max-wait 1` | no wait limit |
|---|---|---|---|
| fastest | 1,529 ms | 2,122 ms | 7,977 ms |
| quality | 1,322 ms | 1,622 ms | 7,448 ms |

### Long runs

Fastest model, `--parallel 8 --max-ctx 32768`, images on. A large set of conversations with tool calls and images mixed in, sent again and again.

| Build | Length | Requests | Different | Stuck | Memory |
|---|---|---|---|---|---|
| A | 60 min | 10,178 | 0 | 0 | process +34 MiB (+0.13%), GPU -140 MiB |
| C | 30 min | 4,993 | 0 | 0 | the server's own GPU memory unchanged (22,782.5 MiB, 127 readings); whole GPU +21.5 MiB; process +159 MiB (+0.61%) |

In a 30-minute run with build B the whole GPU rose by 71 MiB. The use without the server rose by 121 MiB in the same time, so we think it came from other programs; Windows does not report GPU memory per process in nvidia-smi.

### Not measured

* GPUs other than the RTX 5090, including 24 GB and 16 GB cards.
* The speed of the quality model at once, and speed with thinking on.
* Linux with `--parallel`.

<a name="measurements-020"></a>
## 0.2.0: faster prompt reading and the edit copy (added for 0.2.0)

Measured on November 19 and 20, 2026 on the RTX 5090 (32 GB) of the other measurements, Windows 11, with the released models (quality model
12.37 GB, fastest model 10.31 GB), one request at a time unless said. The comparison side is the released 0.1.7. How the new prompt
reading and the edit copy work: [TECHNOLOGY.md](TECHNOLOGY.md), 5.5 and chapter 8.

### Builds and conditions

* Engine library: the first build step of 0.2.0, SHA-256 starting `3e06622b` (the source of 0.1.7 plus the new prompt reading and the edit
  copy, with code for RTX 30, 40 and 50 as in 0.1.7; [BUILDING.md](../BUILDING.md)). The released `yskn.dll` of 0.2.0 (SHA-256
  starting `c995bb24`) adds the reader of 5-bit codes for the max-quality model; the GPU code of the first step is in it unchanged,
  function by function. The comparison: the `yskn.dll` of 0.1.7 (SHA-256
  starting `2d64c3b4`) with the 0.1.7 Python package.
* Python package: the checks on the GPU used the library of the first build step with a package that differed from the 0.2.0 package in its version
  strings (0.1.7 instead of 0.2.0). For some checks it also had the edit copy off by default (in those, the runs with the edit copy
  on turned it on through the package's `--edit-copy on` setting or with `YASAKANI_EDIT_COPY=on`), an earlier wording of the lines it
  prints for `--prefill new`, and an earlier form of the rule that leaves memory free for `--prefill new` on cards under 30,000 MiB.
  That rule acts only with
  `--prefill new` on such cards. The runs in "Cards under 30,000 MiB" below used the released rule.
* Default settings (`--prefill auto`, which is the new reading on the RTX 5090) unless said. Whether the edit copy was on or off is
  named where it matters.
* Input tok/s = prompt tokens / the time to read the prompt.

### The answers stay the same

* **Every position.** 46 cases (both models, prompts of 256 to 65,536 tokens), 589,088 positions: the predictions, the top 8 candidates
  with their FP32 scores, the first token, the committed state and the 16 next positions were the same as with 0.1.7. This comparison
  used a test build of the 0.2.0 engine: the library of the first build step does not export the entry it needs. That library was
  compared through the chat's own path (next point).
* **The chat's own path, library of the first build step (`3e06622b`).** 22 cases (first reads of 256 to 65,536 tokens, the three changed prompts below, thinking on,
  both models), 4 runs each: the token ids and the hash of the state were the same as with 0.1.7 in every run.
* **Conversations.** 35 conversations per model, one request at a time, with the edit copy off and again with it on: the same token ids
  as 0.1.7, before and after the check of the wide copy passes on the card. With the edit copy off they were also the same as the
  answers of 0.1.6 recorded for the 0.1.7 release.
* **`--prefill old`.** On the RTX 5090 it gave the token ids, the states, the number of saved states and the GPU memory of 0.1.7.
* **The code for RTX 30 and 40 cards**, run on the RTX 5090 with test builds (not on an RTX 30 or 40 card): the check of the wide copy
  passes on the card ran and opened widths (463 positions); passes of 64 rows were bit for bit equal to passes of 16 rows at 2,206
  positions; every position of an 8,192-token prompt was the same with the new reading, with `--prefill old` and with a test build of
  0.1.7.
* **The check on the card** is version 3 in 0.2.0. It also compares passes of 64 rows after position 4,096 (463 positions in all). A
  result kept by 0.1.7 is measured again once. First start on the RTX 5090, one start per version in the same run: "model ready" after
  28 s (quality model) and 27 s (fastest model); the released 0.1.7: 27 s and 26 s.

### Reading a prompt

Default settings, context 69,632, one request at a time, thinking off except in the rows marked "thinking on". Each run is the first
read of the prompt, with nothing reused. 2 runs per version, in the order 0.1.7, 0.2.0, 0.2.0, 0.1.7; the median of two runs is their
mean.

| Prompt (tokens) | Quality model, input tok/s, 0.1.7 → 0.2.0 | Time to read, 0.1.7 → 0.2.0 | Ratio | Fastest model, input tok/s, 0.1.7 → 0.2.0 | Ratio |
|---|---|---|---|---|---|
| 256 | 2,728 → 2,846 | 93.8 → 89.9 ms | 1.04 | 2,906 → 3,020 | 1.04 |
| 2,048 | 4,398 → 5,007 | 465.6 → 409.1 ms | 1.14 | 4,434 → 4,959 | 1.12 |
| 8,192 | 4,248 → 5,153 | 1.929 → 1.590 s | 1.21 | 4,259 → 5,102 | 1.20 |
| 32,768 | 3,774 → 4,647 | 8.683 → 7.051 s | 1.23 | 3,774 → 4,601 | 1.22 |
| 65,536 | 3,288 → 4,081 | 19.93 → 16.06 s | 1.24 | 3,277 → 4,051 | 1.24 |
| 8,192, thinking on | 4,223 → 5,128 | 1.940 → 1.597 s | 1.21 | 4,210 → 5,101 | 1.21 |
| 32,768, thinking on | 3,763 → 4,703 | 8.707 → 6.968 s | 1.25 | 3,744 → 4,660 | 1.24 |

A known prompt of 32,768 tokens, changed at 25, 50 or 75 % of its length and read again (same conditions, thinking off). 0.1.7 read it
again from the start: its saved states lie near the end of a prompt ([TECHNOLOGY.md](TECHNOLOGY.md), chapter 8), after these changes.
0.2.0 starts at the last state it saved inside the first read before the change:

| Change at | Quality model, 0.1.7 → 0.2.0 | Ratio | Tokens not read again | Fastest model, 0.1.7 → 0.2.0 | Ratio |
|---|---|---|---|---|---|
| 25 % | 8.701 → 5.776 s | 1.51 | 6,144 | 8.725 → 5.840 s | 1.49 |
| 50 % | 8.702 → 4.238 s | 2.05 | 14,336 | 8.696 → 4.260 s | 2.04 |
| 75 % | 8.707 → 2.070 s | 4.21 | 24,576 | 8.732 → 2.074 s | 4.21 |

Long prompts, quality model, context 262,144, default settings, thinking off, one run per version, the first read with nothing reused:
131,072 tokens in 50.35 s with 0.1.7 and 42.07 s with 0.2.0 (1.20 times as fast; 2,603 → 3,116 input tok/s); 262,016 tokens in
141.78 s and 123.45 s (1.15 times; 1,848 → 2,122 input tok/s). The token ids and the state were the same as with 0.1.7. The peak GPU
memory above the level before the start was 22,218 MiB with 0.1.7 and 23,595 MiB with 0.2.0 (the card showed 24,220 MiB in use at the
peak).

### GPU memory

* The new reading makes a work area in GPU memory at the first long prompt and keeps it until the model is closed. RTX 5090, default
  settings, context 69,632, the peak while reading prompts of 8,192, 32,768 and 65,536 tokens, against 0.1.7 in the same run: 1,385 to
  1,388 MiB higher with the quality model, 1,476 to 1,479 MiB higher with the fastest model.
* After the model is loaded and before the first long prompt the difference is about 570 MiB (above the level before the start: quality
  model 18,051 → 18,621 MiB, fastest model 15,887 → 16,457 MiB).
* The engine makes the area only when the GPU has that much free and 1 GiB more. Otherwise it prints
  `[q35_layer] capacity fallback; no context reduction` on stderr once and, until the model is closed, reads prompts pass by pass
  without the work area (the other changes of 0.2.0 stay on, and the output is the same). This is not an error.

### Cards under 30,000 MiB

We have no such card. The runs below were made on the RTX 5090, shown to the package as a smaller card and, where said, with another
process holding GPU memory so that only the free memory of a smaller card was left. They are not measurements of an RTX 30 or 40 card
or of a 16 GB or 24 GB card. A prompt of 32,768 tokens, thinking off, one run per case, all cases measured one after another with the
released package rule (times from different runs are not compared: other work was running on the PC).

* **The default (`--prefill auto`) is the reading of 0.1.7.** Shown as a 24,564 MiB card (quality model): the peak GPU memory was within
  9 MiB of 0.1.7, the output was the same, and the prompt took 9.04 s (0.1.7: 9.00 s). Shown as a 16,384 MiB card (fastest model):
  within 9 MiB, the same output, 9.05 s (0.1.7: 9.02 s). An earlier run of the default (one run each) also found the same token ids, the
  same state and the same number of saved states as 0.1.7.
* **`--prefill new` on such a card is experimental and not the default.** With it the package leaves 1,800 MiB more free when it chooses
  the context, and says so in one line. When that would cost more than half of the context, it does not, says so, and the engine decides
  with its own check. The output was the same as with 0.1.7 in every run.
* **Set up as a 24 GB card** (quality model): the package chose a context of 229,376 instead of 262,144 and printed the line about the
  1,800 MiB; the prompt was read in 7.53 s (1.20 times as fast). With another process holding GPU memory so that only the free memory of
  a 24 GB card was left (24,067 MiB free before the start), the engine made its work area in full and read the prompt in 7.56 s. With
  700 MiB less free it found no room, printed `[q35_layer] capacity fallback; no context reduction` and read the prompt without the work area,
  in 8.49 s.
* **Set up as a 16 GB card** (fastest model): the 1,800 MiB would have cost more than half of the context, so the context stayed 98,304
  and the package said so. With only the free memory of a 16 GB card left (15,888 MiB free before the start) the engine found no room and
  read the prompt without the work area (8.45 s; 0.1.7: 9.02 s). So at the context the package chooses, a 16 GB card does not use the new reading
  even with `--prefill new`. A smaller `--max-ctx` leaves room for it; that has not been measured.
* **Not measured:** any real card under 30,000 MiB (RTX 3090, 4090 or a 16 GB card). How much free memory the driver reports differs
  between PCs: on our PC CUDA reported 400 to 600 MiB less than nvidia-smi. So we do not say that `--prefill new` uses the new reading
  on a given 24 GB card.

### Edit copy

The three tasks of `yasakani bench --edit` (code edit, JSONL edit, long JSONL edit) and two rename tasks. Context 32,768, temperature
1.0, thinking off, one request at a time. 2 runs with the edit copy off and 2 with it on per model, in the order off, on, on, off; the
values are the mean of the 2 runs. The token ids and the state were the same in all 4 runs of every task. tok/s:

| Task | Quality model, off | on | Ratio | Fastest model, off | on | Ratio |
|---|---|---|---|---|---|---|
| Code edit (`edit_code`) | 2,040.1 | 2,209.0 | 1.08 | 2,048.1 | 2,163.7 | 1.06 |
| JSONL edit (`edit_jsonl`) | 2,292.2 | 2,309.3 | 1.01 | 2,284.5 | 2,286.6 | 1.00 |
| Long JSONL edit (`edit_jsonl_long`) | 2,168.7 | 2,186.9 | 1.01 | 2,165.2 | 2,162.3 | 1.00 |
| JSONL key renamed in every line | 1,151.4 | 2,039.8 | 1.77 | 1,244.9 | 2,009.3 | 1.61 |
| SQL column renamed in every view | 1,168.5 | 2,101.0 | 1.80 | 1,262.7 | 2,025.2 | 1.60 |

* The two rename tasks are not part of `yasakani bench --edit`, and their prompt files are not in this release. JSONL: 80 lines of four
  fields each; the request is to rename one key in every line and return the whole file. SQL: 50 views; the request is to rename one
  column in every view and return all of them. In both the first 1,024 tokens of the answer are timed. Without the edit copy the copy
  passes cannot be used on these two tasks at all (every line differs from the input). With it the model needed 25 to 27 passes instead
  of 66 to 68 for the 1,024 tokens.
* The edit copy is on by default in 0.2.0 (`--edit-copy off` or `YASAKANI_EDIT_COPY=off` turns it off).
* The edit copy acts when one request is generated at a time. The shared passes of `serve --parallel N` with several requests running
  do not use it.

### Speed tables unchanged

The 15 tasks of the speed tables (the 12 published prompts and the 3 own tasks) with their sampling settings (thinking off, temperature
1.0, top-p 0.95, top-k 20), one request at a time. One uncounted pass of all tasks first, then 3 runs per version; engine tok/s summed
over all tasks, against 0.1.7. The token ids were the same, 15 of 15 in every run.

| Setting | Quality model | Fastest model |
|---|---|---|
| Edit copy on (the default) | +0.37 % | +0.45 % |
| Edit copy on, `--parallel 4` with one request at a time | +0.32 % | +0.50 % |
| Edit copy off | +0.15 % (621.5 → 622.4 tok/s) | −0.21 % (718.3 → 716.8 tok/s) |
| Edit copy off, `--parallel 4` with one request at a time | +0.10 % | −0.09 % |

0.2.0 does not change the speed of generation, and the edit copy does not speed up these tasks beyond noise. Only reading a prompt and
edits that repeat a replacement get faster. The rows of the speed tables were not measured again.

### Several requests at once

`serve --parallel N` (experimental), fastest model, run with the edit copy on (the default) and again with it off. Either way, no
compared request differed from the same conversation sent alone, in requests that join and leave (`--parallel 4` and `8`, 123
requests), cancellation (21) and engine failures (10).
A 30-minute mixed run with tools and images (`--parallel 8`):

| | Requests | The same | Read another way, same output | Not sent | Different | Server GPU memory |
|---|---|---|---|---|---|---|
| Edit copy on (default) | 5,473 | 4,293 | 1,157 | 23 | 0 | +6.0 MiB |
| Edit copy off | 5,573 | 4,364 | 1,185 | 24 | 0 | +6.0 MiB |

No request stuck in either run.
The shared passes of several requests do not use the edit copy, but a request that runs alone on the server (also with
`--parallel N`, and every request with images) does.

With `--parallel 4 --max-ctx 16384` on the RTX 5090 the engine made its work area and used the new reading. When `--parallel N` chooses
the contexts itself, they take the free GPU memory. The engine may then find no room and read prompts without the work area. This has not been
measured.

### Not measured

* GPUs other than the RTX 5090, by us. The code for RTX 30 and 40 cards ran on the RTX 5090 only (test builds).
* `--prefill new` on a real card under 30,000 MiB.
* `serve --parallel N` with contexts it chooses itself, with the new reading. The quality model with several requests at once.
* Linux: the engine library compiles and links (WSL, Ubuntu 24.04, CUDA 13.1, code for RTX 30, 40 and 50). Nothing was run on Linux.
* A first installation with `START.cmd` from GitHub, which cannot run before the release.
* The thinking-on speed table.

<a name="max-quality-model"></a>
## 0.2.0: the max-quality model (added for 0.2.0)

The max-quality model is the same Qwen3.8-27B as the quality model, converted with more bits. Measured on November 20, 2026 on the RTX
5090 (32 GB) of the other measurements, Windows 11, one request at a time, with the default settings and the Python package of 0.2.0. The
engine was a test build that reads 5-bit codes; its GPU code for them is the code of the 0.2.0 library. The model needs YASAKANI 0.2.0
or newer; earlier versions stop with an error when they open its 5-bit codes. How the codes work:
[TECHNOLOGY.md](TECHNOLOGY.md), 3.1; the file format: [FORMAT.md](FORMAT.md).

### Files

| | quality model | max-quality model |
|---|---|---|
| the 400 matrices of the body | 288 at 4 bits, 112 at 3 bits per weight | 288 at 5 bits, 112 at 4 bits per weight ([`bits_max_quality.json`](../tools/convert/data/bits_max_quality.json)) |
| input embedding table | 3 bits | 4 bits |
| output matrix | 4 bits | 5 bits |
| weights file | 12.37 GB | 15.72 GB (15,723,962,368 bytes) |
| draft model and its output head | 2.58 GB | the same files |

### Closeness to the original

The method of [Quality on thinking text](#quality-on-thinking-text): the same 20 windows (20,460 positions) and the same BF16 reference.

| Engine / model | File size, GB | KV cache | KL on thinking text↓ | KL, median | KL, 99th percentile | Top-1 agreement↑ |
|---|---|---|---|---|---|---|
| YASAKANI quality model | 12.37 | KV5 (default) | 0.0126 | 0.0036 | 0.1035 | 95.35% |
| YASAKANI max-quality model | 15.72 | KV5 (default) | 0.0040 | 0.0012 | 0.0310 | 97.40% |
| llama.cpp, Unsloth UD-Q4_K_XL | 17.31* | FP16 | 0.0041 | 0.0011 | 0.0333 | 97.36% |
| llama.cpp, Q4_K_M | 17.20* | FP16 | 0.0073 | 0.0021 | 0.0587 | 96.76% |
| llama.cpp, Q3_K_L | 13.88* | FP16 | 0.0319 | 0.0091 | 0.2697 | 92.91% |
| llama.cpp, Q3_K_M | 13.17* | FP16 | 0.0427 | 0.0126 | 0.3463 | 91.78% |
| llama.cpp, Q3_K_S | 12.50* | FP16 | 0.0474 | 0.0140 | 0.3856 | 91.54% |

* The max-quality model's KL is 0.003975, 0.32 times the quality model's 0.012591. The quality model, measured again in the same way
  on November 20, gave the value of November 14 to every digit.
* The llama.cpp rows are GGUF files of Qwen3.8-27B, measured with llama.cpp b11700 and an FP16 KV cache: Q4_K_M on November 19, 2026,
  the other four on November 20, 2026. Sizes marked * are the main model without the auxiliary layers; the whole files are 17.66 GB
  (UD-Q4_K_XL), 17.44 GB (Q4_K_M), 14.12 GB (Q3_K_L), 13.40 GB (Q3_K_M) and 12.74 GB (Q3_K_S). In the same runs the Unsloth UD-IQ3_S
  file gave the KL and top-1 agreement of its published record again. The records of these runs are not in the repository. KV5 raises the KL of the quality
  model by about 0.0004 against an FP16 cache ([above](#the-released-engine-added-november-14-2026)), so this condition does not favour
  the YASAKANI rows. Read the rows as whole configurations (weights, KV cache and arithmetic), as in the table above.
* With these 20 windows the max-quality model has a lower KL than Q4_K_M and a smaller file; its top-1 agreement is 0.64 points
  higher. Against Unsloth UD-Q4_K_XL the KL and the top-1 agreement are about the same (0.0040 and 0.0041; 97.40% and 97.36%), and
  the file is 1.58 GB smaller. We have not checked whether these gaps hold beyond these 20 windows. To run as shipped, the
  max-quality model also needs the draft model (2.58 GB).
* Thinking text only. We have not measured general text, Japanese or code this way, nor the rate of correct answers on tasks.

### Speed

Against the quality model, same PC, default settings, one request at a time, loaded twice in turn (quality, max-quality, quality,
max-quality). `yasakani bench`: 512 tokens, greedy, the median of 6 runs per task (3 per load), and the mean of the 4 tasks. Edits
(`yasakani bench --edit`): thinking off, the median of 6 runs. First read: nothing reused, the median of 4 runs.

| Task | quality model | max-quality model | Ratio |
|---|---|---|---|
| bench, thinking off: mean of 4 tasks (tok/s) | 439.3 | 403.4 | 0.92 |
| explanation / code / story / proof | 359.4 / 614.2 / 238.9 / 544.7 | 381.0 / 538.2 / 199.2 / 495.1 | 1.06 / 0.88 / 0.83 / 0.91 |
| bench, thinking on: mean of 4 tasks (tok/s) | 392.4 | 317.9 | 0.81 |
| explanation / code / story / proof | 374.9 / 474.8 / 247.7 / 472.2 | 344.8 / 335.1 / 239.7 / 352.1 | 0.92 / 0.71 / 0.97 / 0.75 |
| code edit (tok/s) | 2,149.2 | 2,123.2 | 0.99 |
| JSONL edit (tok/s) | 2,335.8 | 2,267.6 | 0.97 |
| long JSONL edit (tok/s) | 2,157.5 | 2,102.7 | 0.97 |
| first read of 8,192 tokens (input tok/s) | 5,174 | 5,118 | 0.99 |
| first read of 32,768 tokens (input tok/s) | 4,739 | 4,719 | 1.00 |

Reading a prompt and the edits run at about the speed of the quality model. Plain generation runs at about 0.8 to 0.9 times its speed.

### GPU memory and context

* GPU memory (nvidia-smi, first load): 25,977 MiB after loading (quality model: 22,795 MiB), at most 26,821 MiB while reading 32,768
  tokens and generating 2,048 (quality model: 23,637 MiB). Context 262,144 on the RTX 5090 with both models.
* 24 GB cards, by the package's own rule (`python/yasakani/gpu.py`) and not checked on such a card: a context of 163,840 tokens on a
  24,564 MiB card with 500 MiB in use by the desktop, 196,608 with nothing else on the GPU. The quality model gets 262,144 by the same rule.
* 16 GB cards: the max-quality model does not fit (it needs about 19,268 MiB with a context of 16,384). The quickstart offers it only on
  cards with 24 GB or more.

### Checks

* **The 5-bit code paths.** We wrote copies of the quality model in which its matrices are stored in the 5-bit form (and its embedding
  table in the 4-bit form) with the same values. On the RTX 5090 they gave the same tokens as the quality model: greedy 200 tokens with
  look-ahead on and off, 32 tokens after an 8,192-token prompt (new reading and the reading of 0.1.7), the three edit tasks, and the
  scores at the first position. The copies of the output matrix and of the embedding table also gave the same 200 sampled tokens with
  thinking on and the same tokens in the four bench tasks.
* **The code for RTX 30 and 40 cards**, run on the RTX 5090 with test builds for compute capability 8.6 only and 8.9 only (not on an
  RTX 30 or 40 card): the copies of the body matrices and of the output matrix gave the same tokens and scores as the quality model with both builds (the copy of the embedding table was checked with the RTX 5090 code only). The max-quality model ran
  without errors, gave the same tokens with look-ahead on and off, and its passes of 64 rows agreed with passes of 16 rows; the check of
  the wide copy passes opened 32, 48 and 64 rows.
* **The released library.** With the `yskn.dll` of 0.2.0 (SHA-256 starting `c995bb24`), the copies of the output matrix and of the
  body matrices again gave the same tokens as the quality model on the RTX 5090 (greedy 200 tokens with look-ahead on and off, 32
  tokens after an 8,192-token prompt with both readings, the three edit tasks, the scores at the first position), and the max-quality
  model ran without errors.
* **Self-check.** `selfcheck.json` of the model folder was written with `yasakani selfcheck --write`; two checks against it passed
  (3 of 3, and the consistency check).
* **Several requests at once** (`serve --parallel N`, experimental): 123 requests joining and leaving (`--parallel 4` and `8`, and
  without the draft model's output head), 21 cancelled and 10 with a fault made on purpose. 0 outputs differed from the same conversations sent alone, and
  no request was left stuck. GPU memory at most 25.5 GB with `--parallel 4` and 29.2 GB with `--parallel 8`.

### Not measured

* Any card other than the RTX 5090, among them every 24 GB and 16 GB card.
* The KL on general text, Japanese or code; the rate of correct answers on tasks.
* The speed with several requests at once.

## Prefill speed and time-to-first-token (TTFT)

Decode speed tables above exclude prompt reading. For long-context workflows, prefill speed and time-to-first-token (TTFT) matter just as much.

### v0.6.0 Prefill Turbo (one RTX 5090, single request, cold prompt, no cached prefix)

#### Qwen3.8-27B quality model (`12.37 GB`, default `RotG4` 4-bit KV)

| Prompt length (tokens) | v0.5.0/0.5.2 pure prefill | **v0.6.0 pure prefill** | v0.5.0/0.5.2 end-to-end (`specx`) | **v0.6.0 end-to-end (`specx`)** | Greedy 32-tok match |
|---:|---:|---:|---:|---:|---|
| 2,048 | 0.434 s (4,722 tok/s) | **0.351 s (5,841 tok/s, 1.24×)** | 0.477 s (4,292 tok/s) | **0.363 s (5,638 tok/s, 1.31×)** | 32/32 |
| 8,192 | 1.543 s (5,311 tok/s) | **1.176 s (6,965 tok/s, 1.31×)** | 1.897 s (4,318 tok/s) | **1.391 s (5,889 tok/s, 1.36×)** | 32/32 |
| 32,768 | 7.232 s (4,531 tok/s) | **5.325 s (6,153 tok/s, 1.36×)** | 8.173 s (4,009 tok/s) | **5.836 s (5,615 tok/s, 1.40×)** | 32/32 |
| 65,536 | 17.307 s (3,787 tok/s) | **12.481 s (5,251 tok/s, 1.39×)** | 18.579 s (3,527 tok/s) | **12.991 s (5,045 tok/s, 1.43×)** | 32/32 |

#### Inkling-2 Mini quality model (`15.05 GB`, `--draft auto`, `RotG4-128` 4-bit KV)

| Prompt length (tokens) | v0.5.0/0.5.2 | **v0.6.0 default (`nvfp4_prefill=4`)** | **v0.6.0 2-plane (`YASAKANI_INK2_NVFP4_PLANES=2`)** |
|---:|---:|---:|---:|
| 512 | 0.393 s (1,303 tok/s) | **0.175 s (2,930 tok/s, 2.25×)** | **0.128 s (4,011 tok/s, 3.08×)** |
| 2,048 | 1.357 s (1,509 tok/s) | **0.581 s (3,526 tok/s, 2.34×)** | **0.421 s (4,867 tok/s, 3.22×)** |
| 8,192 | 5.274 s (1,553 tok/s) | **2.400 s (3,413 tok/s, 2.20×)** | **1.764 s (4,644 tok/s, 2.99×)** |
| 32,768 | 22.128 s (1,481 tok/s) | **10.838 s (3,023 tok/s, 2.04×)** | **8.321 s (3,938 tok/s, 2.66×)** |

* Core prefill speedups (`q35_g6_fast` 16-warp GEMM, WY Chunkwise-64 GDN, BF16 FA2 RotG4, Inkling-2 BF16 TC packed prefill & FlashAttention) apply across RTX 30, 40 and 50; ephemeral FP8 FA2 scratch applies on RTX 40 and 50; Inkling-2 NVFP4 prefill applies on RTX 50 (`sm_120a`). All numbers above were measured on one RTX 5090 only.

### Earlier v0.5.0 / v0.5.2 cold-prompt reference (one RTX 5090, Qwen3.8-27B quality)

| Prompt length (tokens) | Fast prefill (`--prefill new`, default on 32 GB) | Standard prefill (`--prefill old` / 16–24 GB auto) | Notes |
|---:|---:|---:|---|
| 468 | ~0.11 s | 0.14 s (~3,440 tok/s) | Interactive short turn |
| 2,028 | ~0.40 s | 0.47 s (~4,290 tok/s) | Typical code file |
| 8,192 | **1.58 s (5,174 tok/s)** | 1.98 s (~4,170 tok/s) | Multi-file edit context |
| 32,768 | **6.91 s (4,739 tok/s)** | 8.94 s (~3,710 tok/s) | Repository-scale prompt |
| 66,416 | — | 20.5 s (~3,240 tok/s) | Long transcript / logs |
| 132,876 | — | 51.8 s (~2,565 tok/s) | 128K-class document |
| 202,775 | — | 96.1 s (~2,110 tok/s) | Near-full 200K context |

* Repeated turns of the same conversation reuse the live KV/GDN state or pinned host snapshot (`snap=1`), reading only the new suffix tokens rather than the full prefix.
* Because Qwen3.8-27B uses trellis-quantized weights unpacked on the fly, cold prompt prefill is slower than dense FP8/BF16 Tensor-Core prefill on datacenter GPUs; this trade-off is what keeps a 27B model fast on a single consumer card.

## v0.6.0 Multi-GPU (`TP=2`), V100 (`sm_70`), and AMD RDNA 3/4 verification scope

* **2-GPU `TP=2` (`YSKN_DEVICES=0,1`)**: Verified live on one RTX 5090 using `YSKN_DEVICES=0,0` (same-GPU, P2P, and forced host-fallback paths). Qwen3.8-27B splits `LNORD` weights (`7.87 GB → 3.93 + 3.93 GB`) and RotG4 KV (`208 → 104 + 104 MiB`) exactly 50.0% / 50.0%, achieving `0.00e+00` logit difference vs `TP=1` (`M <= 64`), `49/49` exact `spec_generate64`, and full `yasakani selfcheck` PASS. Inkling-2 Mini splits weights (`18.90 GB → 10.36 + 10.36 GB`) and KV (`751.3 → 375.7 MiB` per GPU) 50.0% / 50.0% with 100% exact token match across all 5 test modes. Physical two-GPU PCs have not been tested by the developer yet.
* **NVIDIA V100 (`sm_70`, Volta)**: Verified by real CUDA 12.8 `sm_70` compilation + `ptxas`/`cuobjdump` ISA audit (Qwen3.8 `libyskn.so`: 73/73 Volta & TP=2 kernels at 0 B spills, `15,808 HMMA.884`, `5,120 IDP.4A`; Inkling-2 `libyskn_inkling2.so`: 17/17 kernels at 0 B spills, `1,792 HMMA.884`) and live virtual V100 (`YSKN_VOLTA_PATH=1`) & virtual 2×V100 (`YSKN_VOLTA_PATH=1 YSKN_DEVICES=0,0`) runs on RTX 5090 (Qwen3.8 `262,144`-ctx `selfcheck` PASS; Inkling-2 100% token-exact). Physical V100 hardware has not been tested by the developer yet.
* **AMD RDNA 3 (`gfx1100`) & RDNA 4 (`gfx1201`) experimental HIP kernels (`src/hip/`)**: Verified by real ROCm 6.4.1 `hipcc` dual-arch compilation (`40/40` Wave32 kernels at 0 B scratch spills, LDS ≤ 53.5 KB on both `gfx1100` and `gfx1201`, emitting `v_wmma_f32_16x16x16_f16` and `v_dot4_i32_iu8`) plus shared-source live math verification on RTX 5090 (`ALL_RDNA_SHARED_SOURCE_TESTS_PASS`). Physical Radeon GPUs and full `engine35` host-runtime HIP wiring have not been tested yet.

