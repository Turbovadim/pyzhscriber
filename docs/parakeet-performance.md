# Parakeet inference performance

November 15, 2026. Baseline: `1669514` (engine `6c7304e`). Measured with `parakeet-ultra-Q8_0.gguf` on native Metal, fresh session per recording, default threads and timestamps, using `examples/model_bench.rs` and `scripts/compare-bench.py`.

## Changes

1. **Few-row matmul kernel for encoder inputs up to 48 frames.** Metal's few-row MMA kernel handled at most 16 activation rows; above that it switched to `mul_mm`, which costs about three times as much for these Q8_0 weights at dictation lengths (96 chained 1024x4096 matmuls: 3.3 ms at 16 rows, 9.7 ms at 17). Encoder time doubled at about 1.3 s of audio. A new opt-in mul_mat hint, `GGML_HINT_SRC1_FEW_ROWS`, lets the MMA kernel tile up to 48 rows; beyond that `mul_mm` wins again. Only the Parakeet encoder graph sets the hint, so every other family keeps its kernel selection. This is the only change that is not bit-exact (see below).
2. **Q8_0 decoder weights stay Q8_0.** The predictor LSTM, joint projections and embedding were dequantized to fp32 at load: about 72 MB of copies, all read on every decoder step. Q8_0 weights now stay Q8_0, and a NEON kernel multiplies them by the fp32 activations directly. Unlike ggml's Q8_0 matmul, it does not quantize the activations, so only the summation order changes. The embedding is dequantized one row per step. Other weight types keep the fp32 path.
3. **Fused decoder steps.** Each LSTM layer step (both gate matvecs, bias, activations and cell update) is one custom op split by hidden unit, and the joint network is two ops instead of six. The fused ops reuse ggml-cpu's activation definitions and operation order.
4. **Batched token confidences.** The TDT entropy confidence over all 8,193 logits ran serially for every emitted token. Tokens now queue their logits and are scored up to 64 at a time on the decoder pool with the same function.
5. **32-bit index math in Metal's direct `conv_2d`.** The kernel decomposed every output index with 64-bit division and built every tap's byte offset with 64-bit multiplies, both emulated on the GPU. When the output count and buffer extents fit in 32 bits the same arithmetic now runs in 32 bits. The pre-encode conv0 (1 to 256 channels) drops from 0.76 to 0.19 ms for 2.4 s of audio and from 3.2 to 0.7 ms for 9.6 s. Only Parakeet uses this op in this engine.
6. **Copy instead of a 1x1 im2col.** The kestrel pre-encode runs its two pointwise convs through `conv_2d_f32`, whose im2col only transposes the input for a 1x1 kernel but launches one GPU thread per output pixel. A permuted `ggml_cont` produces the same bytes. Only kestrel-masked Parakeet models reach this helper.
7. **Faster Metal concurrency reorder.** When the scheduler splits a graph, Metal reorders nodes for concurrency. Each check recomputed the nodes' memory ranges and scanned source ranges that cannot conflict with a source. Ranges are now computed once per node and sources and destinations are stored apart. The predicate is unchanged and the reordered node sequence is identical for Parakeet ultra and unified-en, GigaAM, Whisper and Qwen3. Per encoder run it drops from 0.75 to 0.39 ms on parakeet-ultra and from 1.71 to 0.89 ms on unified-en; the other families gain a little too.

Changes 2 to 7 leave the transcripts unchanged. A build with changes 2 to 4 only matches baseline text, language and segments on all 965 parakeet-ultra clips below. All 5,644 token confidences on the 300-clip manifest are bit-identical before and after each of changes 4, 5 and 6, and adding 5, 6 and 7 changed none of the 965 results for either model.

Shared code touched: `ggml/include/ggml.h` (the new hint value), `ggml-metal-common.cpp` (the row limit when the hint is set), `ggml-metal/kernels/conv.metal` (bit-identical), the concurrency reorder in `ggml-metal-common.cpp` (identical node order) and `conformer/conformer.cpp` (`conv_2d_f32`, bit-identical, Parakeet kestrel only). Every other backend compares the hint field only with `GGML_HINT_SRC0_IS_HADAMARD`, so the new value is inert there. No mel, session or Rust code changed.

## Results

Other agents shared the machine, so runs of whole manifests drifted by up to 2.5x within minutes. The numbers below therefore interleave finely: the 300-clip manifest is split into 30 chunks of 10 clips, each run with an excluded warmup clip, in baseline/candidate/candidate/baseline order per chunk (the second pass reversed it). Each clip's latency is the mean of its two runs per build. In both passes the baseline was close to the reference baseline report (30.42 ms median, 59.34 ms p90).

| parakeet-ultra, 300 clips | Baseline | Candidate |
| --- | ---: | ---: |
| Median latency, pass 1 | 31.57 ms | 22.99 ms (-27.2%) |
| p90 latency, pass 1 | 61.88 ms | 49.00 ms (-20.8%) |
| Median latency, pass 2 | 31.37 ms | 23.37 ms (-25.5%) |
| p90 latency, pass 2 | 58.27 ms | 48.01 ms (-17.6%) |
| Clips faster, pass 1 / pass 2 | | 297/300, 300/300 |
| Median encoder, pass 1 | 23.11 ms | 17.71 ms |
| Median decoder, pass 1 | 6.07 ms | 3.19 ms |
| Median model load, pass 1 / pass 2 | 71.7 / 76.7 ms | 66.5 / 70.4 ms |

parakeet-unified-en-0.6b, the default English route (same code, RNN-T head, no kestrel masking), with `--language en` as the app passes it: median 33.75 ms to 26.26 ms (-22.2%), p90 60.21 ms to 54.19 ms (-10.0%), faster on 297/300 clips.

Encoder compute by encoder length for change 1 alone (frames are 80 ms; `TRANSCRIBE_PERF_DEBUG=all`):

| Frames | Baseline median | Candidate median |
| --- | ---: | ---: |
| up to 15 | 9.4 ms | 8.1 ms |
| 16 to 24 | 22.0 ms | 13.4 ms |
| 25 to 32 | 22.9 ms | 15.0 ms |
| 33 to 40 | 23.0 ms | 18.6 ms |
| 41 to 48 | 24.8 ms | 20.1 ms |
| above 48 | unchanged | unchanged |

Decoder on 60 clips, runs taken back to back: predictor 221 to 117 microseconds per emitted token, joint 132 to 85 microseconds per iteration, confidence 31.4 to 10.0 ms in total.

Memory, 300-clip manifest with external 50 ms `proc_pid_rusage` sampling over 12 runs per build: peak physical footprint 279 to 291 MiB before, 184 to 211 MiB after. Footprint right after load fell from about 222 MiB to 127 MiB.

## Output agreement

| Set | parakeet-ultra | unified-en |
| --- | ---: | ---: |
| 300-clip manifest | 300/300 identical | 300/300 identical |
| 965 clips (every third recording) | 957/965 identical | 962/965 identical |

All 11 differing clips come from change 1: each one matches baseline in a build without it. They are about 14 to 34 frames long: 9 differ by one or two words, mostly ambiguous or code-switched words, and 2 only in segment timing. `mul_mm` rounds activations to f16, while the MMA kernel keeps them in f32, as baseline already did for inputs of 16 frames or fewer.

As a higher-precision reference, the F32 models ran on the CPU backend (fp32 matmuls, fp32 attention K/V). On the 7 parakeet-ultra clips with text differences the baseline had 5 word edits against that reference and the candidate 1; on 200 random other clips both had 6. For unified-en the 3 differing clips tied (1 edit each; on the timing-only clip the baseline matched the reference) and 200 random clips tied at 3 edits. The local recordings have no verified transcripts, so this shows agreement with a more precise computation, not WER. If exact output parity matters more than the speedup, drop commit `63e01b4`; nothing after it depends on it.

Other families with the final build, baseline against candidate: Whisper large-v3-turbo and Qwen3-ASR 1.7B 60/60 identical; GigaAM v3 E2E-CTC (default Russian route) 300/300 identical, including token timestamps.

## Not done

- `mul_mm` above 48 rows is latency bound: few threadgroups, each looping over all of K. A two-way K split measured 18% faster on the 1024x4096 matmuls. A split-K tensor kernel would help clips longer than 4 s and p90.
- Session setup still costs about 1.3 ms per recording: graph splitting (now about 0.6 ms) and buffer allocation (0.4 to 0.7 ms). Fresh sessions per dictation repeat it.
- The first recording compiles about 28 Metal pipelines (about 18 ms). The app preloads models off the critical path, so an opt-in warmup at preload would hide that.
- The decoder still creates and joins its thread pool per decode call (about 0.1 ms to build, most of the remaining 0.3 ms to tear down). A model-owned pool would save that but keep idle threads alive in the app.
- `tests/whisper-native/mmap.cpp` and `tests/canary-native/conformer.cpp` no longer compile against the merged 0.4.2 engine (`transcribe-weights-mmap.h` and `rel_shift_view` are gone); this predates these changes.
