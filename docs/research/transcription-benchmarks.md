# Local transcription measurements

The standalone CPU pipeline uses Whisper large-v3-turbo FP32 with beam size
five, Silero voice activity detection (VAD), Wav2Vec2 FP32 emissions with native
CTC word alignment, and Nemotron INT8 diarization. See the
[model bundle manifest](../../src/cutto_local_transcript/data/local-speech-manifest.json)
for the pinned revision and file digests.

The tables report aggregate results from two short human-annotated fixtures and
earlier experiments. Recordings, annotations, transcripts and raw results stay
private. Redistribution rights for both the Russian and English references
remain unverified.

## Standalone CLI on macOS

On December 4, 2026, revision `a0678c2` ran one fresh `transcribe` process per
fixture on a MacBook Pro with an M3 Pro, 12 logical CPUs and 18 GiB RAM, using
ONNX Runtime 1.32.0. Both runs checked the local model bundle and decoded the
16 kHz mono FLAC. Wall time also includes model loading, inference and JSON
output. The scoring pass and a separate run of the same decode/VAD path to
count the unpadded input seconds and chunks were outside this wall time.

| Input | Audio | Whisper input | Chunks | CLI wall | Mean / peak process CPU | Sampled peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RU | 119.59 s | 119.04 s (99.5%) | 5 | 46.26 s | 687% / 873% | 5.90 GiB |
| EN | 157.17 s | 152.41 s (97.0%) | 8 | 51.93 s | 725% / 878% | 6.30 GiB |

The process had a nine-thread inference budget, calculated as 80% of the
available logical CPUs rounded down, with a minimum of one. macOS `ps` sampled
the transcriber process every 0.5 s and uses 100% per logical CPU. The measured
peaks represent about 73% of the host's 12 logical CPUs by that convention.
These are sampled process figures. They do not measure all child or system
activity, simultaneous invocations, temperature, or desktop responsiveness.
Windows and sustained CPU behavior for this standalone revision remain unmeasured.

### Accuracy on the two annotated fixtures

| Input and pipeline | WER | Boundary P50 / P90 | Boundary coverage | Exact-word speaker accuracy |
| --- | ---: | ---: | ---: | ---: |
| RU standalone CLI, Dec 4 | 25.48% | 30.41 / 108.77 ms | 616 / 826 (74.58%) | 93.91% |
| RU Torch-free ONNX prototype, Nov 6 | 25.48% | 30.41 / 108.77 ms | 616 / 826 (74.58%) | 93.91% |
| RU ElevenLabs Scribe v2, Nov 6 | 15.14% | 34 / 95 ms | 84.5% | 99.2% |
| EN standalone CLI, Dec 4 | 22.64% | 34.40 / 106.20 ms | 662 / 832 (79.57%) | 96.42% |
| EN Torch-free ONNX prototype, Nov 6 | 22.64% | 34.40 / 106.20 ms | 662 / 832 (79.57%) | 96.42% |
| EN ElevenLabs Scribe v2, Nov 6 | 16.98% | 33 / 92 ms | 88.2% | 100.0% |

There were 416 reference tokens in RU and 424 in EN. Scribe v2 recognized more
reference tokens on both clips in its single historical run. Boundary
percentiles and word speaker accuracy only score exact lexical matches, which
can be different words across systems. Boundary coverage includes missed and
substituted words in the denominator. The identical aggregate scores for the
two local implementations establish a regression check on these clips. These
samples are too small to estimate typical accuracy or performance by language.

The November prototype's strict diarization error rate (DER, zero collar,
overlap included) was 4.92% on RU and 12.57% on EN. Missed speech and extra
speech activity accounted for most of the error. This used continuous model
turns against human word and filled-pause intervals. The current CLI outputs
word-level labels, and the December scores above measure those labels. No
current time-based DER was measured. Cloud word intervals and model speech
activity have different coverage policies.

To measure your own clips, use the [CLI setup](../../README.md#setup) and the
[speech scorer](../transcription/scoring.md). Record the revision, CPU and
thread count, duration, VAD chunk count and total input duration, and the
start/end points of wall-time and memory measurement. Keep annotations
independent of the models being compared. Use shareable or synthetic media
for published runs.

### Algorithm 2 on macOS

On December 4, 2026, module 0.1.1 (algorithm 2, revision `b549fca`) ran the
same two annotated fixtures. The full CLI runs took 50.49 s for RU and
55.17 s for EN. Whisper received the same speech chunks. WER, boundary
coverage and word speaker labels matched the standalone baseline above.
These single runs do not isolate the cost of the algorithm change.

The Russian run flagged one word end and shortened it, moving mean absolute
boundary error from 84.14 to 82.50 ms. The English run flagged one word end
and preserved its original interval. Median and P90 boundary errors matched
the baseline for both fixtures.

### Algorithm 3 on macOS

On December 4, 2026, module 0.1.2 (algorithm 3) ran the same two annotated
fixtures. Word text, timestamps, speaker labels and scorer results matched
module 0.1.0 on each fixture. Each transcript added one `end_doubtful` flag.
The full CLI runs took 75.46 s for RU and 57.48 s for EN. A short validation
ran concurrently with the Russian benchmark, so that timing reflects the
combined workload.

## Why this configuration

**Whisper size and search.** On November 6, a fresh same-host comparison used
the CPU FP32 ONNX beam-five route with eight threads for all three sizes. VAD,
word alignment, diarization and scoring were shared. Whole-process timings
also included imports, model loading, scoring and artifact I/O.

| Whisper model | WER, RU / EN | Whole process, RU / EN |
| --- | ---: | ---: |
| small | 28.12% / 32.78% | 32.05 / 31.34 s |
| medium | 28.37% / 32.55% | 62.37 / 61.64 s |
| large-v3-turbo | 25.48% / 22.64% | 46.21 / 59.36 s |

The smaller model improved speed and memory use. Medium took longer than
Turbo on both clips and had higher WER. A separate fixed-feature test of the
FP32 export improved WER from 26.20% to 23.32% (RU) and from 23.82% to 22.88%
(EN) when beam size increased from one to five. The early greedy INT8 ONNX
comparison had higher WER and also changed VAD and decoding, so the difference
cannot be assigned to the runtime or precision alone.

**FP32 word alignment.** With fixed ASR text, crops and the same Wav2Vec2
checkpoint, ONNX FP32 reproduced Torch word text, boundaries and speaker
labels on both clips. INT8 reduced model size and kept median timing close,
but individual boundary shifts versus Torch reached 360 ms (RU) and 1,124 ms
(EN). The high-percentile boundary errors can hide harmful shifts at individual
cuts. The native CTC helper later removed the Torch postprocessing dependency.

**Diarization.** On November 6, Community-1 took 711 s of a 1,003 s
WhisperX CPU run on seven clips totaling 1,170 s. An early Nemotron Metal
substitution cut the whole run to 341 s and reduced speaker confusion on the
synthetic clips, while increasing extra speech activity and total DER against
the provisional references. That timing includes a change of device and
diarizer. In the selected ONNX CPU pipeline, Nemotron inference on the two
short fixtures took about one second each, excluding model load. Whisper
dominated the November CPU stage timings.

**Apple acceleration.** A November 5 MLX FP16/Metal test did ASR with native
word times in 9.64–10.00 s on a separate 180 s clip, with greedy decoding and
without diarization. Torch MPS shortened a separate alignment stage from 8.59
to 2.99 s with equal boundaries. On November 7, a fixed-shape English
Wav2Vec2 graph ran on the M3 Pro GPU through CoreML. Warm calls took
0.185–0.282 s, versus 0.662–0.746 s for the original dynamic CPU graph, with
the same final word times. The first session setup took 69.61 s. Dynamic
English compilation failed and the Russian shape-fixed trial timed out.
The Whisper export either ran on CPU, failed compilation or took 43.69 s for
one CoreML call versus about 5 s on CPU. These separate stage experiments
leave whole-pipeline accelerator speed, word accuracy and packaging open.
CPU is the validated baseline.

## Earlier performance across hosts

December 1, 2026 used the same model bundle in the earlier integrated harness,
with ONNX Runtime 1.31.0 and eight threads. These are means of two short
runs per fixture, covering extraction, preparation, model verification,
transcription and cache work. They are a different wall-time measure from the
standalone CLI and cannot isolate a runtime or thread-count speedup.

| Host | RU 119.59 s | EN 157.17 s |
| --- | ---: | ---: |
| MacBook Pro M3 Pro | 67.26 s | 73.68 s |
| Windows Core i3-13100 | 94.30 s | 106.67 s |
| MacBook Air M2 | 142.51 s | 157.89 s |

Whisper processing windows covered 119.04 s and 152.41 s respectively. All
three hosts reproduced the short word results, though raw diarization turns
varied between macOS and Windows. The Air's second runs took 44% (RU) and
54% (EN) longer. A longer Air run was stopped after heating was observed.
These runs did not isolate throttling from swap or background load.

The same harness compared 478.37 s of dense audio with 868.37 s after adding
pauses. Common preparation and Silero reduced both to about 477 s across
20 Whisper chunks each. Wall time was 216 / 225 s on the M3 Pro and
353 / 315 s on Windows, for dense / paused audio respectively. Input duration
alone obscures how much audio the model actually saw.

The December 2 stress test processed three podcast tracks serially on each
host. Of 26,064.98 s of source audio (7 h 14 min), 9,400.85 s (36.1%) reached
Whisper, with per-track shares of roughly 84%, 16% and 9%. Summed track wall
time was 4,707.80 s (1 h 18 min) on the M3 Pro and 7,021.39 s (1 h 57 min)
on Windows. Both machines showed stable sampled generation time per chunk
on the densest track. Windows was observed near 95% CPU and 6 GiB process
memory, with intermittent responsiveness in its monitoring panel. This older
run predates the standalone thread budget and measures a sparse multitrack
workload, so its source-audio throughput does not predict dense speech.

## Uncertain word ends

CTC can attribute a following filler or other vocalization to the preceding
word and extend its end. On December 3, an exploratory Torch Whisper attention
pass on existing ASR text considered words at least 800 ms long, with the word
and nearby tokens in agreement, onset delta at most 100 ms, text probability
at least 0.90 and a proposed end reduction of at least 200 ms. The experimental
shortening kept a 120 ms margin. These thresholds describe the experiment.

On one human-annotated RU clip, the padded variant shortened eight ends and
reduced end-only P90 absolute error from 230.0 to 143.5 ms across 308 matched
ends. The separate attention inference took 16.22 s alongside a 79.49 s
baseline that included ASR, alignment and diarization. A blind listen to 11
pairs across six recordings favored the shortened version in ten pairs and
rated one pair equal. Other examples showed a risk of shortening the spoken
word itself.

The rule marked 96 of 3,632 words (2.64%) in a sample of short windows across
recordings, including 78 of 2,526 (3.09%) in the Russian podcast tracks and 15
of 442 (3.39%) in other Russian clips. A separate English podcast sample had
1 of 381 (0.26%) and added 26.39 s for the second pass on 216 s of audio.
These are observed rule trigger rates for those samples. They do not estimate
the frequency of alignment errors or a language-level effect.

The standalone CLI in 0.1.1 flagged words that spanned a gap between padded
Silero speech regions with `end_doubtful` under the
[v1 contract](../transcription/README.md#transcript-json). It shortened an end
when frame-level lexical winners fell only before the gap. The December 3
attention experiment above evaluated a separate detector. The 0.1.1 shortening
rule had no blind listening test.

Module 0.1.2 (algorithm 3) preserves aligned word intervals across these gaps
and still flags their uncertain ends. Frame-level winners can differ from the
CTC alignment path, including when the path places part of a word after a gap.
