# Score a transcript

From the repository root, score a v1 JSON transcript against independently
annotated reference words.

```sh
make score-speech SCORE_ARGS='--reference .local/reference.json --prediction .local/transcript.json'
```

The scorer runs without models or audio and writes aggregate JSON to stdout.
The reference has a `words` array with one object per annotated unit, ordered by
onset. Each object has `text`, `start` and `end` on the input audio's clock, and
`speaker`. Use `null` for an unknown boundary or speaker. Prediction words come
directly from `cutto-transcribe transcribe` output. Keep recordings, annotations,
predictions and private scores under the ignored `.local/` directory.

- **Word error rate** uses insertions, deletions and substitutions divided by the
  number of reference tokens. Both texts are normalized to NFC and casefolded,
  then Russian `ё` becomes `е` and curly apostrophes become straight. Internal
  apostrophes stay in tokens. Punctuation, hyphens and underscores split tokens.
  Numbers keep their written form. Levenshtein alignment minimizes edits, then
  maximizes exact matches. Remaining ties prefer a diagonal step, then deletion,
  then insertion.
  Overlapping speech is scored in the supplied word order. Alignment takes
  O(N × M) time for N reference tokens and M prediction tokens. It stores one
  traceback byte per matrix cell and two rows of costs, so memory still grows
  quadratically when both transcripts grow together.
- **Word timing** pools absolute start and end errors for exact token matches.
  It reports the mean, median (P50) and nearest-rank P90 in seconds. Coverage
  divides the scored boundary count by every defined reference boundary,
  including boundaries of missed or substituted words. When a source word
  splits into several tokens, only its first start and final end are retained.
- **Word speaker accuracy** finds a global one-to-one speaker label mapping that
  maximizes agreement on exact token matches. The denominator includes every
  exact match with a reference label. An unassigned prediction counts as an
  error. The score reports how many exact matches had labels on both sides.
  Transcript errors are reflected in WER and excluded from speaker accuracy.

Both speaker scores enumerate one-to-one assignments. This search can grow
factorially with the number of speakers and is intended for small casts.
Rates and percentiles with no eligible observations are reported as `null`.

## Diarization error rate

The v1 transcript provides word-level labels. Time-based DER requires separate
continuous speaker activity from both the reference and the prediction. Supply
`--reference-turns` and `--prediction-turns` with JSON arrays whose entries
have `start`, `end` and `speaker`. Include the recording duration in seconds
as `duration` in the reference word document.

Turns are clipped to the recording and touching or overlapping turns of the
same speaker are merged. The score includes silence and overlap. A separate
one-to-one mapping maximizes time of speaker co-occurrence. DER is the sum of
missed, false-alarm and confused speaker-seconds divided by the reference
speaker-seconds. The default collar is zero. `--collar` excludes half the
specified duration on each side of every merged reference turn boundary before
mapping and scoring. With no scored reference speech, DER is `null` and the
false-alarm duration remains visible.
