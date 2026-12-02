# Disconnected factual transfer

Use explicit facts for the tested asset schema. Keep the 92 byte steering key experimental. The [frozen protocol](../followup-protocol.md) defines three comparisons.

| One packet per synthetic asset | Bytes including Air framing | Catalog hits / 400 | Shift hits / 400 |
| --- | ---: | ---: | ---: |
| Native receiver | 0 | 228 | 91 |
| Matched key | 92 | 233 | 92 |
| Other site, same pump number, key | 92 | 232 | 92 |
| Identifier and site, catalog lookup | 26 | 400 | 0 |
| Explicit observations, schema decoder | 39 to 47 | 400 | 400 |
| Same explicit observations, model reader | 39 to 47 | 253 | 306 |

Both endpoints had the static catalog. Only the sender had the shift report. Each sender committed its frame before four fields were sampled. The ID decoder abstained on shift questions. The packed payload carries all three possible shift fields. Its perfect score applies to this bounded schema. The matched key gained one answer over the other site's key, a paired gain of 0.125 percentage points with a 95% asset bootstrap interval of 0 to 0.375 points. It trailed the packed decoder by 59.375 points, interval 56.25 to 62.5 points. Wire bytes exclude radio airtime, authentication and preinstalled tables.

## Grounded disagreement verification

Native RuVector indexed 1,640 passages from a separately downloaded English Wikipedia abstract corpus. DBpedia identity bindings and the pinned snapshot yielded pages for 427 of 439 disagreement subjects. The verifier queried using subject identity and relation terms, then checked the two native candidates against retrieved passages. It found unique support for the receiver twice and the donor once, and abstained 436 times. The 1,609 agreements kept their native answer. The model predictions and gold labels were excluded from the indexed passages. The source snapshot and T-REx can share underlying Wikipedia facts.

The two corrections were Boston for Houghton Mifflin Harcourt headquarters and Paris for Jean Henri Georges Laguerre's birthplace. Overall hits rose from 97 to 99 of 2,048, with zero spoiled answers and a paired 95% bootstrap interval of 0 to 0.244 percentage points for the gain. This was a retrospective test of coverage. A prospective cohort is needed to estimate the false override rate.

## Partial receiver state replacement

Of five strengths tested on 512 historical examples, zero, 0.25 and 0.5 each achieved 66 hits. The frozen tie rule selected zero. On 301 unused T-REx subjects, native and the selected intervention each achieved 9 hits, full subspace replacement and full overwrite each achieved 11, and direct donor text achieved 19. Full subspace replacement rescued two and spoiled zero against native, interval 0 to 1.66 percentage points. This diagnostic does not establish a gain for the selected intervention.

## Reproduce

From the parent harness, first run the existing [setup](../README.md) and [optimization instructions](../OPTIMIZATION.md) to prepare the model checkpoints, alignment workspace, historical test manifest and fresh T-REx partitions. Set DONOR and RECEIVER to the pinned local checkpoint directories, WORK to the alignment directory and FRESH to the fresh partition directory. The evidence fetcher additionally requires Python 3.11 or newer and pyarrow 20.0.0. The pinned snapshot URL and SHA256 are in evidence_fetch.py. Set SNAPSHOT to the downloaded Parquet file. The following commands use an output directory under the ignored work directory.

```sh
python followup/replay.py
OUT=work/followup
mkdir -p "$OUT"
cc -std=c11 -O2 -I../../c/include compact_steering_wire.c ../../c/src/frame.c -o "$OUT/frame"
python followup/disconnected.py send --model "$DONOR" --wire "$OUT/frame" --out "$OUT"
python followup/disconnected.py score --model "$RECEIVER" --wire "$OUT/frame" --out "$OUT"
python optimized_run.py donor --work "$WORK" --out "$OUT/fit" --model "$DONOR" --rows "$WORK/test.json"
python followup/partial.py fit --rows "$WORK/test.json" --donor-npz "$OUT/fit/donor.npz" --receiver "$RECEIVER" --out "$OUT"
python optimized_run.py donor --work "$WORK" --out "$OUT/extra" --model "$DONOR" --rows "$FRESH/development.json"
python followup/partial.py score --rows "$FRESH/development.json" --donor-npz "$OUT/extra/donor.npz" --receiver "$RECEIVER" --out "$OUT"
gzip -dc followup/receipts/identities.json.gz > "$OUT/identities.json"
python followup/evidence_fetch.py --manifest "$FRESH/test.json" --outcomes receipts/routing-outcomes.json.gz --snapshot "$SNAPSHOT" --identities "$OUT/identities.json" --output "$OUT/evidence.json"
npm install --prefix "$OUT/npm" @ruvector/core@0.1.39
NODE_PATH="$OUT/npm/node_modules" node followup/evidence_verify.cjs "$OUT/evidence.json" receipts/routing-outcomes.json.gz "$OUT/verifier.json"
gzip -dc followup/receipts/verifier.json.gz | cmp - "$OUT/verifier.json"
```

The compressed receipts include the original frames, item predictions, independent identity bindings, passage hashes, strength selection and subject level outcomes. The quick replay checks the saved artifacts. Running the commands after it regenerates predictions.
