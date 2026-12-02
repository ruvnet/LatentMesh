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

## Minimum size explicit packet

For the shared synthetic pump catalog, the application payload now occupies two bytes. Two version bits, eight catalog slot bits and three two bit observation fields fit in one unsigned 18 byte diagnostic Air frame. The 200 identifiers include site identity. Each of the three observations has four values, giving 12,800 distinct reports. A fixed length byte payload needs at least two bytes to represent them. Endpoints must provision the same catalog ordering and field definitions. A change to either requires a new version or an explicit schema exchange.

The exhaustive check round trips every assigned word and rejects the other 52,736. Replaying all 200 saved text frames through the C Air encoder and decoder preserved all 800 original answers. Frame traffic fell from 8,711 to 3,600 bytes, a 58.67% reduction. These measurements exclude catalog distribution, authentication and radio overhead. The standalone encoder can feed the same frame utility used above.

```sh
python followup/asset_codec.py encode N001 North low warm open | "$OUT/frame" pack > "$OUT/pump.air"
"$OUT/frame" unpack < "$OUT/pump.air" | python followup/asset_codec.py decode
python followup/verify_asset_codec.py "$OUT/frame"
```

### Frozen verifier validation

We applied the unchanged verifier to all 301 T-REx development subjects. This partition was unseen by the verifier, although its aggregate native model scores were known from the partial replacement experiment. There were 62 disagreements, 61 with matched pages and 219 indexed passages. The verifier abstained on all 62. It tied donor text at 19 of 301, and failed the positive paired gain criterion.

To reproduce, decompress the three validation receipts in this directory's receipts folder. Use the same evidence commands as above with the development manifest, validation identities, validation scored rows in gzip format, and the additional fetch argument `--expected-disagreements 62`. Compare the parsed verifier JSON with the validation verifier receipt.

## Fleet snapshot with one erased frame

A gateway that has already collected all 200 catalog reports can send their 1,200 observation bits in catalog order. The independent endpoint benchmark still applies from each pump to the gateway. These measurements cover only the gateway to receiver path. The gateway waits for a complete snapshot, both ends share the catalog and a caller supplies the expected 16 bit epoch. Epoch reuse requires a bounded acceptance window. The frames use the unsigned diagnostic profile and cover neither physical airtime nor catalog provisioning.

| Gateway strategy | Air bytes | Guaranteed complete snapshot |
| --- | ---: | --- |
| One packed frame | 166 | All frames arrive |
| Duplicate packed frame | 332 | Any one frame erased |
| Three data shards and one XOR parity shard | 264 | Any one frame erased |

The four 66 byte frames achieve the fixed layout lower bound. Let n be the number of frames and P their total payload length in bytes. Removing the largest payload leaves at most P(1−1/n) bytes. The surviving payload must distinguish all 2^1200 possible states, requiring at least 150 bytes. Total bytes are therefore at least 16n + ceil(150n/(n−1)). Its integer minimum is 264 at n=4. This assumes fixed lengths, framing metadata independent of the observed values, and decoder recovery for every state. Static context compression and XOR parity are established methods. See RFC 8724 and RFC 3453.

The comparison is for deterministic loss of any one frame. With independent 10% loss per frame, duplication succeeds with probability 99% and the four shard layout with 94.77%. The appropriate strategy depends on the measured loss process. These probabilities are illustrative calculations.

From the harness directory, build and verify using the existing frame utility:

```sh
cc -O2 -std=c11 -Wall -Wextra -Werror -I../../c/include followup/fleet_snapshot.c ../../c/src/frame.c -o "$OUT/fleet"
python followup/verify_fleet.py "$OUT/fleet" "$OUT/frame"
```

The encoder accepts 200 unordered two byte v1 records. The decoder accepts whole 66 byte frame slots and the expected epoch, and outputs all 200 records in catalog order only after validation. The benchmark enumerates all 24 possible orders of three surviving frames, checks rejection of all six two frame losses, checks each corrupt shard and compares all 800 historical answers.
