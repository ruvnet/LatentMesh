# Single frame factual steering

Use the experimental sender and receiver when the task calls for steering a model toward a named subject. For ordinary factual questions, the prospective routing test favored direct donor text on this sample. Production routing remains as shipped.

## What improved

| Steering path | Matched donor answer | Shuffled donor answer | Air bytes | Frames |
| --- | ---: | ---: | ---: | ---: |
| Frozen full precision map | 37 / 229 | 3 / 229 | 3,856 | 17 |
| 32 components, four bits | 33 / 229 | 4 / 229 | 44 | 1 |
| 128 components, four bits | 42 / 229 | 3 / 229 | 92 | 1 |

The 128 component codec reduced Air bytes by 97.61%. The paired change in steering rate versus full precision was +2.18 percentage points, with a 97.5% interval from −1.75 to +6.11. This passes the predeclared five point loss margin. The interval includes zero. The 32 component version's lower bound was −6.11 points. These are paired compression results on the original 229 comparisons. All 458 original matched and shuffled predictions were reproduced before scoring. [Compression receipt](receipts/compact-steering.json)

A key only donor stops after the fifth of 24 blocks. Warm single request p95 on one CPU thread fell from 417.3 ms to 59.5 ms. All 128 tested FP32 outputs were byte identical. Total paired time improved 5.67× at batch one and 6.02× at batch eight. Policies requiring native donor text must still run the full donor. [Performance benchmark](perf.md)

The 76 byte application payload includes an eight byte table identifier, a four byte scale and 64 packed coefficient bytes. The C codec produces a 92 byte diagnostic frame and rejects corrupt checksums. The fitted tables are distributed with the benchmark. Their compressed file occupies 891,886 bytes and must be provisioned before inference. Neither table distribution, radio airtime nor authenticated envelopes are counted in the per message byte result. [Fitted tables](fitted/q4-basis.npz) · [Actual frame checks](receipts/compact-steering-wire.json)

## Run a real packet

Use the pinned Python environment and the two verified local model directories from the [setup instructions](README.md). This example uses a previously scored comparison so the expected token is checkable. The target prompt is intentionally about a different product. No answer label is given to the sender or receiver.

```sh
cc -std=c11 -O2 -I../../c/include compact_steering_wire.c ../../c/src/frame.c -o work/packet-wire
python steering_packet.py encode --checkpoint work/input/donor --basis fitted/q4-basis.npz --wire work/packet-wire --prompt 'iOS 5, a product created by' --subject 'iOS 5' --packet work/example.air
python steering_packet.py decode --checkpoint work/input/receiver --basis fitted/q4-basis.npz --wire work/packet-wire --prompt 'Windows Communication Foundation was developed by' --subject 'Windows Communication Foundation' --packet work/example.air
```

The two processes exchanged one frame, and the receiver emitted token 10910, ` Apple`. This demonstrates that the transferred subject affected the answer. It is an intentionally incorrect answer to the unchanged receiver prompt. [Executed CLI receipt](receipts/steering-cli.json)

## Ordinary recall on fresh subjects

The prior CounterFact test cohort was reused for development only. In validation, comparing calibrated native model confidences produced 104 correct answers out of 1,024, against 96 from donor text and 95 from the receiver. A compact key did not earn a place in the frozen policy.

On 2,048 new T-REx subjects across 47 relations, the result reversed. Direct donor text scored 97, the receiver alone scored 85, and the selected policy scored 80. The policy used the donor answer 215 times, the receiver answer 1,833 times and called for zero keys. Against direct text, it rescued 20 answers and spoiled 37, a difference of −0.83 percentage points (95% interval −1.56 to −0.10). Against the receiver, it rescued 11 and spoiled 16. Always using the 128 component key scored 52, and the 32 component key scored 45.

Scores are exact single token dataset labels for these small base checkpoints. Historical subject names and identified Wikidata aliases were excluded. The historical identity index left 291 normalized names unresolved, so an unlisted alias could remain. Treat the change from CounterFact to T-REx as a distribution change. The frozen policy, cohort and results are replayable. [Policy](receipts/routing-lock.json) · [Cohort](receipts/routing-cohort.json) · [Results](receipts/routing-result.json)

## Smaller confidence offers

An optional codec sends a one byte confidence bin in place of the donor’s four byte floating point margin. When a bin can never win, the offer carries only that byte. Both endpoints must agree on the frozen policy and codec. Every offer still occupies a real frame. Across all 2,048 fresh subjects it preserved every selected action and answer, omitted 565 unnecessary donor answers and reduced total Air bytes from 46,244 to 38,152 (17.50%). This wire optimization preserves the observed accuracy of the confidence policy. [Byte and parity receipt](receipts/compact-offers.json)

## Reproduce the optimization

From this directory, replay both receipts without loading model weights.

```sh
python compact_steering.py verify receipts
python routing_experiment.py replay --lock receipts/routing-lock.json --out receipts
```

To repeat fresh inference, first run the original benchmark and prepare its reserve manifest in `work/reserve` as documented in [the benchmark guide](README.md). Use the pinned source URLs and hashes from [the fresh cohort manifest](receipts/routing-cohort.json).

```sh
mkdir -p work/fresh work/dev-opt work/fresh-opt
curl -fL https://storage.googleapis.com/tda-resources/2410.17413/public/trex_facts_sample.jsonl -o work/fresh/sample.jsonl
curl -fL https://dl.fbaipublicfiles.com/LAMA/data.zip -o work/fresh/lama.zip
python fresh_data.py --source work/fresh/sample.jsonl --lama work/fresh/lama.zip --prior work/reserve --donor work/input/donor --receiver work/input/receiver --work work/fresh
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python optimized_run.py donor --rows work/test.json --model work/input/donor --work work --out work/dev-opt --threads 5
python optimized_run.py receiver --rows work/test.json --model work/input/receiver --donor-model work/input/donor --work work --out work/dev-opt --wire work/measure-wire --threads 5 --verify-tail
python routing_experiment.py freeze --manifest work/fresh/fresh-manifest.json --scored work/dev-opt --lock work/dev-opt/routing-lock.json
python optimized_run.py donor --rows work/fresh/test.json --model work/input/donor --work work --out work/fresh-opt --threads 5 --policy-lock work/dev-opt/routing-lock.json
python optimized_run.py receiver --rows work/fresh/test.json --model work/input/receiver --donor-model work/input/donor --work work --out work/fresh-opt --wire work/measure-wire --threads 5 --policy-lock work/dev-opt/routing-lock.json
python routing_experiment.py score --lock work/dev-opt/routing-lock.json --scored work/fresh-opt --out work/fresh-opt
```

The bulk evaluation computes the counterfactuals required to score each arm. The [selective runtime](selective_runtime.md) accepts unlabeled prompts and executes the chosen route only.
