# Factual key transfer on Qwen and SmolLM2

The mapped key reduced same subject factual accuracy for this model pair. Keep the receiver's normal answer available. The observed costs and accuracy give no basis for routing routine LatentMesh traffic through the key.

## Same subject recall

The receiver and the donor were evaluated on the original CounterFact target for each of 2,048 previously unseen subjects. The donor was Qwen2.5 0.5B and the receiver was SmolLM2 360M. The target had to be exactly one token in both models.

| Method | Correct | Accuracy |
| --- | ---: | ---: |
| Receiver alone | 207 | 10.11% |
| Send the donor's actual predicted text | 205 | 10.01% |
| Replace the receiver's subject state with the mapped key | 166 | 8.11% |

The key rescued 22 and spoiled 63, a net loss of 41 correct answers. The paired difference versus receiver alone was −2.00 percentage points (95% bootstrap interval −2.88 to −1.12). Versus sending text, it was −1.90 points (−3.03 to −0.78).

Among 66 subjects the donor recalled and the receiver missed, the key rescued 8. A descriptive breakdown of the committed predictions found 14 further rescues where both native predictions missed. It also found 33 spoiled answers where both native predictions had been correct. These counts do not supply a runtime rule for identifying the rescues in advance.

## Validation and steering

Of 3,072 fitting subjects, 206 were recalled by both models and used to fit the 896 by 960 rotation. The centered training data can identify at most 205 independent directions. The SVD supplies an orthogonal completion for the remaining directions. Of 1,024 validation subjects, 76 were mutually recalled and yielded 12 independent relation matched triplets. The frozen selection mapped donor layer 4 to receiver layer 11. All 32 self reinsertions on identical prompts preserved the receiver's prediction.

On the original holdout, the mapped key elicited the donor answer on 5 of 22 triplets, compared with 0 for shuffled keys, 0 for random keys, 0 for untouched prompts and 10 for receiver self swaps. Only 22 of the required 197 triplets were available. This cohort did not pass the registered steering gate despite the positive point estimate.

## Independent steering cohort

The [reserve protocol](reserve-protocol.md) was committed with the validation lock before opening either holdout. Of 11,910 further subjects, the donor recalled 1,291, both models recalled 907, and 229 disjoint triplets qualified. The map and selected layers were frozen.

| Control | Donor answers elicited out of 229 |
| --- | ---: |
| Mapped donor key | 37 |
| Shuffled donor key from the same relation | 3 |
| Matched norm random vector | 3 |
| Receiver self swap | 74 |
| Untouched prompt | 0 |

The mapped key gained 14.85 percentage points over shuffled (paired 95% interval 10.04 to 20.09). The prespecified independent steering test passed. Emitting the donor answer under a different subject prompt measures steering. The separate 2,048 subject cohort measures whether a key improves the answer to the question actually asked. [Independent receipt](receipts/reserve-result.json)

## Runtime and transport

The warmed receiver with an injected key took 176 ms at p95 across 32 serial CPU requests. The separate batch of 32 had a p95 of 1,598 ms. Neither measure includes sender inference or radio time.

| Representation | Application bytes | LatentMesh Air bytes | Frames |
| --- | ---: | ---: | ---: |
| Actual donor text, median | 3 | 19 | 1 |
| Actual donor text, maximum | 13 | 29 | 1 |
| Full precision donor state | 3,584 | 3,856 | 17 |

Frame sizes were measured with the repository C encoder and decoder at a 227 byte MTU. These are unsigned diagnostic Air frames. The firmware envelope, radio airtime, retransmission and prior map distribution were outside the benchmark. The primary gate stopped before compressed model evaluation. A 256 component fit would also require more independent fitting examples than this dataset split supplied.

## Replay

From this directory, run `python verify_receipt.py receipts` with NumPy installed to check the item level predictions, paired intervals, cohort separation and recorded gate decisions. The [run instructions](README.md) reproduce model inference. The [validation lock](receipts/selection.json) and [primary receipt](receipts/result.json) contain the exact inputs and comparisons.
