# Exact donor key extraction

The frozen map consumes the output of Qwen2 block 4. A request for that key can stop after five of the donor's 24 blocks. The implementation loads those blocks in FP32 and gathers the prompt's embedding rows from the original BF16 table before converting them to FP32. It returns the residual before final normalization. A route that also needs the donor's prediction still requires full donor inference.

| Development benchmark | Original donor | Key only |
| --- | ---: | ---: |
| Single request median | 275.5 ms | 48.5 ms |
| Single request p95 | 417.3 ms | 59.5 ms |
| Batch of eight median | 1028.4 ms | 173.2 ms |
| Logical parameter storage | 1,976,131,072 bytes | 570,516,992 bytes |

Across 32 training subjects, two rounds and both batch sizes, all 128 extracted vectors were byte identical. The mapped keys also matched exactly. Total measured time improved 5.67× for single requests and 6.02× for batches of eight. Sample sizes were 64 single requests and eight batch calls per path. Times cover the warmed CPU donor stage with one PyTorch thread. Logical storage counts weights, including memory mapped embeddings, and excludes allocator overhead and intermediate tensors. It does not measure process RSS.

```python
from perf_donor import KeyOnlyDonor

donor = KeyOnlyDonor(checkpoint, layer=4, threads=1)
keys = donor.extract(rows, batch_size=8)
```

Use prepared rows from the factual recall harness. Length bucketing is opt in and restores input order. The byte equivalence run used the same batch composition for both methods.

```sh
OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false python perf_benchmark.py \
  --work work --donor work/input/donor --output work/perf-receipt.json
```

The runner verifies checkpoint and training split hashes, alternates the two execution orders, and checks every extracted and mapped key. The [development receipt](perf-receipt.json) contains exact timings, test case IDs and digests.
