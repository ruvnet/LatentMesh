# Execute the selected route

The local CPU runtime executes one frozen policy using prepared prompts. It accepts a subject identifier and each needed tokenizer's input IDs and final subject position. Answer labels, native confidence values and precomputed key predictions are unnecessary. Outputs contain the chosen action, the actual predicted text and diagnostic Air byte counts. These do not include radio airtime or device framing.

```python
from selective_runtime import SelectiveRuntime

runtime = SelectiveRuntime.from_lock(
    lock_path, selection_path,
    donor_path=donor_checkpoint,
    receiver_path=receiver_checkpoint,
    basis_path=fitted_basis,
    threads=4,
)
results = runtime.predict(prepared_rows, batch_size=8)
runtime.close()
```

A constant receiver policy accepts receiver tokens alone and sends zero bytes. A donor text policy accepts donor tokens alone. A confidence policy evaluates both complete native models and transmits the donor text plus its FP32 margin. If the frozen policy admits key requests, the donor captures its key during that same native pass. Only the requested keys are encoded and decoded, and only those rows execute the receiver suffix again. On one host the runtime completes the sender phase before loading the receiver, so it holds at most one full model at once. The pending requests retain their prompts, offers and any reusable donor vectors. Calls on separate hosts could keep both endpoints warm.

To replay the selected policy against original development predictions, pass the complete development prompt manifest and its frozen scored JSON. The command tests the validation partition, including a representative of each action taken. Add `--mechanics` to exercise receiver only, donor only and mandatory compact key fixture policies on four validation prompts. Fixture policies test implementation behavior and are excluded from policy efficacy estimates.

```sh
python selective_runtime.py --lock routing-lock.json --selection work/selection.json \
  --donor work/input/donor --receiver work/input/receiver --basis work/basis.npz \
  --rows work/test.json --development-replay work/development/scored.json \
  --batch 4 --samples 16 --mechanics --output work/selection-runtime-replay.json
```

For new prepared prompts, omit `--development-replay` and `--mechanics`. A constant policy can omit the unused checkpoint and basis. If a key is selected without a basis file, the runtime reconstructs its table from the verified original training artifacts in the selection directory and checks it against the frozen table digest.

For a confidence policy without an admitted key, `compact_offers=True` or `--compact-offers` negotiates the binned offer codec. The donor sends one byte for the calibration bin and includes text only when that bin can select the donor for at least one receiver margin. This skips donor text decoding for bins that cannot win. The codec still requires both native models. A development replay compares live compact actions and predictions to the frozen FP32 reference and checks compact byte costs separately. The runtime receipt reports the negotiated policy ID and both byte totals.

The [FP32 selective execution](receipts/selective-runtime.json) and [compact selective execution](receipts/selective-runtime-compact.json) reproduced all 16 development validation decisions and predicted texts. Their Air totals were 369 and 313 bytes. Each processed 16 native prompts per endpoint in four batches and selected zero key packets. Four real prompts also passed under each separate fixture policy. The receiver and donor fixtures loaded only their own model. The forced key fixture performed exactly four encodes and four cached suffix replays. Timing includes model loads and is excluded from speed comparisons.
