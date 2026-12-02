# Factual key transfer

An offline LatentMesh benchmark for the intervention described in [Plato’s Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key). It tests whether a subject specific hidden state from one frozen base model changes what another recalls. It also measures what happens when the sender simply transmits its answer. No weights are trained and frames have no execution authority.

[Single frame optimization and working packet example](OPTIMIZATION.md) · [Original results and item level replay](RESULTS.md)

## Reproduce

Run in this directory on a CPU with Python 3.12, a C compiler, about 5 GB of available memory and sufficient disk space for two checkpoints and PyTorch. The evaluation uses local files after the initial downloads. The published run used Linux x86_64. PyTorch builds on other platforms may differ in their orthogonal completion when a fit is rank deficient.

```sh
python -m venv .venv
. .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python fetch.py work/input
cc -std=c11 -O2 -Wall -Wextra -Werror -I../../c/include measure_wire.c ../../c/src/frame.c -o work/measure-wire
python -m unittest -v
python capture.py prepare --work work --data work/input/counterfact.json --donor work/input/donor --receiver work/input/receiver
python capture.py capture --work work --role donor --donor work/input/donor --threads 5
python capture.py capture --work work --role receiver --receiver work/input/receiver --threads 5
python experiment.py select --work work --receiver work/input/receiver
python capture.py capture --work work --role donor --donor work/input/donor --threads 5 --splits test
python capture.py capture --work work --role receiver --receiver work/input/receiver --threads 5 --splits test
python experiment.py evaluate --work work --donor work/input/donor --receiver work/input/receiver --wire work/measure-wire
```

## Interpretation

The donor is Qwen2.5 0.5B and the receiver is SmolLM2 360M. The protocol pins the source data and every loaded model file. Subjects are unique across splits after Unicode normalization and case folding. Only CounterFact rows with an exact one token continuation in both tokenizers qualify. Scoring uses the original dataset label, which can itself be a fragment of a longer name. Results describe this corpus and model pair.

For steering, each donor, recipient prompt and shuffled donor belongs to the same relation, has a distinct answer and occurs in exactly one triplet. We score emitting the donor target on the recipient prompt. For useful recall we instead keep the subject fixed, include all test rows, and count both rescued answers and spoiled answers. The text baseline forwards the donor's actual decoded prediction, including its mistakes. It never reads the answer key.

The validation lock identifies the layer pair, map digest and required test sample size. The receipt records paired effect sizes with item bootstrap intervals, controls, timing and Air frame counts. The p95 single query timing covers warmed receiver compute, including the intervention. It excludes donor compute, queueing and radio airtime. Air bytes come from the repository C frame encoder and decoder with a 227 byte MTU. The codec test uses unsigned diagnostic frames with no radio hardware, device API envelope or preinstalled map distribution cost.

Four bit evaluation runs only after the uncompressed gate passes and training rank supports 256 components. The wire format tested on that branch assumes the receiver already has the matching map and both sides know the codec. The separate production conditions include actual link accounting and deployment traffic.

The independent steering cohort uses the next 11,910 subjects and the same frozen map. Its sample rule was committed with the validation lock before any holdout prediction. Use a separate manifest directory for the additional cohort.

```sh
python capture.py prepare --include-reserve --work work/reserve --data work/input/counterfact.json --donor work/input/donor --receiver work/input/receiver
python reserve.py screen --work work --reserve work/reserve --donor work/input/donor
python reserve.py score --work work --reserve work/reserve --receiver work/input/receiver
```

[Disconnected asset transfer, evidence verification and partial state replacement](followup/README.md) compares the frozen steering key with explicit facts, direct donor text and independently sourced evidence.
