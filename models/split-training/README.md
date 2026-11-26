# NativeAI 2.8 parameter-split training artifacts

`10-way-q4-2rounds/merged-q4.naigpt` is a real model assembled from ten parameter shards across two merge rounds. Every branch trained on the complete 112-record bilingual real-information corpus, but allocated gradients, Adafactor state, and Q4 error-feedback residuals only for its assigned parameter tensors. Frozen tensors still participated in forward and backward propagation.

- `initial-base-L1-W32-H4-C64-q4.naigpt`: deterministic starting checkpoint.
- `round-00/`: ten branch checkpoints and resume metadata from the first merge round.
- `round-01/`: ten branch checkpoints and resume metadata from the second merge round.
- `../single-q4-2ep-baseline.naigpt`: same architecture, seed, precision and optimizer trained as one full model on all training data for 2 epochs.

Both models have 34,912 parameters, one layer, width 32, four heads, context 64 and Q4 weights. The split model used two rounds, two local epochs per branch per round. Validation data contains 20 held-out records.

Validation cross-entropy: random initialization 6.15909; one parameter-split round 5.17983; two parameter-split rounds 4.39131; full-corpus single-model baseline 2.58566 nats/byte-token. The split model improves over initialization, but remains behind ordinary full-model training on this tiny experiment. The split feature is primarily a memory-reduction technique; additional rounds/optimization are needed for quality parity.
