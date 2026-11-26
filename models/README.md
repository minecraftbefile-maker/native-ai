# NativeAI model artifacts

The `.naigpt` files are native NativeAI checkpoints. They are not GGUF files and were produced by NativeAI's own C++ training code.

These artifacts are experimental. A checkpoint loading successfully and achieving a lower validation loss does not mean it can generate coherent answers or behave as a general-purpose assistant. Read each model's report and `MODEL_CARD.md` before using it.

The small checkpoints are included to make training, loading, evaluation, and generation tests reproducible. The larger files are kept in Git only when their size is practical; generated resumable optimizer state and temporary split metadata are ignored.

To train a fresh English experiment, see `scripts/train_language_model_en.sh`.
