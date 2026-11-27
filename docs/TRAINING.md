## Training performance and reliability

The English training script now defaults to cosine learning-rate decay, 4 epochs, and gradient accumulation 2. These can be adjusted with:

```bash
NATIVEAI_EPOCHS=8 \
NATIVEAI_LR=0.0008 \
NATIVEAI_GRAD_ACCUM=2 \
NATIVEAI_THREADS=4 \
NATIVEAI_COSINE_LR=1 \
./scripts/train_language_model_en.sh
```

Set `NATIVEAI_COSINE_LR=0` to use a constant learning rate. `NATIVEAI_BPE_VOCAB` controls tokenizer size, and `NATIVEAI_BUILD_DIR` selects a custom CMake build directory.
