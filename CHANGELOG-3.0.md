# NativeAI 3.0.0

- Added a bilingual 132-record knowledge pack and persisted retrieval database.
- Added a disjoint 106-record training / 26-record validation split.
- Added a real 504,480-parameter FP32 decoder-Transformer checkpoint trained from random initialization by the native C++ engine.
- Added a knowledge-pack integration test covering database import, Arabic and English retrieval, and neural checkpoint evaluation.
- Documented measured validation loss and the current incoherent neural-generation limitation explicitly.

This release does not claim a production-quality conversational model.
