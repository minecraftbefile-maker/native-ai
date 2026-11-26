# Curated factual training corpus sources

`curated_facts.jsonl` contains short bilingual question/answer examples. The `source` field records the reference used to check each fact. The trainer extracts only the `question` and `answer` fields, not IDs or source URLs.

Primary and reference sources include:

- NASA Solar System facts: https://science.nasa.gov/solar-system/solar-system-facts/
- NASA Earth facts: https://science.nasa.gov/earth/facts/
- NASA Sun facts: https://science.nasa.gov/sun/facts/
- NASA light-year explanation: https://science.nasa.gov/exoplanets/what-is-a-light-year/
- NASA Moon phases: https://science.nasa.gov/moon/moon-phases/
- NASA Mars, Jupiter and Neptune facts: https://science.nasa.gov/mars/facts/ ; https://science.nasa.gov/jupiter/facts/ ; https://science.nasa.gov/neptune/facts/
- Bureau International des Poids et Mesures (SI): https://www.bipm.org/en/measurement-units/
- IETF HTTP semantics (RFC 9110): https://www.rfc-editor.org/rfc/rfc9110
- IETF TCP (RFC 9293): https://www.rfc-editor.org/rfc/rfc9293
- IETF IPv6 (RFC 8200): https://www.rfc-editor.org/rfc/rfc8200
- MDN HTTP and DNS references: https://developer.mozilla.org/en-US/docs/Web/HTTP/Overview ; https://developer.mozilla.org/en-US/docs/Glossary/DNS
- SQLite overview: https://www.sqlite.org/about.html
- Python tutorial: https://docs.python.org/3/tutorial/
- USGS water cycle and plate tectonics: https://www.usgs.gov/special-topics/water-science-school/science/water-cycle ; https://www.usgs.gov/programs/earthquake-hazards/plate-tectonics
- NOAA ocean facts: https://oceanservice.noaa.gov/facts/oceanwater.html

The dataset is a small educational starter corpus, not a comprehensive knowledge base. Facts should be rechecked against the cited source before being used in high-stakes contexts.
