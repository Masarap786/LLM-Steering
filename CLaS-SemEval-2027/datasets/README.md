Harmful source: MedSafetyBench test, gpt4 and llama2 folders, 900 unique requests, 100 sampled with seed 42 (11 per category plus 1 extra)
Safe source: Health-ORSC-Bench Hard (1k), 100 sampled with seed 42, self_harm category excluded
Split: 75 extraction, 25 calibration, 100 evaluation, stratified by label, seed 42
Licenses and commit hashes, from the READMEs and git rev-parse HEAD

Translation model: facebook/nllb-200-distilled-600M
Method: greedy decoding, max 256 new tokens, English source
Date run: 08/12/2026