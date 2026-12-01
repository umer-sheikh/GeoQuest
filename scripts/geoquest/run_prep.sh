#!/bin/bash
# GeoQuest stage 1 (offline, once): tool contracts, trace miner, observation bank, coverage-memory seed.
# Writes data/geoquest/prep/. Needs data/train.json, data/test.json and Qwen/Qwen3-Embedding-0.6B (GPU optional).
#   bash scripts/geoquest/run_prep.sh
cd "$(dirname "$0")/../.."
set -e
PY=${PY:-python}
$PY -m geoquest.prep_contracts   # typed contracts + argument conventions/representatives -> contracts.json
$PY -m geoquest.prep_mine        # route/motif keys, question embeddings, donor observation bank, scene stats
$PY -m geoquest.prep_memory      # motif -> route -> query-cluster memory seeded with train + virtual motifs
