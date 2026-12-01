#!/bin/bash
# GeoQuest stages 2-3: coverage-guided proposal, gating, argument construction, trace writing, verification.
# Needs data/geoquest/prep (run_prep.sh) and ANTHROPIC_API_KEY in .env (Claude Haiku 5.5, prompt caching).
#
#   bash scripts/geoquest/generate.sh <run>
#
#   run   focus (GQ_FOCUS)  traces  used by          report
#   run1  (none)            3,500   gq1, gq2, gq3    first coverage run: 30 -> 158 motifs, 85 -> 311 routes, $4.67
#   cd1   cd_single           900   gq_cd, final     single-image damage/flood questions without ChangeDetection
#   tc1   testconv          1,000   final, final_2/3 qualified phrases, region-conditioned counting, damage classes
#   tf1   testflow          2,000   final_2          benchmark route mix, question-worded attributes, retry recovery
#   tf2   testflow          2,000   final_3          fresh traces with per-route usage hints
# (tf1 was stopped at 1,416 accepted traces in the report.)
cd "$(dirname "$0")/../.."
PY=${PY:-python}
ARGS="--workers ${WORKERS:-32} --run_dir data/geoquest/$1"
case $1 in
  run1) $PY -m geoquest.generate --target 3500 $ARGS ;;
  cd1)  GQ_FOCUS=cd_single $PY -m geoquest.generate --target 900 $ARGS ;;
  tc1)  GQ_FOCUS=testconv  $PY -m geoquest.generate --target 1000 --seed 7 $ARGS ;;
  tf1) GQ_FOCUS=testflow $PY -m geoquest.generate --target 2000 --cfg '{"allow_unseen": true}' $ARGS ;;
  tf2) GQ_FOCUS=testflow $PY -m geoquest.generate --target 2000 --seed 2 --cfg '{"allow_unseen": true}' $ARGS ;;
  *) sed -n '2,15p' "$0"; exit 1 ;;
esac
