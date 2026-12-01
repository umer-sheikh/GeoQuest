#!/bin/bash
# Run 8 of the report (real-data-only continuation, same anchor and recipe); see run_sft.sh.
exec bash "$(dirname "$0")/run_sft.sh" real_only
