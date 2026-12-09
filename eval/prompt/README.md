# AlphaScope formal prompt assets

This directory contains only the current paper-facing prompt assets.

- `rgba_bench_core_v1_6.csv`: 150 formal text-to-RGBA video prompts and their
  ten-metric routing metadata.
- `rgba_image_transfer_v1.csv`: 120 static RGBA transfer prompts, comprising
  60 BHI prompts and 60 TSA prompts.
- `tsa_semantic_anchors_v1.json`: required formal TSA-v7 runtime input. Its 90
  frozen prompt-level anchors define the requested carrier, transparency
  contract, structural evidence, topology check, forbidden shortcuts, and
  prompt hash used to validate and score routed TSA samples.

The static transfer catalog contains only the 120 prompts routed to the two
frame-local metrics used in the reported image experiment.
