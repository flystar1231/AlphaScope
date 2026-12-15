# Evaluation protocol

The ten metrics return values in the range [0, 1], with higher scores indicating better performance. Each prompt carries a list of applicable metrics. The leaderboard averages valid scores over the prompts shared by all models for that metric and reports the number of usable and routed prompts. [Metric definitions](metrics.md) · [Standard 150 leaderboard](../../results/main150/leaderboard.csv) · [Expanded 300 leaderboard](../../results/expanded300/leaderboard.csv)

The five alpha-specific metrics read straight foreground RGB and alpha from lossless RGBA frames. The other five metrics use two different views of each clip.

- **TA and Naturalness** use Qwen3-VL judgments on black/white split views. The evaluator builds these views from the RGBA frames in linear light and converts them back to sRGB. It maps the 1–5 judgments to [0, 1].
- **Aesthetic Quality, Motion Smoothness and Temporal Flickering** use VBench on the white-background MP4. The normalizer blends the encoded sRGB values directly to match the paper’s archived videos.

Each human task compares two model outputs on a prompt and a named metric. The released counts support directional-majority, coverage and agreement analyses. [Human study](../../results/README.md#human-agreement) · [Evaluator inputs and outputs](evaluator.md) · [Static transfer](static_transfer.md)
