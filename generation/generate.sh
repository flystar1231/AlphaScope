#!/usr/bin/env bash
# Launch one benchmark run from the repository root in the model's environment.
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: bash generation/generate.sh MODEL SUITE [adapter options...]" >&2
    exit 2
fi
model=$1
suite=$2
shift 2
run=${ALPHASCOPE_RUN:-1}

# Match the per-prompt runs in data/seeds.csv. The static example is a new run.
case "$suite:$run" in
    main150:1|expanded300:1|paraphrases81:1|static120:1) seed=1234 ;;
    main150:2) seed=2345 ;;
    main150:3) seed=3456 ;;
    *) echo "Unknown suite or unavailable run: $suite / $run" >&2; exit 2 ;;
esac

if [[ $suite == static120 ]]; then
    exec python3 generation/run_t2i.py "$model" --gpu "${GPU:-0}" -- --seed "$seed" "$@"
fi

prompts="data/$suite/prompts.csv"
out="work/native/$suite/run-$run/$model"
# Each model restarts sampling for every prompt. A common run number does
# not imply that different generators share the same latent noise.
case "$model" in
    LayerFlow)
        # Reset Python, NumPy, PyTorch and SAT's model-parallel RNG tracker.
        exec python3 generation/run_layerflow.py --prompt-csv "$prompts" \
            --output-dir "$out" --seed "$seed" --fixed-seed-per-prompt --no-write_rgba_webm "$@"
        ;;
    TransPixeler)
        # Restart the CUDA generator instead of adding the prompt index.
        exec python3 generation/run_transpixeler_batch.py --prompt-csv "$prompts" \
            --output-dir "$out" --status-path "$out.jsonl" \
            --base-seed "$seed" --fixed-seed-per-prompt "$@"
        ;;
    Wan-Alpha)
        # All ranks use this value for each mask-generation call.
        exec torchrun --standalone --nproc_per_node=2 generation/run_wan_alpha.py \
            --csv_path "$prompts" --output_dir "$out" --model_name Wan-Alpha \
            --base_seed "$seed" --ulysses_size 2 --dit_fsdp --t5_cpu \
            --fsdp_cpu_offload false --offload_model false "$@"
        ;;
    *) echo "Unknown video model: $model" >&2; exit 2 ;;
esac
