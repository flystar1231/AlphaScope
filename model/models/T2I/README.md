# Static RGBA generators

The adapters use the [120-prompt static transfer catalog](../../../data/static120/prompts.csv). Run setup from the repository root. For AlphaVAE and OmniAlpha, check out their upstream source next to the corresponding adapter.

```sh
git clone https://github.com/o0o0o00o0/AlphaVAE.git model/models/T2I/AlphaVAE/repo
git -C model/models/T2I/AlphaVAE/repo checkout 4415ef7edb9aa4f4614b5bbc6aafae33292a5ea1
git clone https://github.com/Longin-Yu/OmniAlpha.git model/models/T2I/OmniAlpha/repo
git -C model/models/T2I/OmniAlpha/repo checkout 9fc29b3c4ab5d966434b4c7750ef51b8f0c1c4ab
bash model/models/T2I/scripts/setup_runtime.sh
```

The [checkpoint manifest](manifests/SOURCE_REVISIONS.md) names the exact model revisions. Prepare the corresponding upstream weights with `scripts/download_public_weights.sh` and `scripts/download_flux.sh` from this directory, and obtain any needed access directly from the original model distributors. Each `run_benchmark.py --help` lists its base-model and weight path overrides.

```sh
bash model/tools/generate.sh LayerDiffuse static120 --limit 1
bash model/tools/generate.sh AlphaVAE static120 --limit 1
bash model/tools/generate.sh OmniAlpha static120 --limit 1
```

These commands generate new samples on GPU 0. To select another GPU, prefix the command with `GPU=1`. The original per-image sampling records are incomplete. See the [archived scores](../../../results/static120/) for the reported results.
