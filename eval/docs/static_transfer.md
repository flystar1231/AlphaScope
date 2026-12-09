# Transfer to still RGBA images

BHI and TSA can be evaluated on a single image. The static transfer set pairs 120 prompts with outputs from LayerDiffuse, AlphaVAE and OmniAlpha. Sixty opaque-object and fine-boundary prompts are routed to BHI. Sixty transparent-material and volumetric-effect prompts are routed to TSA. [Image prompts](../../data/static120/prompts.csv)

| Model | BHI | TSA |
| :--- | ---: | ---: |
| LayerDiffuse | 0.8665 | 0.4576 |
| AlphaVAE | 0.8707 | 0.5074 |
| OmniAlpha | 0.8053 | 0.5092 |

BHI uses the original image resolution and a resolution-scaled boundary radius. Its table uses the 59 prompts with valid scores from all three models. TSA uses the video-trained head and a common 512-pixel evaluation size for the three generators. All 60 TSA prompts have valid scores for each model. [Per-image BHI](../../results/static120/bhi/per_image.csv) · [Per-image TSA](../../results/static120/tsa/per_image.csv)

The paired 95% bootstrap intervals include zero for the BHI difference between LayerDiffuse and AlphaVAE and the TSA difference between AlphaVAE and OmniAlpha. [Paired differences](../../results/diagnostics/static_transfer_pairwise.csv) · [Evaluation scripts](../tools/)

## Transparency by material and effect

The TSA subset contains 30 transmissive materials, 18 diffuse media and 12 emissive effects. The 1024-pixel outputs are downsampled to 512 with area interpolation applied separately to straight RGB and alpha. A common pixel scale matters because the head uses spatial gradients. [Prompt annotations](../../data/static120/prompts.csv) · [Per-image measurements](../../results/static120/tsa/per_image.csv)

| Model | Transmissive | Diffuse | Emissive |
| :--- | ---: | ---: | ---: |
| LayerDiffuse | 0.4404 | 0.4896 | 0.4527 |
| AlphaVAE | 0.5222 | 0.4634 | 0.5364 |
| OmniAlpha | 0.5070 | 0.5155 | 0.5051 |
