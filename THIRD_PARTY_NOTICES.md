# Third-party notices

This repository uses the data, models, and code below. Nothing listed here is included in the
repository except the three example images and the style file named below. The repository's own
code is released under the MIT License (`LICENSE`), which does not cover the items below.

## Data

- **MILK10k**, from the [ISIC Archive](https://www.isic-archive.com/) (collection 425). The
  archive's metadata gives every one of the 10,480 images the license `CC-BY-NC`
  ([Creative Commons Attribution-NonCommercial 4.0](https://creativecommons.org/licenses/by-nc/4.0/))
  and the attribution "MILK study team". `fetch_metadata.py` and `prepare_data.py` download the
  metadata and images from the public ISIC API. The images and metadata are not redistributed here,
  with one exception: `paper/img/ex_clin.jpg` (ISIC_2375503) and `paper/img/ex_derm.jpg`
  (ISIC_8899125), the clinical and dermoscopic images of one lesion, are shown in Fig. 1 of the
  report and included unmodified. Attribution: ISIC Archive, MILK study team, CC BY-NC.
- The model outputs in `results/` contain MILK10k lesion identifiers, each lesion's diagnostic
  category (mapped from the archive's diagnosis fields by `prepare_data.py`), and the models' replies.

## Models

No model weights are included. `run_eval.py` streams them from the Hugging Face Hub at run time.

- **Qwen2.5-VL-3B-Instruct** (Qwen team), used through the 4-bit MLX conversion
  `mlx-community/Qwen2.5-VL-3B-Instruct-4bit`. It is released under the Qwen Research License
  (`qwen-research`; see the
  [license file](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/main/LICENSE) and the
  model card). This model is the one finetuned here; the LoRA adapters are not included.
- **MedGemma 1.5 4B** (Google), used through the 4-bit MLX conversion
  `mlx-community/medgemma-1.5-4b-it-4bit` for zero-shot evaluation only. It is governed by the
  [Health AI Developer Foundations terms of use](https://developers.google.com/health-ai-developer-foundations/terms).

## Code and other files

- **`paper/neurips_2026.sty`**: the NeurIPS 2026 style file as adapted for the CS 230 report
  template (the first-page notice is replaced by a CS 230 line), used to format the report.
- **Fonts.** `run_eval.py` renders the image version of text assertions (such as `paper/img/ex_note.png`) with the Arial
  font that ships with macOS. The font file is read from the system and is not included.

## Python dependencies (installed, not copied)

`requirements.lock.txt` pins every package. The ones the code depends on directly:

| Package | Version | License |
|---|---|---|
| mlx, mlx-metal | 0.32.4 | MIT |
| mlx-vlm | 0.7.12 | MIT |
| transformers | 5.22.2 | Apache-2.0 |
| huggingface-hub | 2.4.0 | Apache-2.0 |
| safetensors | 0.8.0 | Apache-2.0 |
| numpy | 2.5.4 | BSD-3-Clause (with bundled components under other permissive licenses) |
| scipy | 1.18.1 | BSD-3-Clause |
| matplotlib | 3.11.2 | Matplotlib License (PSF-based) |
| pillow | 13.0.0 | MIT-CMU |
