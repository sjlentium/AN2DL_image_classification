# AN2DL Image Classification Challenge

**Best Kaggle score: 0.8362**, an ensemble of the 15 Lab8 CV folds + 5 CV folds of `convnext_small_in22k` (`next_ensemble_best_cv_convnext_small_in22k`).
Best single model: `efficientnet_v2_s`, 0.8078.

## Data

- 4,328 training images (256x256 RGB) and 14,736 test images.
- Unbalanced classes: Gnocchi 744 images, Penne 83. That's why the metric is weighted F1.
- 332 training images have a cartoon alien pasted on them (`aliens.txt`) and the test set has none. We drop all of them, so we train on 3,996 images.
- The PNGs are already 256x256, so we use them at full size.
- Galaxies have no orientation, so flips and 90° rotations are free augmentation. At test time we average the 8 flips/rotations of the square (dihedral TTA).
- The test images are darker than the training ones.
- The worst class is Spaghetti alla rinfusa (out-of-fold F1 0.48). About a quarter of them are predicted as Riccioli.


## Files

| File | What it is |
|---|---|
| `01_starter_128px.ipynb` | First pipeline at 128x128: FFNN, small CNN, augmentation tests, Optuna on EfficientNet-B0, 5-fold CV. **Kaggle 0.7570** with all images, **0.7704** with `TRAINING_SET = 'train_aliens_all'` (no aliens) |
| `02_lab8_full_res_cv.ipynb` | 256x256, fine-tuned ImageNet backbones, 5-fold CV of convnext_tiny, efficientnet_v2_s, densenet121 (the "15 Lab8 folds") |
| `make_submissions.py` | Writes a submission for every saved model plus some ensembles, and caches test probabilities in `submissions/probs/` |
| `03_crop_clean_aliens.ipynb` | Tests center/random crops and adding back the aliens after cleaning them out of the image |
| `04_timm_backbones_ensemble.ipynb` | `timm` backbones. Version 3 is our current best (0.8362) |
| `05_prof_advice_experiments.ipynb` | Work in progress: data checks and one-change experiments based on the professor's advice |
| `aliens.txt`, `aliens_to_be_removed.txt` | The 332 images with an alien, and the 149 where it covers the galaxy |

`models/` and `submissions/` are not in git (too big). Submissions are renamed `submission_<name>_<score>.csv` after we submit, so the score is in the file name (e.g. `_8362` = 0.8362).

## Setup

```bash
pip install -r requirements.txt
pip install timm
```

The notebooks look for the data in `../an2dl2627`, otherwise they download it with `kagglehub` (you need a Kaggle token). To use Colab, set `RUNNING_ON_COLAB = True` in the first cell. With `REUSE_SAVED = True`, models and probabilities that are already saved get loaded instead of retrained.

## Our first plan, and how it went

| Plan | Done? | What happened |
|---|---|---|
| Replace the alien with background noise | Yes | We painted the alien over with the image's own sky. +0.007 for one model, but not used in the ensemble yet |
| Normalise with our own mean and variance | No, on purpose | Pretrained models expect the mean/std they were trained with, so we kept those |
| Try different augmentations and keep the best | Yes | Flips, rotations and small shifts/zooms work best. The others didn't help |
| Try different pretrained models | Yes | More than 10. ConvNeXt (ImageNet-21k), EfficientNetV2-S and DenseNet121 are the best |
| Look at the mistakes | Yes | Most mistakes are Spaghetti predicted as Riccioli. Some look like wrong labels |
| Pseudo-labelling | Not really | Our threshold was too high and only 32 test images were used |
| Long term: average the best models | Yes | This is our best result (0.8362) |

## What we did, and why

**1. Starter (0.7570 → 0.7704).** We built the pipeline at 128x128. Small CNNs stopped around 0.6 val F1, so we switched to a pretrained EfficientNet-B0. Geometric augmentation was the only kind that clearly helped: without it the model overfit, and with all the augmentations together it underfit. Dropping the alien images gave +0.013. It makes sense, because the test set has no aliens.

**2. Lab8 (best single 0.8078).** Full 256x256 images and fully fine-tuned backbones (Adam 1e-4, cosine schedule, 20 epochs). Changing the architecture made a difference, training tricks didn't: SWA and any-angle rotation improved our single validation split but not Kaggle, and MixUp/CutMix made things worse. After this we compare ideas on out-of-fold F1 over all 3,996 images instead of on one 800-image split, which was too noisy.

**3. Ensembles (0.8342).** Averaging the 15 CV fold models of three different architectures gave +0.03 over the best single model. This has been our biggest gain so far. We save the test probabilities, so new ensembles take seconds to build.

**4. Crop / cleaned aliens.** Cropping to 220 didn't help. Putting back the aliens that only partly cover the galaxy (with the alien painted over with sky) gave +0.007 for one densenet121, but we haven't tried it in the CV ensemble yet.

**5. timm backbones (0.8362).** Of all the backbones we tried, only ConvNeXt-S pretrained on ImageNet-21k improved the ensemble. Swin-T, DINOv2 ViT-S, EfficientNetV2-S (21k), input 384 and layer decay did not. We had NaN losses in float16, so we switched to bfloat16 and gradient clipping. Pseudo-labelling with a 0.95 threshold kept only 32 test images because of label smoothing, so we haven't really tested it.

**6. Professor's advice (in progress).** Baseline: the 5 `convnext_small_in22k` folds (out-of-fold F1 0.8559). Each experiment changes one setting, is trained on the same folds, and is submitted together with the 15 Lab8 folds to compare with 0.8362:

| Experiment | Why we tried it | Out-of-fold F1 | Kaggle (with Lab8 folds) |
|---|---|---|---|
| baseline | | 0.8559 | **0.8362** |
| `size_224` | ConvNeXt-S was fine-tuned at 224 | 0.8559 | 0.8344 |
| `less_reg`: no label smoothing, no dropout, drop path 0.1 | Train loss stopped at 0.66, val F1 still going up at epoch 20 | 0.8526 | 0.8356 |
| `brightness_aug`: random brightness 0.65–1.1 | The test set is darker | 0.8546 | 0.8350 |
| `matched`: test brightened to the training colours (no training) | Same reason | | 0.8316 |
| `discr_lr`: head lr x10, layer decay 0.75 | Pretrained layers may need a smaller lr than the new head | 0.7540 | 0.8301 |
| `bias`: per-class offset on the log-probabilities | Move the Spaghetti/Riccioli boundary | 0.8561 (nested) | 0.8168 |

None of them beats 0.8362:
- `size_224` gives the same F1 and is ~20% faster, but it's slightly lower on Kaggle. It's fine for quick tests, and we keep 256 for final models.
- `less_reg` overfits (train F1 0.98, train−val gap 0.14 vs ~0.11). The 0.66 train loss was just label smoothing, so the regularisation was needed after all.
- `discr_lr` under-fits (train F1 0.79). With decay 0.75 over all the layer groups of ConvNeXt-S, the first layers get an lr close to 0.
- Darkening the validation images only costs 0.005, while brightening the test changes 26% of the predictions and loses on Kaggle. Brightness isn't our problem.
- `bias`: a nested gain of +0.0002 was noise, and it lost 0.019 on Kaggle (the test class shares differ from training).
- Spaghetti → Riccioli: 46 of 183 Spaghetti, 20 of them with p ≥ 0.8. That looks like noisy labels more than overlap, so `clean` is the next thing to try.

## Next steps

0. Automated augmentation (advice 01/12): `trivial_aug` and `randaugment` are ready in notebook 05. The model overfits a bit (train F1 0.95, val 0.85) and ConvNeXt was pretrained with RandAugment, so it's worth a try.
1. Look at the confident mistakes (`submissions/confident_mistakes.csv`: 561 out-of-fold mistakes, 224 with confidence ≥ 0.8) and fill `NOISY_IDS` for the `clean` experiment. `train_03848` is a blank frame labelled Linguine.
2. Add the cleaned aliens to the CV training (about 180 more images, with the validation folds still alien-free).
3. Try a bigger ConvNeXt pretrained on 21k (`convnext_base.fb_in22k_ft_in1k`), since that pretraining is the only backbone change that has worked.
4. Pseudo-labelling with a lower threshold (~0.8), if the rules allow it.

Not worth repeating: Swin-T, DINOv2, EfficientNetV2 (21k), MixUp/CutMix, input 384, cropping, per-class biases, test colour matching, brightness augmentation, less regularisation, layer decay 0.75.
