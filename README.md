# AN2DL Image Classification Challenge

**Best Kaggle score: 0.8652**, 5 ConvNeXt-B folds trained on grey images, one image per group of copies, with 4,000 test images pseudo-labelled by our 0.8595 model (`next09b_b_seed2`, notebook 09b).
Best ensemble: 0.8643 (`next09b_new6_with_best`). Best ConvNeXt-S: 0.8614 (`next09_aliens`, with the cleaned aliens). Before pseudo-labelling: 0.8362 (15 Lab8 folds + 5 ConvNeXt-S folds).

## Data

- 4,328 training images (256x256 RGB) and 14,736 test images.
- Unbalanced classes: Gnocchi 744 images, Penne 83. That's why the metric is weighted F1.
- 332 training images have a cartoon alien pasted on them (`aliens.txt`) and the test set has none. We drop all of them, so we train on 3,996 images.
- The PNGs are already 256x256, so we use them at full size.
- Galaxies have no orientation, so flips and 90° rotations are free augmentation. At test time we average the 8 flips/rotations of the square (dihedral TTA).
- The test images are darker than the training ones.
- The worst class is Spaghetti alla rinfusa (out-of-fold F1 0.48). About a quarter of them are predicted as Riccioli.
- The label is always the galaxy in the center, even when there is a second one in a corner (forum).

Rules: no external data, and only general-purpose pretrained models (nothing made for space images). Pseudo-labelling on the test images is allowed (confirmed on the forum). Our test folder has both the public and the private test images. Each of us must make at least one submission, otherwise they get 0 for the challenge.


## Files

| File | What it is |
|---|---|
| `01_starter_128px.ipynb` | First pipeline at 128x128: FFNN, small CNN, augmentation tests, Optuna on EfficientNet-B0, 5-fold CV. **Kaggle 0.7570** with all images, **0.7704** with `TRAINING_SET = 'train_aliens_all'` (no aliens) |
| `02_lab8_full_res_cv.ipynb` | 256x256, fine-tuned ImageNet backbones, 5-fold CV of convnext_tiny, efficientnet_v2_s, densenet121 (the "15 Lab8 folds") |
| `make_submissions.py` | Writes a submission for every saved model plus some ensembles, and caches test probabilities in `submissions/probs/` |
| `03_crop_clean_aliens.ipynb` | Tests center/random crops and adding back the aliens after cleaning them out of the image |
| `04_timm_backbones_ensemble.ipynb` | `timm` backbones. Version 3 is our best before pseudo-labelling (0.8362) |
| `05_prof_advice_experiments.ipynb` | Data checks and one-change experiments based on the professor's advice |
| `06_label_shift.ipynb` | Estimates the class shares of the test set and corrects the ensemble for them. No training, runs on CPU from `submissions/probs/` |
| `07_second_backbone_and_ideas.ipynb` | A second family (EfficientNetV2-S 21k) with the pseudo-labels of the 0.8448 model, a check for test images that copy training images, and other one-change experiments (brightness normalisation, soft pseudo-labels, ConvNeXt-B, training on all images) |
| `08_gray_and_advice.ipynb` | Grey images (the test colours look changed), folds that keep copies together, one image per group of copies, a third round of pseudo-labels, and the advice on random seeds, noisy labels and automated augmentation (0.8595) |
| `09_retry_on_best.ipynb` | Ideas worth retrying on the current model, one change each from `r4` (dedup + the 0.8595 model as teacher), 5 folds each: a second seed, cleaned aliens, TrivialAugment, EfficientNetV2-S, soft pseudo-labels, noisy labels, ConvNeXt-B, MixUp. Cleaned aliens (0.8614) and ConvNeXt-B (0.8628) helped |
| `09b_new_ideas_run.ipynb` | The two winners of 09 together (ConvNeXt-B + cleaned aliens), second seeds of `aliens` and ConvNeXt-B, EfficientNetV2-S + cleaned aliens, a fold-1 screening of 4 backbones, the ensembles, and the out-of-fold mistakes (all saved in `mistakes_oof/`). Our current best (0.8652). Executed version, with its outputs |
| `09c_after_09b.ipynb` | After 09b: ConvNeXt-B won every time on Kaggle (0.8628-0.8652) while its out-of-fold F1 was the lowest, so we decide on Kaggle. Averages the 3 ConvNeXt-B runs (`b3`), then trains ConvNeXt-B with a better teacher (`new6_with_best`, 0.8643), with 8,000 pseudo-labels and another seed, and finishes EfficientNetV2-M and CAFormer-S18 on all 5 folds |
| `10_final_ensemble.ipynb` | The notebook we hand in: all the code to train every model of the final submission, but by default it loads the saved probabilities and rebuilds the submission in minutes |
| `aliens.txt`, `aliens_to_be_removed.txt` | The 332 images with an alien, and the 149 where it covers the galaxy |

`models/` and `submissions/` are not in git (too big). Submissions are renamed `submission_<name>_<score>.csv` after we submit, so the score is in the file name (e.g. `_8362` = 0.8362).
We deleted the weights of the 15 Lab8 folds to save space. Their test probabilities are still in `submissions/probs/`, so the ensembles still work, but predicting with those models again means retraining them in notebook 02.

## Setup

```bash
pip install -r requirements.txt
pip install timm
```

The notebooks look for the data in `../an2dl2627`, otherwise they download it with `kagglehub` (you need a Kaggle token). To use Colab, set `RUNNING_ON_COLAB = True` in the first cell. With `REUSE_SAVED = True`, models and probabilities that are already saved get loaded instead of retrained.

## Our first plan, and how it went

| Plan | Done? | What happened |
|---|---|---|
| Replace the alien with background noise | Yes | We painted the alien over with the image's own sky and train on those 183 images too. About +0.004 on Kaggle for ConvNeXt-S and EfficientNetV2-S (notebooks 09-09b), now part of the recipe |
| Normalise with our own mean and variance | No, on purpose | Pretrained models expect the mean/std they were trained with, so we kept those |
| Try different augmentations and keep the best | Yes | Flips, rotations and small shifts/zooms work best. The others didn't help |
| Try different pretrained models | Yes | More than 10. ConvNeXt (ImageNet-21k), EfficientNetV2-S and DenseNet121 are the best. On grey images with pseudo-labels, ConvNeXt-B beats ConvNeXt-S by about 0.005 |
| Look at the mistakes | Yes | Most mistakes are Spaghetti predicted as Riccioli. Some look like wrong labels |
| Pseudo-labelling | Yes | The first try used only 32 test images (threshold too high). With 4,000 images it became our biggest gain after the ensembles: 0.8362 → 0.8448 in two rounds, 0.8580 with a third round on grey images |
| Long term: average the best models | Yes | Every best score since 0.8342 is an average of fold models. Averaging different recipes helped up to 0.8643, but the current best (0.8652) is the 5 folds of one ConvNeXt-B: averaging in weaker members pulls it down |

## What we did, and why

**1. Starter (0.7570 → 0.7704).** We built the pipeline at 128x128. Small CNNs stopped around 0.6 val F1, so we switched to a pretrained EfficientNet-B0. Geometric augmentation was the only kind that clearly helped: without it the model overfit, and with all the augmentations together it underfit. Dropping the alien images gave +0.013. It makes sense, because the test set has no aliens.

**2. Lab8 (best single 0.8078).** Full 256x256 images and fully fine-tuned backbones (Adam 1e-4, cosine schedule, 20 epochs). Changing the architecture made a difference, training tricks didn't: SWA and any-angle rotation improved our single validation split but not Kaggle, and MixUp/CutMix made things worse. After this we compare ideas on out-of-fold F1 over all 3,996 images instead of on one 800-image split, which was too noisy.

**3. Ensembles (0.8342).** Averaging the 15 CV fold models of three different architectures gave +0.03 over the best single model. This has been our biggest gain so far. We save the test probabilities, so new ensembles take seconds to build.

**4. Crop / cleaned aliens.** Cropping to 220 didn't help. Putting back the aliens that only partly cover the galaxy (with the alien painted over with sky) gave +0.007 for one densenet121, but we haven't tried it in the CV ensemble yet.

**5. timm backbones (0.8362).** Of all the backbones we tried, only ConvNeXt-S pretrained on ImageNet-21k improved the ensemble. Swin-T, DINOv2 ViT-S, EfficientNetV2-S (21k), input 384 and layer decay did not. We had NaN losses in float16, so we switched to bfloat16 and gradient clipping. Pseudo-labelling with a 0.95 threshold kept only 32 test images because of label smoothing, so we haven't really tested it.

**6. Professor's advice and pseudo-labelling (0.8448).** Baseline: the 5 `convnext_small_in22k` folds (out-of-fold F1 0.8559, 0.8350 on Kaggle alone). Each experiment changes one setting, is trained on the same folds, and is submitted together with the 15 Lab8 folds to compare with 0.8362:

| Experiment | Why we tried it | Out-of-fold F1 | Kaggle (with Lab8 folds) |
|---|---|---|---|
| baseline | | 0.8559 | **0.8362** |
| `size_224` | ConvNeXt-S was fine-tuned at 224 | 0.8559 | 0.8344 |
| `less_reg`: no label smoothing, no dropout, drop path 0.1 | Train loss stopped at 0.66, val F1 still going up at epoch 20 | 0.8526 | 0.8356 |
| `brightness_aug`: random brightness 0.65–1.1 | The test set is darker | 0.8546 | 0.8350 |
| `matched`: test brightened to the training colours (no training) | Same reason | | 0.8316 |
| `discr_lr`: head lr x10, layer decay 0.75 | Pretrained layers may need a smaller lr than the new head | 0.7540 | 0.8301 |
| `bias`: per-class offset on the log-probabilities | Move the Spaghetti/Riccioli boundary | 0.8561 (nested) | 0.8168 |
| `trivial_aug`: TrivialAugmentWide after our flips/rotations | Advice 01/12, the model overfits a bit | 0.8500 | 0.8360 |
| `randaugment`: RandAugment(2, 9) | Same, and ConvNeXt was pretrained with it | 0.8482 | 0.8359 |
| `prior_50` / `prior_100` (notebook 06, no training) | Correct for the test class shares estimated with EM | +0.009 / +0.012 simulated | 0.8304 / 0.8179 |
| `pseudo`: + 4,000 test images the 0.8362 ensemble is ≥ 0.8 sure about | Pseudo-labelling is allowed, and the test images are darker | 0.8725 (optimistic) | 0.8368, **0.8416 alone** |
| `pseudo2`: teacher = the `pseudo` folds, 4,000 images picked class by class | The 0.8 threshold took mostly easy classes | 0.8708 (optimistic) | 0.8428 alone |
| `pseudo` + `pseudo2` averaged (10 folds) | Two different models average better | | **0.8448** |

Only pseudo-labelling helps:
- `pseudo` improves all 5 folds (+0.004 to +0.023). Its out-of-fold F1 is optimistic because the labels come from models that saw the validation folds, so we checked it on Kaggle with the ConvNeXt folds alone: 0.8416 vs 0.8350 for the baseline (+0.0066). In the ensemble the Lab8 folds pull it down (0.8368), so they are not useful any more.
- `prior` lost even though the simulation said +0.01. Most of the changes were Fusilli stretti/con la sbarra → Riccioli, the same boundary that moves when we brighten the test. So the extra Riccioli we predict on the test come at least partly from the darker images, not from real class shares, and EM made that worse. We moved that boundary both ways (`bias`, `prior`, `matched`) and lost every time, so we leave the class shares alone.
- `size_224` gives the same F1 and is ~20% faster, but it's slightly lower on Kaggle. It's fine for quick tests, and we keep 256 for final models.
- `less_reg` overfits (train F1 0.98, train−val gap 0.14 vs ~0.11). The 0.66 train loss was just label smoothing, so the regularisation was needed after all.
- `discr_lr` under-fits (train F1 0.79). With decay 0.75 over all the layer groups of ConvNeXt-S, the first layers get an lr close to 0.
- Darkening the validation images only costs 0.005, while brightening the test changes 26% of the predictions and loses on Kaggle. Brightness isn't our problem.
- `bias`: a nested gain of +0.0002 was noise, and it lost 0.019 on Kaggle (the test class shares differ from training).
- Spaghetti → Riccioli: 46 of 183 Spaghetti, 20 of them with p ≥ 0.8. That looks like noisy labels more than overlap, so `clean` is the next thing to try.
- `trivial_aug` / `randaugment` reduce overfitting (train−val gap 0.08 vs 0.11) but lower the out-of-fold F1, and Kaggle stays the same. Out-of-fold and Kaggle don't move together any more, so the test must be different from our folds.
- `pseudo2` alone gains little over `pseudo` (+0.0012), averaging the two rounds gains more (+0.0032). The 0.8 threshold mostly picked easy classes (Spaghetti 1.8% of the pseudo-labels vs 5.8% of the test predictions), so `pseudo2` takes the most confident images of each class instead.

**7. Copies, grey images and more pseudo-labels (0.8595).** Notebooks 07 and 08. Other teams were at 0.8859, so we looked for something bigger than tuning.

| Experiment | Why we tried it | Out-of-fold F1 | Kaggle alone | Kaggle 50/50 with the teacher |
|---|---|---|---|---|
| `effv2s_pseudo` (07): EfficientNetV2-S 21k, pseudo-labels of 0.8448 | A second family to average with | 0.8699 (old folds) | | **0.8455** |
| `gray` (08): ConvNeXt-S on grey images, pseudo-labels of 0.8455 | The test colours look changed | 0.8567 (new folds) | 0.8563 | **0.8581** |
| `gray_dedup`: as `gray`, one image per group of copies | Copies count twice, and some have two labels | 0.8567 | 0.8564 | **0.8595** |
| `gray_round3`: as `gray`, pseudo-labels of 0.8581 | Third round, with a better teacher | 0.8566 | **0.8580** | 0.8592 |

The teacher is 0.8455 for `gray` and `gray_dedup`, and 0.8581 for `gray_round3`.

- Copies (notebook 07, part A): only 10 test images are near-copies of training images (similarity ≥ 0.99), but the real ones are the same sky with different colours (one galaxy is orange in the test and blue in training). So the images were recoloured, and colour is not something to trust.
- Inside the training set, 486 images have a copy (216 groups), 34 of them in groups with two labels (e.g. `train_00284` Riccioli / `train_01821` Lasagna). With random folds 10.3% of the validation images had their copy in training. From notebook 08 the copies always go in the same fold (`StratifiedGroupKFold`).
- `effv2s_pseudo` agrees with the teacher on 94% of the test, so it adds little (+0.0007).
- `gray` is our biggest single gain: 0.8563 alone vs 0.8428 for the same recipe in colour (+0.0135). With the new folds the out-of-fold (0.8567) is almost the same as Kaggle, while before it was ~0.03 higher. So the out-of-fold can be trusted again, but only between experiments of notebook 08.
- `gray_dedup` drops 270 copies, and the 34 images in two-label groups get the class predicted by the out-of-fold `gray` models. Alone it's the same as `gray` (0.8564 vs 0.8563), averaged with 0.8455 it gives +0.0014.
- `gray_round3` alone is our best model without older ones (+0.0017 over `gray`). Averaged with its teacher it gains less (0.8592), probably because the two now agree more.

**8. Cleaned aliens and ConvNeXt-B (0.8652).** Notebooks 09 and 09b. The base is `r4`: `gray_dedup` with the 0.8595 model as teacher (a fourth round of pseudo-labels). Every experiment changes one thing and is trained on all 5 folds. Only the ones that raised the score are here; `r4` and `seed2` are the reference and the seed noise.

| Experiment | Change | Out-of-fold F1 | Kaggle |
|---|---|---|---|
| `r4` (reference) | | 0.8595 | 0.8558 |
| `seed2` (reference) | `r4` with another seed | 0.8573 | 0.8567 |
| `aliens` | + the 183 cleaned aliens | 0.8583 | 0.8614 |
| `aliens_seed2` (09b) | `aliens` with another seed | 0.8558 | 0.8588 |
| `effv2s_aliens` (09b) | EfficientNetV2-S + cleaned aliens (0.8571 without) | 0.8568 | 0.8607 |
| `convnext_b` | ConvNeXt-B instead of ConvNeXt-S | 0.8604 | 0.8628 |
| `b_aliens` (09b) | ConvNeXt-B + cleaned aliens | 0.8564 | 0.8632 |
| `b_seed2` (09b) | `convnext_b` with another seed | 0.8542 | **0.8652** |

- Seed noise: the same recipe with another seed moves Kaggle by 0.0009 (`r4`), 0.0026 (`aliens`) and 0.0024 (ConvNeXt-B), and changes about 2% of the test predictions. A gain below ~0.003 is not real.
- Cleaned aliens: the images where the alien only covers part of the galaxy, with the alien painted over with the image's own sky (notebook 03), added to the training part of each fold only. The two `aliens` seeds average 0.8601 against 0.8563 for `r4`/`seed2` (+0.004), and EfficientNetV2-S gains +0.0036. ConvNeXt-B gains nothing from them, but they don't hurt, so they stay in the recipe.
- ConvNeXt-B: all 3 runs are above every ConvNeXt-S (0.8628-0.8652, mean 0.8637 against 0.8582). It needs gradient checkpointing to fit in 8 GB and takes 2.7 h for 5 folds on an RTX 2080.
- The out-of-fold F1 gets ConvNeXt-B wrong: its runs have the lowest out-of-fold F1 of all, and `b_seed2` is last out-of-fold and first on Kaggle. The same happens with ensembles: the average of all 15 grey members has the best out-of-fold F1 (0.8656) and only 0.8623 on Kaggle. Our guess: 4,000 test images are in the training set with the teacher's label, a bigger model learns them better, and the out-of-fold F1 can't see that. From here we decide on Kaggle and use the out-of-fold F1 only to spot big drops.

## Next steps

1. Notebook 09c: submit `b3` first (the 3 ConvNeXt-B runs averaged, no training). Then ConvNeXt-B with a better teacher (`new6_with_best`, 0.8643, instead of the 0.8595 model), with 8,000 pseudo-labels instead of 4,000, and with another seed. It also trains EfficientNetV2-M and CAFormer-S18 on all 5 folds: both did well in the fold-1 screening of 09b, but that was out-of-fold only.
2. If the better teacher helps ConvNeXt-B: one more round with the best 09c ensemble as teacher. ConvNeXt-L fits in 8 GB but takes ~9.5 h for 5 folds: only if a night is free.
3. Last 1-2 days: freeze the recipe and write the final blend in notebook 10, built mainly from ConvNeXt-B (adding the older ConvNeXt-S members lowered the score: 0.8623 for all 15 grey members, 0.8634 for the best 6, 0.8652 for one ConvNeXt-B). Run 10 once with `TRAIN_MISSING = False`: every check must say 100%.

Not worth repeating: DINOv2, EfficientNetV2 (21k) next to the Lab8 folds (they already had an EfficientNet), CutMix, MixUp, input 384, cropping, per-class biases or weights, test colour matching, brightness augmentation, less regularisation, layer decay 0.75, RandAugment, TrivialAugment, correcting for the test class shares (`prior`), a fourth round with the same teacher, soft pseudo-labels, dropping suspicious labels, Swin V2-T, ConvNeXt V2-T, choosing ensemble weights on the out-of-fold predictions.
