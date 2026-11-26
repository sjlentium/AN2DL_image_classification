# AN2DL Image Classification Challenge

Classify images of pasta into **10 classes**. The metric we track is the **weighted F1 score**, because the classes are unbalanced.

**Data at a glance:** 4,328 training images and 14,736 test images, all resized to 128×128 RGB.
Gnocchi is the largest class (744 images, 17%) and Penne the smallest (83), a 9-to-1 imbalance.

---

## What's in the repo

| File                                | What it is                                                                       |
|-------------------------------------|----------------------------------------------------------------------------------|
| `AN2DL_Challenge_Starter_GPU.ipynb` | Main notebook. Needs a CUDA GPU (Colab, Kaggle or a local GPU). Uses mixed precision. |
| `AN2DL_Challenge_Starter_CPU.ipynb` | The same notebook, set up to run on the CPU only. Use it to explore and debug, not to train. |
| `aliens.txt`                        | Every training image that contains an "alien". 332 images. |
| `aliens_to_be_removed.txt`          | The subset of aliens we think should be removed from training. 149 images. |
| `requirements.txt`                  | Python dependencies.                                                             |
| `submission_7570.csv`               | A past submission, kept for reference. The number in the name is its leaderboard score (0.7570). |

**If you change one notebook, make the same change in the other one.**

---

## Setup

```bash
git clone https://github.com/sjlentium/AN2DL_image_classification.git
cd AN2DL_image_classification
pip install -r requirements.txt
```

**Data.** The notebook looks for the dataset in `../an2dl2627` (a folder next to the repo).
If that folder isn't there, it downloads the data with `kagglehub`. For that to work you need to:
1. join the `an2dl2627` competition on Kaggle and accept its rules, and
2. set up your Kaggle API token (`~/.kaggle/kaggle.json`, or the `KAGGLE_USERNAME` / `KAGGLE_KEY` environment variables).

The first run caches the resized images in `cache_128.npz`, inside the data folder, so later runs load in seconds.

On Colab or Kaggle, open the GPU notebook. Its first cell installs the extra packages.

---

## How the notebook is organised

Run the cells from top to bottom. The sections are:

1. **Libraries Import**: seeds (`SEED = 42`), device, plot style, and `weights_path()`.
2. **Data Loading**: reads `train.csv` and the images, and builds or loads the cache.
3. **Exploration**: class counts and sample images.
4. **Aliens**: how many training images have an alien, and how they spread across the classes. The test set has no aliens.
5. **Data Preprocessing**:
   - **`TRAINING_SET`** sets which images we train on:
     - `'train'`: all the images
     - `'train_aliens'`: removes the images in `aliens_to_be_removed.txt`
     - `'train_aliens_all'`: removes every image in `aliens.txt`
   - A stratified 80/20 train/validation split.
   - ImageNet normalisation.
   - The augmentation sets: `Geometric`, `Photometric`, `Erasing`, `Three families`, `All`.
6. **Model Building**: three architectures, which you choose with `make_model(arch)`:
   - `'ffnn'`: a feed-forward baseline
   - `'cnn'`: a small 4-layer CNN
   - anything else: `StarClassifier`, an ImageNet-pre-trained **EfficientNet-B0** with a new classifier head. You can freeze some stages or the batch norms.
7. **Hyperparameters and Training**: `fit()` handles early stopping on the validation F1, live plots and an optional LR scheduler. `predict_proba()` supports test-time augmentation (flips and 90° rotations).
8. **Experiments 1 to 4**: FFNN, then the CNN, then the CNN with each augmentation set, then the CNN with AdamW. A **Results Comparison** table and validation curves follow.
9. **Hyperparameter Tuning**: Optuna (TPE sampler with a median pruner, 15 trials of 8 epochs) on EfficientNet-B0. It tunes the batch size, learning rate, dropout, weight decay, label smoothing and augmentation.
10. **Cross-Validation**: 5-fold stratified CV of the best Optuna configuration (30 epochs, cosine LR). It reports the out-of-fold metrics and a confusion matrix.
11. **Inference**: averages the 5 fold models, with TTA, over the test set and writes `submission.csv` (`id,label`).

> Sections 9 and 10 train many EfficientNets. Run them on a GPU.

---

## Saved weights

Every trained model is saved to `models/<name>.pt`. `weights_path()` builds the file name from the experiment name, for example `models/simple_cnn.pt` or `models/split_1.pt`.
Load one with:

```python
model = make_model('cnn')
model.load_state_dict(torch.load('models/simple_cnn.pt', map_location=device))
```

**Don't commit `models/`.** Share weights through the team's shared drive instead.

---

## Working together

- **Pull before you start.** Notebooks merge badly, so tell the others which notebook you're editing.
- **Change one thing at a time** and record the validation F1 in the Results Comparison table. Then we can see what helped.
- **Name your submissions** `submission_<score>.csv` once you know their leaderboard score, like `submission_7570.csv`.
- To try a new idea, add a new `## Experiment N` section. Don't edit an existing one.
