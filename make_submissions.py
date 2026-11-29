"""Kaggle submissions on the CPU or GPU, one per saved model in models/, plus a few ensembles.

Usage (from this folder):
    python make_submissions.py                      # every .pt in models/ without an existing submission
    python make_submissions.py --models resnet50 densenet121
    python make_submissions.py --tta flips          # TTA: none (default), mirror, flips, dihedral (each view = one more pass)
    python make_submissions.py --device cuda        # GPU inference (default: cuda if available)

Writes submissions/submission_<model>.csv and the ensembles. Test probabilities of each model are
kept in submissions/probs/, so a second run (e.g. with other ensembles) only computes what is new.
Before predicting the test set, each model is scored on the validation split of the notebook
(train_aliens_all, 20%, seed 42): the *split_* models are CV folds that trained on part of it,
so their score is not comparable and is not used to rank them.
"""
import argparse
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch import nn

SEED = 42
IMAGE_SIZE = 256
NUM_CLASSES = 10
INPUT_SHAPE = (3, IMAGE_SIZE, IMAGE_SIZE)
HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE / 'models'
OUT_DIR = HERE / 'submissions'
PROBS_DIR = OUT_DIR / 'probs'
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# Same views as the notebook's TTA dictionary. 'dihedral' is the 8 symmetries of a square (the old 'full',
# flips + rotations, had the 180-degree turn twice and missed the two transposes)
TTA = {
    'none': [],
    'mirror': [lambda x: x.flip(-1)],
    'flips': [lambda x: x.flip(-1), lambda x: x.flip(-2), lambda x: x.flip(-1).flip(-2)],
    'dihedral': [*[lambda x, k=k: torch.rot90(x, k, dims=(-2, -1)) for k in (1, 2, 3)],
                 lambda x: x.flip(-1), lambda x: x.flip(-2),
                 lambda x: x.transpose(-2, -1), lambda x: x.flip(-1).flip(-2).transpose(-2, -1)],
}

# Pretrained architectures, recognised from the start of the model name (longest match first)
ARCHS = sorted(['efficientnet_b0', 'efficientnet_b2', 'efficientnet_v2_s', 'resnet50', 'resnext50_32x4d', 'densenet121',
                'convnext_tiny', 'regnet_y_3_2gf'], key=len, reverse=True)


def is_split(name):
    """CV fold models: split_3, densenet121_split_3, ..."""
    return re.search(r'(^|_)split_\d+$', name) is not None


def crop_size(name):
    """Centre crop a model was trained with, from its name (e.g. densenet121_centre_crop_220), or None."""
    match = re.search(r'crop_?(\d+)', name)
    return int(match.group(1)) if match else None


# ----- Architectures, as defined in AN2DL_Challenge_Lab8_GPU.ipynb -----
class FeedForwardClassifier(nn.Module):
    def __init__(self, input_shape, hidden_size, num_classes, dropout_rate=0.0):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(int(np.prod(input_shape)), hidden_size), nn.ReLU(),
                                 nn.Dropout(dropout_rate), nn.Linear(hidden_size, num_classes))

    def forward(self, x):
        return self.net(x)


class SimpleCNN(nn.Module):
    def __init__(self, input_shape, num_classes, dropout_rate=0.2):
        super().__init__()
        layers, channels = [], input_shape[0]
        for i, filters in enumerate([16, 32, 64, 128]):
            layers += [nn.Conv2d(channels, filters, kernel_size=3, padding=1), nn.ReLU()]
            if i < 3:
                layers.append(nn.MaxPool2d(2))
            channels = filters
        self.features = nn.Sequential(*layers)
        side = input_shape[1] // 8
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout_rate),
                                        nn.Linear(channels * side * side, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


class ResidualUnit(nn.Module):
    def __init__(self, in_channels, filters):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, filters, 3, padding=1, bias=False), nn.BatchNorm2d(filters), nn.ReLU(),
            nn.Conv2d(filters, filters, 3, padding=1, bias=False), nn.BatchNorm2d(filters))
        self.shortcut = nn.Identity() if in_channels == filters else nn.Sequential(
            nn.Conv2d(in_channels, filters, 1, bias=False), nn.BatchNorm2d(filters))

    def forward(self, x):
        return F.relu(self.body(x) + self.shortcut(x))


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, filters, stack=2):
        super().__init__()
        self.block = nn.Sequential(*[ResidualUnit(in_channels if i == 0 else filters, filters) for i in range(stack)],
                                   nn.MaxPool2d(2))

    def forward(self, x):
        return self.block(x)


class Network(nn.Module):
    def __init__(self, input_shape, num_classes, filters=32, blocks=3, stack=2):
        super().__init__()
        self.stem = nn.Identity()
        channels, layers = input_shape[0], []
        for i in range(blocks):
            layers.append(ResidualBlock(channels, filters * 2 ** i, stack=stack))
            channels = filters * 2 ** i
        self.blocks = nn.Sequential(*layers)
        self.final = nn.Identity()
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(channels, num_classes))

    def forward(self, x):
        return self.head(self.final(self.blocks(self.stem(x))))


class StarClassifier(nn.Module):
    """Torchvision backbone with the notebook's Dropout + Linear classifier (weights come from the .pt file)."""

    def __init__(self, arch):
        super().__init__()
        self.backbone = backbone = getattr(torchvision.models, arch)(weights=None)
        if arch.startswith('efficientnet'):
            backbone.classifier = nn.Sequential(nn.Dropout(), nn.Linear(backbone.classifier[-1].in_features, NUM_CLASSES))
        elif arch.startswith(('resnet', 'resnext')):
            backbone.fc = nn.Sequential(nn.Dropout(), nn.Linear(backbone.fc.in_features, NUM_CLASSES))
        elif arch.startswith('densenet'):
            backbone.classifier = nn.Sequential(nn.Dropout(), nn.Linear(backbone.classifier.in_features, NUM_CLASSES))
        elif arch.startswith('convnext'):
            backbone.classifier[-1] = nn.Sequential(nn.Dropout(),
                                                    nn.Linear(backbone.classifier[-1].in_features, NUM_CLASSES))
        elif arch.startswith('regnet'):
            backbone.fc = nn.Sequential(nn.Dropout(), nn.Linear(backbone.fc.in_features, NUM_CLASSES))

    def forward(self, x):
        return self.backbone(x)


def build_model(name, state, device):
    """Pick the architecture from the file name, or from the layer names and shapes of the weights."""
    keys = list(state)
    if keys[0].startswith('net.'):
        model = FeedForwardClassifier(INPUT_SHAPE, state['net.1.weight'].shape[0], NUM_CLASSES)
    elif keys[0].startswith('features.'):
        model = SimpleCNN(INPUT_SHAPE, NUM_CLASSES)
    elif keys[0].startswith('blocks.'):
        model = Network(INPUT_SHAPE, NUM_CLASSES)
    elif any(name.startswith(arch) for arch in ARCHS):
        # e.g. densenet121, densenet121_split_3, convnext_tiny, densenet121_random_crop_220_cleaned_aliens
        model = StarClassifier(next(arch for arch in ARCHS if name.startswith(arch)))
    elif 'backbone.features.0.0.weight' in state:
        # EfficientNet-B0 (transfer_learning, fine_tuning, split_*) or B2: told apart by the classifier input size
        model = StarClassifier('efficientnet_b2' if state['backbone.classifier.1.weight'].shape[1] == 1408
                               else 'efficientnet_b0')
    else:
        raise ValueError(f"Cannot tell the architecture of {name}")
    model.load_state_dict(state)
    return model.eval().to(device=device, memory_format=torch.channels_last)


# ----- Data -----
def load_data(data_dir):
    train = pd.read_csv(data_dir / 'train.csv')
    test_ids = np.array(sorted(p.stem for p in (data_dir / 'test').glob('*.png')))
    cache = data_dir / f'cache_{IMAGE_SIZE}.npz'
    if cache.exists():
        print(f"Loading the image cache {cache} (it can take a few minutes)...")
        with np.load(cache) as data:
            if 'test_ids' in data and np.array_equal(data['test_ids'], test_ids):
                return train, test_ids, data['X'], data['X_test']

    def read(folder, ids):
        def one(i):
            with Image.open(f"{folder}/{i}.png") as image:
                return np.asarray(image.convert('RGB').resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR))
        with ThreadPoolExecutor(8) as pool:
            return np.stack(list(pool.map(one, ids)))

    print("Reading the PNG images...")
    return train, test_ids, read(data_dir / 'train', train['id']), read(data_dir / 'test', test_ids)


def validation_split(train, X):
    """The notebook's validation images: train_aliens_all (aliens.txt left out), then 20% stratified, seed 42."""
    with open(HERE / 'aliens.txt') as f:
        aliens = {line.strip() for line in f if line.strip()}
    keep = np.flatnonzero(~train['id'].astype(str).str.removeprefix('train_').isin(aliens).to_numpy())
    y = train['label'].to_numpy().astype(np.int64)[keep]
    _, val_idx = train_test_split(np.arange(len(y)), test_size=0.2, random_state=SEED, stratify=y)
    return X[keep][val_idx], y[val_idx]


@torch.inference_mode()
def probabilities(model, images, views, batch_size, label='', crop=None):
    """Softmax averaged over the image and its TTA views; `images` is (n, h, w, 3) uint8, centre-cropped to `crop`."""
    out, start = [], time.time()
    for i in range(0, len(images), batch_size):
        x = torch.from_numpy(images[i:i + batch_size]).permute(0, 3, 1, 2).float().div_(255)
        if crop is not None:
            top, left = (x.shape[-2] - crop) // 2, (x.shape[-1] - crop) // 2
            x = x[..., top:top + crop, left:left + crop]
        x = x.to(next(model.parameters()).device)
        mean = MEAN.to(x.device)
        std = STD.to(x.device)
        x = ((x - mean) / std).contiguous(memory_format=torch.channels_last)
        out.append(torch.stack([torch.softmax(model(v), dim=1) for v in [x] + [t(x) for t in views]]).mean(0))
        done = min(i + batch_size, len(images))
        eta = (time.time() - start) / done * (len(images) - done)
        print(f"\r  {label} {done}/{len(images)}  ETA {eta / 60:4.1f} min ", end='', flush=True)
    print()
    return torch.cat(out).cpu()


def save_submission(name, test_ids, probs):
    path = OUT_DIR / f'submission_{name}.csv'
    pd.DataFrame({'id': test_ids, 'label': probs.argmax(1).numpy()}).to_csv(path, index=False)
    print(f"  -> {path.relative_to(HERE)}")


def has_submission(name):
    """Whether this model already has a plain or numbered submission file."""
    pattern = re.compile(rf'^submission_{re.escape(name)}(?:_\d+)?\.csv$')
    return any(pattern.fullmatch(path.name) for path in OUT_DIR.glob('submission_*.csv'))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--models', nargs='+', help='model names in models/ (without .pt)')
    parser.add_argument('--all', action='store_true', help='accepted for compatibility; all models are now the default')
    parser.add_argument('--tta', default='none', choices=TTA, help='test-time augmentation views (default: none; flips = 4x slower)')
    parser.add_argument('--no-val', action='store_true', help='skip the validation scores')
    parser.add_argument('--top', type=int, default=3, help='size of the best-of ensemble (default 3)')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--data-dir', default=str(HERE.parent / 'an2dl2627'))
    parser.add_argument('--device', default='auto', choices=('auto', 'cuda', 'cpu'),
                        help='inference device (default: CUDA if available)')
    args = parser.parse_args()

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        if args.device == 'cuda' and not torch.cuda.is_available():
            raise SystemExit("CUDA was requested but is not available")
        device = torch.device(args.device)
    torch.set_num_threads(os.cpu_count())
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    available = sorted(p.stem for p in MODELS_DIR.glob('*.pt'))
    names = available if args.all or not args.models else args.models
    missing = [n for n in names if n not in available]
    if missing:
        raise SystemExit(f"Not in models/: {missing}. Available: {available}")
    skipped = [name for name in names if has_submission(name)]
    names = [name for name in names if name not in skipped]
    if skipped:
        print(f"Skipping models with existing submissions: {skipped}")
    if not names:
        print("No models to process.")
        return
    device_label = f"{torch.cuda.get_device_name(0)}" if device.type == 'cuda' else f"{torch.get_num_threads()} CPU threads"
    print(f"Models: {names}\nTTA: {args.tta} ({len(TTA[args.tta]) + 1} views), Device: {device} ({device_label})")

    OUT_DIR.mkdir(exist_ok=True)
    PROBS_DIR.mkdir(exist_ok=True)
    train, test_ids, X, X_test = load_data(Path(args.data_dir))
    X_val, y_val = (None, None) if args.no_val else validation_split(train, X)
    del X
    views = TTA[args.tta]

    test_probs, val_f1 = {}, {}
    for name in names:
        print(f"\n===== {name} =====")
        model = build_model(name, torch.load(MODELS_DIR / f'{name}.pt', map_location='cpu', weights_only=True), device)
        crop = crop_size(name)
        if crop:
            print(f"  centre crop {crop} x {crop}")
        if X_val is not None:
            val_pred = probabilities(model, X_val, views, args.batch_size, 'validation', crop).argmax(1).numpy()
            val_f1[name] = f1_score(y_val, val_pred, average='weighted')
            note = '  (CV fold: trained on part of these images)' if is_split(name) else ''
            print(f"  validation F1 (weighted): {val_f1[name]:.4f}{note}")

        # Reuse the test probabilities of an earlier run with the same model file and TTA
        cached = PROBS_DIR / f'{name}_{args.tta}.pt'
        weights_time = (MODELS_DIR / f'{name}.pt').stat().st_mtime
        if cached.exists() and cached.stat().st_mtime > weights_time:
            test_probs[name] = torch.load(cached)
            print("  test probabilities reused from an earlier run")
        else:
            test_probs[name] = probabilities(model, X_test, views, args.batch_size, 'test', crop)
            torch.save(test_probs[name], cached)
        save_submission(name, test_ids, test_probs[name])

    # Ensembles: the five CV splits, and the best single models by validation F1
    print("\n===== Ensembles =====")
    splits = [n for n in test_probs if is_split(n)]
    if len(splits) > 1:
        save_submission('ensemble_splits', test_ids, sum(test_probs[n] for n in splits) / len(splits))
    ranked = sorted((n for n in val_f1 if not is_split(n)), key=val_f1.get, reverse=True)
    if len(ranked) >= 2:
        top = ranked[:args.top]
        print(f"  best {len(top)} by validation F1: {top}")
        save_submission(f'ensemble_top{len(top)}', test_ids, sum(test_probs[n] for n in top) / len(top))
        if splits:
            members = top + splits
            save_submission(f'ensemble_top{len(top)}_splits', test_ids,
                            sum(test_probs[n] for n in members) / len(members))

    if val_f1:
        print("\nValidation F1 (weighted), best first:")
        for n in sorted(val_f1, key=val_f1.get, reverse=True):
            print(f"  {n:<30} {val_f1[n]:.4f}{'  (CV fold, not comparable)' if is_split(n) else ''}")


if __name__ == '__main__':
    main()
