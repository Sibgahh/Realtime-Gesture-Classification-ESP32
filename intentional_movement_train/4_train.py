"""4_train.py — Train 3 gesture classification models.

Models:  MLP, 1D CNN, Depthwise Separable CNN
All are ESP32-S3 real-time viable (LSTM excluded).
Loads pre-processed windows from data/processed/.
Saves .keras checkpoints and training history plots.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Suppress TF debug logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.models import Sequential
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

import config
from utils import data_utils

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
log = logging.getLogger(__name__)


# ── Data loading ────────────────────────────────────────────────────────────────

def load_data():
    in_dir = Path(config.PATH_PROCESSED)
    X_train = np.load(in_dir / 'X_train.npy')
    X_test  = np.load(in_dir / 'X_test.npy')
    y_train = np.load(in_dir / 'y_train.npy')
    y_test  = np.load(in_dir / 'y_test.npy')
    log.info(f"  X_train={X_train.shape}, X_test={X_test.shape}")
    log.info(f"  y_train unique: {np.unique(y_train)}")
    return X_train, X_test, y_train, y_test


# ── Callbacks factory ──────────────────────────────────────────────────────────

def make_callbacks(model_name: str, model_dir: Path) -> list:
    return [
        EarlyStopping(
            monitor='val_loss',
            patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1),
        keras.callbacks.ModelCheckpoint(
            model_dir / f'{model_name}_best.keras',
            monitor='val_loss',           # ← was val_accuracy (volatile, causes early stops)
            save_best_only=True,
            verbose=0,
        ),
    ]


# ── Model 1: MLP — PRIMARY ────────────────────────────────────────────────────

def build_mlp(input_dim: int, num_classes: int) -> keras.Model:
    model = Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation='softmax'),
    ])
    return model


# ── Model 2: 1D CNN ────────────────────────────────────────────────────────────

def build_1dcnn(input_dim: int, num_classes: int) -> keras.Model:
    """Conv1D on (input_dim, 1) — uses Conv2D wrapper under TFLite Micro."""
    model = Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Reshape((input_dim, 1)),
        layers.Conv1D(32, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        layers.Conv1D(64, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        layers.Conv1D(64, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling1D(),
        layers.Dense(num_classes, activation='softmax'),
    ])
    return model


# ── Model 3: Depthwise Separable CNN ──────────────────────────────────────────

def build_depthwise(input_dim: int, num_classes: int) -> keras.Model:
    """SeparableConv2D — hardware-accelerated on Xtensa LX6 via native Conv2D."""
    model = Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Reshape((input_dim, 1, 1)),
        layers.SeparableConv2D(32, (3, 1), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 1)),
        layers.SeparableConv2D(64, (3, 1), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 1)),
        layers.GlobalAveragePooling2D(),
        layers.Dense(num_classes, activation='softmax'),
    ])
    return model


# ── Training loop ────────────────────────────────────────────────────────────

def train_model(model_fn, model_name: str, X_train, y_train, X_test, y_test,
                model_dir: Path):
    log.info(f"\n{'='*50}")
    log.info(f"  Training: {model_name}")
    log.info(f"{'='*50}")

    # ── Class weights (balanced — penalize over-represented classes less) ───
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train),
        y=y_train,
    )
    class_weight_dict = dict(enumerate(class_weights))
    log.info(f"  Class weights: {class_weight_dict}")

    t0 = time.time()
    model = model_fn(config.NUM_FEATURES, config.NUM_CLASSES)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=['accuracy'],
    )
    model.summary(print_fn=log.info)

    history = model.fit(
        X_train, y_train,
        class_weight=class_weight_dict,    # ← balanced class weighting
        validation_data=(X_test, y_test),
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        callbacks=make_callbacks(model_name, model_dir),
        verbose=1,
    )

    elapsed = time.time() - t0

    # ── Evaluate ────────────────────────────────────────────────────────────
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)

    acc = float(np.mean(y_pred == y_test))
    log.info(f"\n  Test accuracy: {acc:.4f}  ({elapsed:.1f}s)")

    # Per-class report
    target_names = [config.IDX_TO_LABEL[i] for i in range(config.NUM_CLASSES)]
    report = classification_report(
        y_test, y_pred, target_names=target_names, digits=3
    )
    log.info(f"\n  Classification report:\n{report}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    log.info(f"  Confusion matrix:\n{cm}")

    # Save model
    save_path = model_dir / f'model_{model_name}.keras'
    model.save(save_path, save_format='keras_v3')
    log.info(f"  Saved: {save_path}")

    # Save training history as JSON
    hist_path = model_dir / f'model_{model_name}_history.json'
    with open(hist_path, 'w') as f:
        json.dump({k: [float(x) for x in v] for k, v in history.history.items()}, f, indent=2)

    # Plot
    _plot_history(history, model_name, model_dir)

    return model, history, acc


def _plot_history(history, model_name: str, out_dir: Path):
    h = history.history
    epochs = range(1, len(h['loss']) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f'{model_name} — Training', fontsize=13)

    axes[0].plot(epochs, h['loss'], label='Train loss', linewidth=2)
    axes[0].plot(epochs, h['val_loss'], label='Val loss', linewidth=2)
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss'); axes[0].legend(); axes[0].grid(True)
    axes[0].set_title('Loss')

    axes[1].plot(epochs, h['accuracy'], label='Train acc', linewidth=2)
    axes[1].plot(epochs, h['val_accuracy'], label='Val acc', linewidth=2)
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy'); axes[1].legend(); axes[1].grid(True)
    axes[1].set_title('Accuracy')

    plt.tight_layout()
    plt.savefig(out_dir / f'model_{model_name}_training.png', dpi=120)
    plt.close()


# ── Main ────────────────────────────────────────────────────────────────────────

def run(args):
    models_dir = Path(config.PATH_MODELS)
    models_dir.mkdir(parents=True, exist_ok=True)

    log.info("=== Loading processed data ===")
    X_train, X_test, y_train, y_test = load_data()

    results = {}

    # ── Model 1: MLP ─────────────────────────────────────────────────────────
    if args.models in ('all', 'mlp'):
        model, history, acc = train_model(
            build_mlp, config.MODEL_MLP,
            X_train, y_train, X_test, y_test,
            models_dir,
        )
        results[config.MODEL_MLP] = acc
        del model  # free memory

    # ── Model 2: 1D CNN ────────────────────────────────────────────────────────
    if args.models in ('all', '1dcnn'):
        model, history, acc = train_model(
            build_1dcnn, config.MODEL_1DCNN,
            X_train, y_train, X_test, y_test,
            models_dir,
        )
        results[config.MODEL_1DCNN] = acc
        del model

    # ── Model 3: Depthwise CNN ───────────────────────────────────────────────
    if args.models in ('all', 'depthwise'):
        model, history, acc = train_model(
            build_depthwise, config.MODEL_DEPTHWISE,
            X_train, y_train, X_test, y_test,
            models_dir,
        )
        results[config.MODEL_DEPTHWISE] = acc
        del model

    # ── Summary ──────────────────────────────────────────────────────────────
    log.info(f"\n{'='*50}")
    log.info("  Training complete — Results summary")
    log.info(f"{'='*50}")
    best_model = None
    for name, acc in sorted(results.items(), key=lambda x: -x[1]):
        log.info(f"  {name:12s}: {acc:.4f}  ({acc*100:.1f}% accuracy)")
        if best_model is None or acc > results[best_model]:
            best_model = name

    log.info(f"\n  Best model: {best_model}  ({results[best_model]*100:.1f}%)")
    log.info(f"\n  Model files: {list(models_dir.glob('model_*.keras'))}")
    log.info(f"  Next: run python 5_convert.py to convert to TFLite Micro.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train 3 gesture models")
    parser.add_argument(
        '--models', '-m', default='all',
        choices=['all', 'mlp', '1dcnn', 'depthwise'],
        help="Which model(s) to train (default: all)"
    )
    run(parser.parse_args())
