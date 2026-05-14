"""5_convert.py — Convert trained Keras models to TFLite Micro format.

Steps:
  1. Load each .keras model
  2. Apply post-training integer quantization (int8)
  3. Verify accuracy against test set
  4. Save .tflite to esp32/models/
  5. Generate C headers: model_*_config.h + inference_config.h
     + GestureModel_*.h (model bytes as const unsigned char[])

Run AFTER 4_train.py.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import argparse
import logging
from pathlib import Path

import numpy as np

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from tensorflow import keras

import config
from utils import data_utils

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
log = logging.getLogger(__name__)


# ── Quantized TFLite converter ───────────────────────────────────────────────

def representative_dataset(X_train: np.ndarray, n: int = 100) -> list:
    """Yield n representative samples for INT8 quantization."""
    indices = np.random.choice(len(X_train), min(n, len(X_train)), replace=False)
    for idx in indices:
        yield [X_train[idx].reshape(1, -1).astype(np.float32)]


def convert_to_tflite(model_path: Path,
                      X_train: np.ndarray,
                      save_path: Path,
                      model_name: str) -> Path:
    """Load Keras model, save as Float32 TFLite (no quantization).

    ESP32-S3 has hardware FPU — Float32 natively supported.
    MLP is tiny (7.7K params) — memory not an issue.
    Float32 is simpler and more reliable than INT8 quantization.
    """
    log.info(f"  Loading: {model_path}")
    model = keras.models.load_model(model_path, compile=False)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = []  # No quantization — Float32 only

    log.info("  Converting to Float32 TFLite...")
    tflite_model = converter.convert()

    save_path.write_bytes(tflite_model)
    size_kb = len(tflite_model) / 1024
    log.info(f"  Saved: {save_path}  ({size_kb:.1f} KB)")
    return save_path


def verify_tflite(tflite_path: Path,
                  X_test: np.ndarray,
                  y_test: np.ndarray,
                  model_name: str):
    """Load .tflite, run inference on test set, compare accuracy to Keras."""
    log.info(f"  Verifying {tflite_path.name} on {len(X_test)} test samples...")

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    input_detail  = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]

    correct = 0
    total = len(X_test)

    for i in range(total):
        x = X_test[i:i+1].astype(np.float32)
        interpreter.set_tensor(input_detail['index'], x)
        interpreter.invoke()
        out = interpreter.get_tensor(output_detail['index'])[0]
        pred = int(np.argmax(out))
        if pred == y_test[i]:
            correct += 1

    acc = correct / total
    log.info(f"  TFLite accuracy: {acc:.4f}  ({acc*100:.1f}%)")
    return acc


# ── Main ───────────────────────────────────────────────────────────────────────

def run(args):
    models_dir = Path(config.PATH_MODELS)
    processed_dir = Path(config.PATH_PROCESSED)

    if not (models_dir / 'model_mlp.keras').exists():
        raise FileNotFoundError(
            "No .keras models found. Run python 4_train.py first."
        )

    # Load test data for verification
    X_test = np.load(processed_dir / 'X_test.npy')
    y_test = np.load(processed_dir / 'y_test.npy')
    X_train = np.load(processed_dir / 'X_train.npy')

    # Load scaler params
    scaler_params = data_utils.load_json(processed_dir / 'scaler_params.json')

    # Inference firmware output dir
    firmware_dir = Path(config.PATH_FIRMWARE) / 'inference'
    firmware_dir.mkdir(parents=True, exist_ok=True)

    # Which models to convert
    models_to_convert = []
    if args.models in ('all', 'mlp') and (models_dir / 'model_mlp.keras').exists():
        models_to_convert.append('mlp')
    if args.models in ('all', '1dcnn') and (models_dir / 'model_1dcnn.keras').exists():
        models_to_convert.append('1dcnn')
    if args.models in ('all', 'depthwise') and (models_dir / 'model_depthwise.keras').exists():
        models_to_convert.append('depthwise')

    if not models_to_convert:
        raise RuntimeError(f"No models found to convert. Options: {args.models}")

    results = {}

    for m in models_to_convert:
        model_path = models_dir / f'model_{m}.keras'
        tflite_path = models_dir / f'model_{m}.tflite'

        log.info(f"\n{'='*50}")
        log.info(f"  Converting: {m}")
        log.info(f"{'='*50}")

        try:
            convert_to_tflite(model_path, X_train, tflite_path, m)
            acc = verify_tflite(tflite_path, X_test, y_test, m)
            results[m] = acc
        except Exception as e:
            log.error(f"  Conversion failed for {m}: {e}")
            acc = 0.0
            results[m] = None

        # Generate headers ALWAYS — even if verification failed
        # GestureModel_*.h (C byte array)
        header_path = firmware_dir / f'GestureModel_{m}.h'
        data_utils.tflite_to_c_array(
            tflite_path,
            header_path,
            array_name=f'g_model_{m}',
        )

        # Generate model_*_config.h
        model_config_path = firmware_dir / f'model_{m}_config.h'
        sp_with_version = {**scaler_params}
        sp_with_version['pipeline_version'] = config.PIPELINE_VERSION
        data_utils.generate_model_config_h(
            sp_with_version,
            f'model_{m}',
            model_config_path,
        )

    # Generate unified inference_config.h — includes all pipeline constants
    scaler_params['pipeline_version'] = config.PIPELINE_VERSION
    data_utils.generate_model_config_h(
        scaler_params,
        'inference',
        firmware_dir / 'inference_config.h',
        window_size=config.WINDOW_SIZE,
        step_size=config.STEP_SIZE,
        inference_rate_hz=config.INFERENCE_RATE_HZ,
        motion_threshold=scaler_params.get('motion_threshold', config.MOTION_THRESHOLD_VALUE),
        motion_window=config.MOTION_WINDOW_SIZE,
    )

    # ── Summary ──────────────────────────────────────────────────────────────
    log.info(f"\n{'='*50}")
    log.info("  Conversion complete — Summary")
    log.info(f"{'='*50}")
    for m, acc in results.items():
        tflite_path = models_dir / f'model_{m}.tflite'
        size_kb = tflite_path.stat().st_size / 1024
        acc_str = f"{acc*100:.1f}%" if acc is not None else "N/A"
        log.info(f"  {m:12s}: {acc_str} accuracy  |  {size_kb:.1f} KB")

    log.info(f"\n  Files generated in {firmware_dir}/:")
    for f in sorted(firmware_dir.glob('*.h')):
        log.info(f"    {f.name}")

    log.info(f"\n  TFLite files in {models_dir}/:")
    for f in sorted(models_dir.glob('*.tflite')):
        size_kb = f.stat().st_size / 1024
        log.info(f"    {f.name}  ({size_kb:.1f} KB)")

    log.info(f"\n  Next: Load esp32/firmware/inference/ into Arduino IDE")
    log.info(f"  Open inference.ino, set #define ACTIVE_MODEL to your chosen model.")
    log.info(f"  Compile and upload to ESP32-S3.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Convert Keras models to TFLite Micro for ESP32-S3")
    parser.add_argument(
        '--models', '-m', default='all',
        choices=['all', 'mlp', '1dcnn', 'depthwise'],
        help="Which model(s) to convert (default: all)"
    )
    run(parser.parse_args())
