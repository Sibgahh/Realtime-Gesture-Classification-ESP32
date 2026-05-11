# Realtime Gesture Classification on ESP32

End-to-end pipeline for real-time hand gesture recognition using dual MPU6050
IMUs on an ESP32. Data is recorded from the microcontroller, cleaned and
preprocessed in Python, a small neural network is trained with TensorFlow,
and the resulting model is converted to TensorFlow Lite and deployed back
to the ESP32 for on-device inference.

## Project structure

```
.
├── data/                  # raw / cleaned / processed datasets (gitignored)
├── esp32/
│   ├── firmware/
│   │   ├── data_recorder/ # Arduino sketch for collecting IMU samples
│   │   └── inference/     # Arduino sketch running the TFLite model
│   └── models/            # exported .tflite / C header models
├── python/
│   ├── 1_record.py        # capture serial data from ESP32 to CSV
│   ├── 2_clean.py         # clean and segment raw recordings
│   ├── 3_preprocess.py    # feature extraction / windowing
│   ├── 4_train.py         # train Keras model
│   ├── 5_convert.py       # convert Keras model to TFLite
│   ├── config.py          # shared configuration
│   └── utils/             # helper modules
└── requirements.txt
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate     # Windows
pip install -r requirements.txt
```

## Pipeline

Run the scripts in order:

1. `python python/1_record.py` – record gestures via serial
2. `python python/2_clean.py` – clean and label recordings
3. `python python/3_preprocess.py` – build training tensors
4. `python python/4_train.py` – train the model
5. `python python/5_convert.py` – export to TFLite for the ESP32

Then flash `esp32/firmware/inference/inference.ino` to run inference on device.

## Hardware

- ESP32 dev board
- 2× MPU6050 IMU (I2C, different addresses)
