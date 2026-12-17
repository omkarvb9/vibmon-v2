# Vibration Monitor v2: on-device vibration classification on an ESP32

Low-cost condition monitoring that **decides on the microcontroller**: an ESP32 samples an
MPU6050 accelerometer at 1 kHz, computes FFT band-energy features with ESP-DSP, and classifies
the vibration with an int8-quantised neural network running in TensorFlow Lite Micro.
No PC or cloud in the loop.

Successor to my B.Eng. thesis system (ESP32 + Streamlit, where all analysis ran on the PC).

## Status

- [x] FIFO-based 1 kHz acquisition with recovery from I2C errors (ESP-IDF, FreeRTOS)
- [x] On-device FFT feature extraction, verified against a NumPy reference on every frame
- [x] Binary, CRC-protected data logging to the PC
- [x] Int8 model trained, quantised and running on the ESP32
- [x] Leave-one-session-out cross-validation
- [x] Data-quality check (RMS timeline) and cleaned dataset
- [x] Proof-of-concept dataset: phone vibration motor (idle / vibrate / handheld)
- [ ] Logarithmically spaced frequency bands
- [ ] Real machine dataset (motor imbalance / looseness)

## Results (proof of concept: phone vibration motor)

**Accuracy on unseen recording sessions (leave-one-session-out, 3 folds, int8): 98.6 % +- 0.8 %**

Each fold trains on two recording sessions and tests on the third, which the model has never seen
(about 635 test windows per fold). This is stricter than splitting inside each recording.

| Metric | Value |
|---|---|
| Accuracy, unseen sessions (int8 / float32) | 98.6 % +- 0.8 % / 98.6 % +- 0.7 % |
| Recall per class (int8) | handheld 98.4 %, idle 98.4 %, vibrate 98.9 % |
| Sample rate (measured) | 1000.0–1000.5 Hz, 0 FIFO overflows, 0 I2C errors |
| Sensor noise floor at rest (RMS) | 0.003 / 0.003 / 0.005 g (x / y / z) |
| Feature extraction (1024 samples, 3 axes) | 1.5 ms |
| Inference (int8 MLP, 2,147 parameters) | 0.47 ms |
| Total processing per 1.024 s window | ~2 ms (≈0.2 % of one core) |
| Model size in flash / tensor arena in RAM | 5,976 bytes / 1,324 bytes |
| C vs. Python feature difference | < 1e-5 (max, across all recordings) |

Int8 quantisation made the model 4x smaller with no measurable accuracy loss.

Confusion matrix (int8, summed over all three folds, rows = true class):

```
            handheld   idle   vibrate
handheld       627       9        1
idle            10     622        0
vibrate          6       1      630
```

The remaining errors are mostly `idle` vs. `handheld`. Their difference (hand tremor) lies entirely
below ~30 Hz, which the current features squeeze into a single 31.25 Hz band per axis.

## Data quality: the model was right, the label was wrong

The first cross-validation run gave **95.9 % +- 2.8 %**, with one fold at only 92.1 % and
`vibrate` as the *weakest* class (recall 91.8 %), although it is by far the easiest to detect.
An RMS timeline of every recording (`tools/inspect_rms.py`) showed why:

![RMS timeline with vibration dropout](images/rms_timeline_dropout.png)

In one `vibrate` recording the phone stopped vibrating for about 12 s (blue line, bottom panel).
Those ~50 windows were labelled `vibrate` but contained no vibration, and the model classified them
as `idle` or `handheld`, which was correct. The earlier split (testing only on the last 15 % of
each recording) could not reveal this, because the gap fell into the training part.

After moving that recording to `tools/data_rejected/` and re-recording the session:

| | Before | After |
|---|---|---|
| Accuracy, unseen sessions (int8) | 95.9 % +- 2.8 % | 98.6 % +- 0.8 % |
| Worst fold | 92.1 % | 97.6 % |
| `vibrate` recall | 91.8 % | 98.9 % |

Other cleaning steps: `train.py` trims 2 s at the start and end of every recording, where the phone
is still being picked up or put down.

## What the data looks like

![Average spectrum per class](images/spectra_phone.png)

- **vibrate**: phone motor at ~200 Hz (~12,000 rpm), its speed drifting slightly (double peak,
  broad skirt), plus the 2nd harmonic at ~400 Hz, attenuated by the sensor's 260 Hz bandwidth.
- **handheld**: extra energy below ~30 Hz from hand movement and physiological tremor.
- **idle**: flat sensor noise floor.

## Architecture

```
MPU6050 --I2C 400 kHz--> [FIFO, 1 kHz] --burst read every 20 ms--> acq_task (core 1, prio 10)
                                                                      | ping-pong buffers (2 x 1024 samples)
                                                                      v
                       proc_task (core 0, prio 5): mean removal -> Hann window -> FFT (2 FFTs for 3 axes)
                                                   -> 16 log band energies per axis (48 features)
                                                   -> STREAM mode: CRC-framed binary to PC
                                                   -> INFER mode: int8 MLP (48-32-16-3) -> class
```

Design decisions:

- **Sensor-clocked sampling.** The MPU6050 fills its FIFO at exactly 1 kHz; the ESP32 collects
  bursts every 20 ms. No timing jitter from the MCU, about 50 I2C transactions per second instead of 1000.
- **Two FFTs for three axes.** X and Y go into the real and imaginary parts of one complex FFT and
  are separated afterwards using conjugate symmetry.
- **Training/serving parity.** The same features are implemented in C (firmware) and NumPy
  (training). In stream mode the device also sends its own features, and the logger checks them
  against the Python version on every frame.
- **Robust acquisition.** A failed I2C read can leave the FIFO misaligned by a few bytes, which
  silently turns all following samples into noise. The driver resynchronises the FIFO after any
  error and flags the gap, so broken data never reaches training.
- **Honest evaluation.** The deployment model uses a time-based split inside each recording
  (overlapping windows never land in both training and test data); the reported accuracy comes from
  leave-one-session-out cross-validation on completely unseen recordings.

## Repository layout

```
firmware/                    ESP-IDF project (C, FreeRTOS)
  main/main.c                  tasks, ping-pong buffering, mode switch
  main/mpu6050.c               FIFO-based sensor driver (i2c_master API)
  main/spectral_features.c     FFT features (must match tools/features.py)
  main/stream.c                binary frames + CRC16 over UART
  main/ml.cc                   TensorFlow Lite Micro wrapper
  main/model_data.cc           trained model, generated by tools/train.py
tools/
  features.py                  reference feature pipeline (NumPy)
  logger.py                    record labelled data, live C/Python parity check
  plot_spectra.py              average spectrum per class
  inspect_rms.py               data-quality check: vibration strength over time per recording
  train.py                     train, int8-quantise, export the model to the firmware;
                               --cv for leave-one-session-out cross-validation
images/                        figures used in this README
```

## Build and run

Requires ESP-IDF v5.3+ (tested with v6.1.1) and Python 3.11–3.13.

```bash
# firmware
cd firmware
idf.py set-target esp32
idf.py menuconfig            # "Vibration Monitor v2": mode (stream / inference) and I2C pins
idf.py build flash monitor

# PC tools
cd tools
python -m venv .venv && .venv\Scripts\activate     # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt matplotlib
python logger.py --port COM4 --label idle --seconds 60     # firmware in stream mode
python plot_spectra.py
python inspect_rms.py                                     # check every recording before training
python train.py --cv                                      # honest accuracy on unseen sessions
python train.py                                           # writes firmware/main/model_data.cc
```

Wiring (ESP32 DevKit): GY-521 VCC to 3V3, GND to GND, SDA to GPIO 21, SCL to GPIO 22.

## Limitations and next steps

- **Proof-of-concept data.** A phone motor is an easy target; real machine faults are subtler.
- **Small dataset.** Three one-minute sessions per class, all recorded on the same evening with
  the same phone and mounting.
- **Linear frequency bands.** 16 equal bands of 31.25 Hz put everything below 31 Hz into one
  number per axis, which limits low-frequency classes like `handheld`. Log-spaced bands are next.
- **Sensor bandwidth.** The MPU6050 accelerometer is limited to 260 Hz: suitable for imbalance,
  misalignment and looseness (1x to 4x running speed), not for bearing defect frequencies.
