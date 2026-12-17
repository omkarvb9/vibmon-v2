## Status

- [x] FIFO-based 1 kHz acquisition (MPU6050, ESP-IDF, FreeRTOS)
- [x] On-device FFT feature extraction
- [x] Robust recovery from I2C errors (FIFO resync)
- [ ] Data collection
- [ ] Model training + int8 quantisation
- [ ] On-device inference results

## Results so far

| Metric | Value |
|---|---|
| Sample rate (measured) | 1000.0–1000.4 Hz |
| Sensor noise floor at rest (RMS) | 0.003 / 0.003 / 0.005 g (x/y/z) |
| Feature extraction (2 FFTs, 3 axes, 1024 samples) | 1.47 ms (≈0.14 % CPU) |
| FIFO overflows / I2C errors (30 s run) | 0 / 0 |
| Inference time | _pending_ |
| Model size / tensor arena | _pending_ |
| Test accuracy float32 / int8 | _pending_ |