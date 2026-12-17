idf_component_register(
    SRCS "main.c" "mpu6050.c" "spectral_features.c" "stream.c" "ml.cc" "model_data.cc"
    INCLUDE_DIRS "."
    REQUIRES esp_driver_i2c esp_driver_uart esp_timer
)
