# FieldLeaf ESP32 Wiring & Bench Safety Guide

> **Status:** Unbuilt / untested bench-preparation documentation. Verify every connection with a multimeter before powering the ESP32.

## Scope Reminder

- **Species classification only:** FieldLeaf classifies 5 winter leafy vegetables (*Purslane*, *Radish Leaves*, *Red Amaranth*, *Spinach*, *Sweet Pumpkin Leaves*). It makes **no disease, health grading, or edibility claims**.
- **No MobileNetV3-Small on ESP32:** The ESP32 collects ambient environmental telemetry only (`temperature_c`, `humidity_percent`, `light_lux`). All neural-network inference runs on the host workstation (CPU or CUDA).

## Voltage & Grounding Rules

- **3.3 V logic only:** ESP32 GPIO pins are **NOT 5 V tolerant**. Power the BH1750 and DHT sensor from `3V3`, never `5V`/`VIN`.
- **Common ground:** Tie ESP32 `GND`, sensor `GND`, and any external LED/power-supply `GND` together when using MOSFET dimming or external rails.
- **USB serial:** Connect via data-capable USB cable (`115200` baud, newline-delimited JSON).

## Reference Pinout

| Module | Module Pin | ESP32 Pin | Notes |
| --- | --- | --- | --- |
| BH1750 (I2C Lux) | `VCC` | `3V3` | 3.3 V logic |
| BH1750 (I2C Lux) | `GND` | `GND` | Common ground |
| BH1750 (I2C Lux) | `SDA` | `GPIO 21` | Default I2C SDA |
| BH1750 (I2C Lux) | `SCL` | `GPIO 22` | Default I2C SCL |
| BH1750 (I2C Lux) | `ADDR` | `GND` | Default address `0x23` |
| DHT11 / DHT22 | `VCC` | `3V3` | 3.3 V logic |
| DHT11 / DHT22 | `GND` | `GND` | Common ground |
| DHT11 / DHT22 | `DATA` | `GPIO 4` | Use 10 kOhm pull-up to `3V3` if bare sensor |

## MOSFET LED Dimming Caveats (Optional Lighting Rig)

- Use a **logic-level N-channel MOSFET** rated well above your LED strip current (verify `Vgs(th)` is suitable for 3.3 V gate drive).
- Add a series gate resistor (e.g., 220–330 Ohm) and a gate pull-down resistor (e.g., 10 kOhm to `GND`) so LEDs remain off during ESP32 boot/reset.
- Never power an LED array directly from an ESP32 `3V3` or GPIO pin.
- Keep the external LED supply ground tied to ESP32 `GND`.

## BH1750 Measurement Limitation

- A BH1750 reading reports **illuminance at the sensor's position and angle only** — it does not guarantee uniform illuminance across the entire leaf surface, especially under shadows, specular glare, or angled lighting.
- Record sensor placement distance/angle alongside session logs when comparing field or bench runs.

## Authentication / HMAC Note

- No shared secrets or Wi-Fi credentials are stored in firmware or source code.
- The host serial reader (`src/hardware/serial_bridge.py`) enforces a `device_id` allowlist and supports optional HMAC-SHA256 verification via the `FIELDLEAF_SENSOR_HMAC_SECRET` environment variable when enabled.
