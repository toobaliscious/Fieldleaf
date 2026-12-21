/*
 * FieldLeaf ESP32 Environmental Telemetry Sketch (UNBUILT / UNTESTED BENCH PREP)
 * ---------------------------------------------------------------------------
 * Status: Draft firmware template — NOT yet compiled, flashed, or bench-tested.
 * Scope : Ambient environmental telemetry ONLY (BH1750 light lux + DHT11/22
 *         temperature & relative humidity). ESP32 does NOT run MobileNetV3-Small;
 *         image classification runs on the host workstation (CPU/CUDA).
 *
 * Output format (newline-delimited JSON at 115200 baud over USB-Serial):
 *   {"device_id":"fieldleaf_esp32_01","timestamp":"2026-01-01T00:00:00Z",
 *    "temperature_c":25.4,"humidity_percent":60.0,"light_lux":350.0}
 *
 * Security / Auth note:
 *   No credentials or HMAC secrets are hardcoded in this firmware. If HMAC-SHA256
 *   message authentication is enabled on the host (FIELDLEAF_SENSOR_HMAC_SECRET),
 *   provision the shared secret out-of-band in non-volatile storage (NVS) and
 *   attach the hex digest via the serial framing protocol agreed at bench test.
 *
 * Dependencies (Arduino Library Manager):
 *   - BH1750 (claws/BH1750)
 *   - DHT sensor library (adafruit/DHT sensor library)
 *   - Wire (built-in)
 */

#include <Wire.h>
#include <BH1750.h>
#include <DHT.h>

// Device identity (must match host allowlist in src/security/validation.py)
static const char* DEVICE_ID = "fieldleaf_esp32_01";

// Pin assignments (3.3V logic only — verify board silkscreen before wiring)
static const int PIN_I2C_SDA = 21;
static const int PIN_I2C_SCL = 22;
static const int PIN_DHT_DATA = 4;

// Set to DHT22 if using a DHT22/AM2302 module instead of DHT11
#define DHT_TYPE DHT11

static const unsigned long SAMPLE_INTERVAL_MS = 2000UL;
static const unsigned long SERIAL_BAUD = 115200UL;

BH1750 lightMeter;
DHT dht(PIN_DHT_DATA, DHT_TYPE);

static unsigned long lastSampleMs = 0UL;
static bool bh1750Ready = false;

static void formatPlaceholderIso8601(unsigned long nowMs, char* out, size_t outLen) {
  // Bench-prep note: ESP32 has no battery-backed RTC by default.
  // Until NTP or an external RTC module is wired, emit monotonic uptime
  // offset from Unix epoch so the frame parses as valid ISO-8601 UTC.
  // Replace with synced RTC/NTP UTC time during field integration.
  unsigned long totalSec = nowMs / 1000UL;
  unsigned long hh = (totalSec / 3600UL) % 24UL;
  unsigned long mm = (totalSec / 60UL) % 60UL;
  unsigned long ss = totalSec % 60UL;
  snprintf(out, outLen, "1970-01-01T%02lu:%02lu:%02luZ", hh, mm, ss);
}

void setup() {
  Serial.begin(SERIAL_BAUD);
  Wire.begin(PIN_I2C_SDA, PIN_I2C_SCL);

  bh1750Ready = lightMeter.begin(BH1750::CONTINUOUS_HIGH_RES_MODE);
  dht.begin();
}

void loop() {
  unsigned long nowMs = millis();
  if (nowMs - lastSampleMs < SAMPLE_INTERVAL_MS) {
    return;
  }
  lastSampleMs = nowMs;

  float tempC = dht.readTemperature();
  float humidityPct = dht.readHumidity();
  float lux = bh1750Ready ? lightMeter.readLightLevel() : -1.0f;

  // Skip incomplete or out-of-range frames instead of emitting invalid JSON
  if (isnan(tempC) || isnan(humidityPct) || isnan(lux) || lux < 0.0f) {
    return;
  }

  char isoTs[28];
  formatPlaceholderIso8601(nowMs, isoTs, sizeof(isoTs));

  Serial.print("{\"device_id\":\"");
  Serial.print(DEVICE_ID);
  Serial.print("\",\"timestamp\":\"");
  Serial.print(isoTs);
  Serial.print("\",\"temperature_c\":");
  Serial.print(tempC, 2);
  Serial.print(",\"humidity_percent\":");
  Serial.print(humidityPct, 2);
  Serial.print(",\"light_lux\":");
  Serial.print(lux, 1);
  Serial.println("}");
}
