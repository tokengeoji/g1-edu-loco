// Author: Codex (IIC)
// C ABI for replaying recorded motor temperatures with the PC2 monitor's thresholds.
#include "temperature.hpp"

extern "C" const char* g1_motor_temperature_level(double hot, double cold) {
  return g1_health::Level(hot, cold, g1_health::Limits{});
}
