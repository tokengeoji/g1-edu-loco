// Author: 김명준 (Kim Myeongjun), IIC 연구실
// Extracted from g1_health_monitor.cpp for shared use in recording replay by Codex.
#pragma once

namespace g1_health {

// 온도 기준. 저온 기준(cold_*)의 기본값은 임시값이므로 실제 로봇 기준을 확인해 고칠 것
struct Limits {
  int warn = 70;
  int danger = 80;
  int cold_warn = 10;
  int cold_danger = 5;
};

// hot: 과열 판단에 쓸 값(큰 쪽), cold: 저온 판단에 쓸 값(작은 쪽)
inline const char* Level(double hot, double cold, const Limits& lim) {
  if (hot >= lim.danger) return "DANGER";
  if (cold <= lim.cold_danger) return "COLD-DANGER";
  if (hot >= lim.warn) return "WARN";
  if (cold <= lim.cold_warn) return "COLD-WARN";
  return "ok";
}

}  // namespace g1_health
