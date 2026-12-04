#pragma once

// The gripper jaw (Sim2Sim: LowCmd slot 18 in the scenes from scripts/make_go2_z1_scene.py;
// config.yaml gripper). The WBC state's SpaceMouse buttons set its target; LowCmd_t sends it with
// every frame in every state, so a grip holds through state changes.

#include <atomic>

namespace gripper
{

struct Config
{
    int slot = -1;           // LowCmd motor slot, -1 = no gripper
    float open = -1.2f;      // jaw angle (rad, 0 closed, -pi/2 fully open)
    float closed = 0.0f;
    float kp = 10.0f, kd = 0.5f;
};

inline Config config;
inline std::atomic<float> target{0.0f};

}  // namespace gripper
