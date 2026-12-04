#pragma once

// Go2 + Z1 whole-body control inputs (training: src/tasks/wbc/mdp): the arm target, moved by a
// SpaceMouse in the heading frame (floor under the body, body yaw), the floor from the planted
// feet, and the policy's three TCP observations. Kinematics, limits and the target bank come
// from the policy's deploy.yaml wbc block (scripts/export_wbc_deploy.py), the SpaceMouse
// mapping from config.yaml (spacemouse).

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>

#include <eigen3/Eigen/Dense>
#include <spdlog/spdlog.h>
#include <unitree/idl/go2/HeightMap_.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

#include "isaaclab/envs/manager_based_rl_env.h"
#include "isaaclab/envs/mdp/observations/observations.h"
#include "param.h"
#include "unitree_articulation.h"
#include "Types.h"
#include "gripper.h"

namespace wbc
{

using Vec3 = Eigen::Vector3f;
using Quat = Eigen::Quaternionf;

// LowState plus the feet's contact forces (foot_force: FR, FL, RR, RL; Newtons in Sim2Sim).
class Articulation : public unitree::BaseArticulation<LowState_t::SharedPtr>
{
public:
    using BaseArticulation::BaseArticulation;

    void update() override
    {
        BaseArticulation::update();
        std::lock_guard<std::mutex> lock(lowstate->mutex_);
        for (int k = 0; k < 4; ++k) foot_force[k] = lowstate->msg_.foot_force()[k];
    }

    std::array<float, 4> foot_force{};
};

// base_link -> a site: each body's fixed offset, then its hinge (policy joint index, axis).
struct Link
{
    Vec3 pos;
    Quat quat;
    int joint = -1;
    Vec3 axis = Vec3::Zero();
};
using Chain = std::vector<Link>;

inline Vec3 yaml_vec3(const YAML::Node & n) { return {n[0].as<float>(), n[1].as<float>(), n[2].as<float>()}; }
inline Quat yaml_quat(const YAML::Node & n) { return {n[0].as<float>(), n[1].as<float>(), n[2].as<float>(), n[3].as<float>()}; }

inline Chain load_chain(const YAML::Node & node)
{
    Chain chain;
    for (const auto & l : node)
    {
        Link link{yaml_vec3(l["pos"]), yaml_quat(l["quat"])};
        if (l["joint"]) {
            link.joint = l["joint"].as<int>();
            link.axis = yaml_vec3(l["axis"]);
        }
        chain.push_back(link);
    }
    return chain;
}

// The chain end's pose in base_link's frame (MuJoCo: body offset, then the joint's rotation).
inline std::pair<Vec3, Quat> forward(const Chain & chain, const Eigen::VectorXf & q)
{
    Vec3 p = Vec3::Zero();
    Quat r = Quat::Identity();
    for (const auto & l : chain)
    {
        p += r * l.pos;
        r = r * l.quat;
        if (l.joint >= 0) r = r * Quat(Eigen::AngleAxisf(q[l.joint], l.axis));
    }
    return {p, r.normalized()};
}

// The body's tilt: its orientation without the yaw (mjlab yaw_quat).
inline Quat tilt_of(const Quat & q)
{
    const float yaw = std::atan2(2.0f * (q.w() * q.z() + q.x() * q.y()), 1.0f - 2.0f * (q.y() * q.y() + q.z() * q.z()));
    return (Quat(Eigen::AngleAxisf(-yaw, Vec3::UnitZ())) * q).normalized();
}

// First two columns of the rotation matrix (training's rot6d).
inline void rot6d(const Quat & q, std::vector<float> & out)
{
    const Eigen::Matrix3f m = q.toRotationMatrix();
    for (int c = 0; c < 2; ++c)
        for (int r = 0; r < 3; ++r) out.push_back(m(r, c));
}

// Rotation vector, angle within pi (isaaclab axis_angle_from_quat).
inline Vec3 rotvec(Quat q)
{
    if (q.w() < 0.0f) q.coeffs() *= -1.0f;
    const float s = q.vec().norm();
    if (s < 1e-6f) return 2.0f * q.vec();
    return q.vec() / s * (2.0f * std::atan2(s, q.w()));
}

inline float angle_between(const Quat & a, const Quat & b)
{
    return 2.0f * std::acos(std::min(1.0f, std::fabs(a.dot(b))));
}

// The floor under the robot, as training's TcpPoseCommand._update_floor: the smoothed mean height
// of the planted feet. Training reads the base's height from the simulator; here it comes from the
// same feet: a foot planted on two steps in a row stayed put, so the base moved by minus its change.
class Floor
{
public:
    void configure(float foot_radius, float smoothing, float fallback)
    {
        radius_ = foot_radius;
        a_ = smoothing;
        fallback_ = fallback;
    }

    // feet: each foot below the base (tilted with the body, yaw removed), m. Returns the base's
    // height above the floor.
    float reset(const std::array<Vec3, 4> & feet, const std::array<bool, 4> & down)
    {
        base_z_ = 0.0f;
        floor_ = any(down) ? measured(feet, down) : base_z_ - fallback_;
        feet_ = feet;
        down_ = down;
        return base_z_ - floor_;
    }

    float update(const std::array<Vec3, 4> & feet, const std::array<bool, 4> & down)
    {
        float move = 0.0f;
        int n = 0;
        for (int k = 0; k < 4; ++k)
        {
            if (!(down[k] && down_[k])) continue;
            move += feet_[k].z() - feet[k].z();
            ++n;
        }
        if (n > 0) base_z_ += move / n;
        if (any(down)) floor_ = (1.0f - a_) * floor_ + a_ * measured(feet, down);
        feet_ = feet;
        down_ = down;
        return base_z_ - floor_;
    }

private:
    static bool any(const std::array<bool, 4> & down) { return down[0] || down[1] || down[2] || down[3]; }

    float measured(const std::array<Vec3, 4> & feet, const std::array<bool, 4> & down) const
    {
        float sum = 0.0f;
        int n = 0;
        for (int k = 0; k < 4; ++k)
        {
            if (!down[k]) continue;
            sum += base_z_ + feet[k].z() - radius_;
            ++n;
        }
        return sum / n;
    }

    float radius_ = 0.022f, a_ = 0.2f, fallback_ = 0.3f;
    float base_z_ = 0.0f, floor_ = 0.0f;
    std::array<Vec3, 4> feet_{};
    std::array<bool, 4> down_{};
};

// Training's reachable targets (heading frame), for the reach check: a pose counts as reachable
// within max_dist (m, plus rad_to_m per rad) of one. Bucketed by position, max_dist per cell.
class Bank
{
public:
    void load(const std::filesystem::path & file, size_t count, float rad_to_m, float max_dist)
    {
        rad_to_m_ = rad_to_m;
        max_dist_ = max_dist;
        std::vector<float> raw(count * 7);
        std::ifstream in(file, std::ios::binary);
        in.read(reinterpret_cast<char *>(raw.data()), raw.size() * sizeof(float));
        if (!in) throw std::runtime_error("wbc: can't read " + file.string());
        pos_.resize(count);
        quat_.resize(count);
        for (size_t i = 0; i < count; ++i)
        {
            pos_[i] = Vec3(raw[7 * i], raw[7 * i + 1], raw[7 * i + 2]);
            quat_[i] = Quat(raw[7 * i + 3], raw[7 * i + 4], raw[7 * i + 5], raw[7 * i + 6]);
            cells_[key(cell(pos_[i]))].push_back(i);
        }
        spdlog::info("wbc: {} reachable targets from {}", count, file.string());
    }

    float max_dist() const { return max_dist_; }

    // Distance to the nearest target (exact within max_dist, else the nearest of all).
    float distance(const Vec3 & p, const Quat & q) const
    {
        float best = std::numeric_limits<float>::infinity();
        const auto c = cell(p);
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dz = -1; dz <= 1; ++dz)
                {
                    auto it = cells_.find(key({c[0] + dx, c[1] + dy, c[2] + dz}));
                    if (it == cells_.end()) continue;
                    for (size_t i : it->second) best = std::min(best, dist(i, p, q, best));
                }
        if (best <= max_dist_) return best;
        for (size_t i = 0; i < pos_.size(); ++i) best = std::min(best, dist(i, p, q, best));
        return best;
    }

    // The nearest target itself (searches them all: for startup checks).
    std::pair<Vec3, Quat> nearest(const Vec3 & p, const Quat & q) const
    {
        float best = std::numeric_limits<float>::infinity();
        size_t k = 0;
        for (size_t i = 0; i < pos_.size(); ++i)
        {
            const float d = dist(i, p, q, best);
            if (d < best) {
                best = d;
                k = i;
            }
        }
        return {pos_[k], quat_[k]};
    }

private:
    float dist(size_t i, const Vec3 & p, const Quat & q, float best) const
    {
        const float dp = (pos_[i] - p).norm();
        if (dp >= best) return dp;
        return dp + rad_to_m_ * angle_between(quat_[i], q);
    }

    std::array<int, 3> cell(const Vec3 & p) const
    {
        return {int(std::floor(p.x() / max_dist_)), int(std::floor(p.y() / max_dist_)), int(std::floor(p.z() / max_dist_))};
    }
    static int64_t key(const std::array<int, 3> & c)
    {
        return (int64_t(c[0] + 1000) << 40) | (int64_t(c[1] + 1000) << 20) | int64_t(c[2] + 1000);
    }

    float rad_to_m_ = 0.15f, max_dist_ = 0.1f;
    std::vector<Vec3> pos_;
    std::vector<Quat> quat_;
    std::unordered_map<int64_t, std::vector<size_t>> cells_;
};

// The cap's latest motion from spacenavd (libspnav: x right, y up, z away from you, rotations
// about those), as heading-frame rates (x forward, y left, z up; ROS spacenav's mapping) in
// [-1, 1] after the deadzone, plus the gripper button pressed last since the last read (open /
// close). No motion event for `timeout` s reads as a released cap. Reconnects by itself if
// spacenavd isn't there yet.
class SpaceMouse
{
public:
    struct Input
    {
        Vec3 lin = Vec3::Zero(), ang = Vec3::Zero();
        int home = 0, rotation_toggle = 0;  // presses since the last read
        int preset = 0;                     // arm preset asked for (1-based), 0 = none
        int gripper = 0;                    // +1 open, -1 close (the last press), 0 none
    };

    explicit SpaceMouse(const YAML::Node & cfg)
    {
        full_scale_ = cfg["full_scale"].as<float>();
        deadzone_ = cfg["deadzone"].as<float>();
        timeout_ = cfg["timeout"].as<float>();
        print_raw_ = cfg["print_raw"].as<bool>(false);
        const auto signs = cfg["signs"].as<std::vector<float>>();
        for (int i = 0; i < 6; ++i) signs_[i] = signs[i];
        open_button_ = cfg["open_button"].as<int>();
        close_button_ = cfg["close_button"].as<int>();
        thread_ = std::thread([this] { loop(); });
    }

    ~SpaceMouse()
    {
        running_ = false;
        if (thread_.joinable()) thread_.join();
    }

    Input read()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        Input in;
        in.gripper = std::exchange(gripper_, 0);
        const std::chrono::duration<float> age = std::chrono::steady_clock::now() - last_motion_;
        if (age.count() > timeout_) return in;
        auto shape = [this](float raw) {
            const float x = std::clamp(raw / full_scale_, -1.0f, 1.0f);
            const float mag = std::fabs(x);
            return mag <= deadzone_ ? 0.0f : std::copysign((mag - deadzone_) / (1.0f - deadzone_), x);
        };
        // x right, y up, z away -> forward z, left -x, up y; rotations alike.
        in.lin = Vec3(signs_[0] * shape(raw_[2]), signs_[1] * -shape(raw_[0]), signs_[2] * shape(raw_[1]));
        in.ang = Vec3(signs_[3] * shape(raw_[5]), signs_[4] * -shape(raw_[3]), signs_[5] * shape(raw_[4]));
        return in;
    }

    void clear()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        gripper_ = 0;
    }

private:
    void loop();  // src/spacemouse.cpp (libspnav's header brings X11's macros)

    float full_scale_, deadzone_, timeout_;
    bool print_raw_ = false;
    std::array<float, 6> signs_{};
    int open_button_, close_button_;
    std::mutex mutex_;
    std::array<float, 6> raw_{};
    std::chrono::steady_clock::time_point last_motion_{};
    int gripper_ = 0;
    std::atomic<bool> running_{true};
    std::thread thread_;
};

// The same input over DDS (unitree_go HeightMap_, data = lin x y z, ang x y z in [-1, 1] in the
// heading frame, then home and rotation-toggle press counts, counting up; optionally a preset
// press count, counting up, and the preset asked for, 1-based; then a gripper press count,
// counting up, and +1 open / -1 close): a SpaceMouse on another computer, or a test script.
// Rates older than timeout s read 0.
class RemoteInput
{
public:
    RemoteInput(const std::string & topic, float timeout) : timeout_(timeout), sub_(topic)
    {
        sub_.InitChannel([this](const void * raw) {
            const auto & msg = *static_cast<const unitree_go::msg::dds_::HeightMap_*>(raw);
            if (msg.data().size() < 8) return;
            std::lock_guard<std::mutex> lock(mutex_);
            std::copy_n(msg.data().begin(), std::min(msg.data().size(), data_.size()), data_.begin());
            arrived_ = std::chrono::steady_clock::now();
        }, 1);
    }

    SpaceMouse::Input read()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        SpaceMouse::Input in;
        if (arrived_ == std::chrono::steady_clock::time_point{}) return in;
        const int home = int(data_[6]), toggle = int(data_[7]), preset = int(data_[8]), grip = int(data_[10]);
        if (seen_) {
            in.home = std::max(0, home - home_);
            in.rotation_toggle = std::max(0, toggle - toggle_);
            if (preset > preset_) in.preset = int(data_[9]);
            if (grip > grip_) in.gripper = data_[11] > 0.0f ? 1 : -1;
        }
        seen_ = true;
        home_ = home;
        toggle_ = toggle;
        preset_ = preset;
        grip_ = grip;
        const std::chrono::duration<float> age = std::chrono::steady_clock::now() - arrived_;
        if (age.count() > timeout_) return in;
        auto clamp = [](float v) { return std::clamp(v, -1.0f, 1.0f); };
        in.lin = Vec3(clamp(data_[0]), clamp(data_[1]), clamp(data_[2]));
        in.ang = Vec3(clamp(data_[3]), clamp(data_[4]), clamp(data_[5]));
        return in;
    }

    void clear()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        seen_ = false;
    }

private:
    float timeout_;
    unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::HeightMap_> sub_;
    std::mutex mutex_;
    std::array<float, 12> data_{};
    std::chrono::steady_clock::time_point arrived_{};
    bool seen_ = false;
    int home_ = 0, toggle_ = 0, preset_ = 0, grip_ = 0;
};

// An arm pose the gamepad glides the target to (config.yaml arm_presets), in the heading frame.
struct Preset
{
    std::string name;
    Vec3 pos;
    Quat quat;
};

// Roll, pitch, yaw (deg, about x, y, z in turn: the gripper points along x at 0, 0, 0).
inline Quat quat_from_rpy(const Vec3 & deg)
{
    const Vec3 r = deg * float(M_PI / 180.0);
    return (Eigen::AngleAxisf(r.z(), Vec3::UnitZ()) * Eigen::AngleAxisf(r.y(), Vec3::UnitY())
            * Eigen::AngleAxisf(r.x(), Vec3::UnitX())).normalized();
}

// The arm target in the heading frame. The SpaceMouse moves it at up to max_speed / max_turn
// (training's limits on a move), turning it about its own point; home and the presets glide it
// to their pose at the same limits until the SpaceMouse moves it.
// A move that leaves the reachable targets or enters the box over the body is refused (per axis
// group: a blocked push still lets a turn through); a move back towards them always goes.
class Target
{
public:
    enum Status { kHolding = 0, kMoving = 1, kGliding = 2 };

    void configure(const YAML::Node & wbc, const Bank * bank)
    {
        bank_ = bank;
        max_speed_ = wbc["max_speed"].as<float>();
        max_turn_ = wbc["max_turn"].as<float>();
        keep_out_ = yaml_vec3(wbc["keep_out"]);
        goals_ = {{"home", yaml_vec3(wbc["bank"]["home_pos"]), yaml_quat(wbc["bank"]["home_quat"])}};
    }

    void add_preset(const Preset & p) { goals_.push_back(p); }
    int presets() const { return int(goals_.size()) - 1; }

    void reset(const Vec3 & pos, const Quat & q)
    {
        pos_ = pos;
        quat_ = q;
        goal_ = -1;
        status_ = kHolding;
        blocked_ = false;
        dist_ = bank_->distance(pos_, quat_);
    }

    void step(float dt, const SpaceMouse::Input & in, bool rotation)
    {
        if (in.home > 0) glide_to(0);
        if (in.preset > 0) {
            if (in.preset <= presets()) glide_to(in.preset);
            else spdlog::warn("arm: no preset {} ({} in config.yaml)", in.preset, presets());
        }
        const bool moving = in.lin.norm() > 0.0f || (rotation && in.ang.norm() > 0.0f);
        if (moving) goal_ = -1;

        Vec3 dp = Vec3::Zero();
        Quat dq = Quat::Identity();
        if (goal_ >= 0)
        {
            const Preset & g = goals_[goal_];
            const Vec3 to = g.pos - pos_;
            dp = to.norm() > max_speed_ * dt ? to.normalized() * max_speed_ * dt : to;
            const float angle = angle_between(quat_, g.quat);
            const float s = angle > max_turn_ * dt ? max_turn_ * dt / angle : 1.0f;
            dq = (quat_.slerp(s, g.quat) * quat_.conjugate()).normalized();
            if (to.norm() < 1e-3f && angle < 1e-3f) goal_ = -1;
        }
        else if (moving)
        {
            dp = in.lin * max_speed_ * dt;
            const Vec3 w = rotation ? Vec3(in.ang * max_turn_ * dt) : Vec3::Zero();
            if (w.norm() > 0.0f) dq = Quat(Eigen::AngleAxisf(w.norm(), w.normalized()));
        }
        status_ = goal_ >= 0 ? kGliding : (moving ? kMoving : kHolding);
        if (dp.norm() == 0.0f && dq.vec().norm() == 0.0f)
        {
            blocked_ = false;
            return;
        }
        // Whole move, else the push alone, else the turn alone.
        blocked_ = !(try_move(dp, dq) || try_move(dp, Quat::Identity()) || try_move(Vec3::Zero(), dq));
        if (blocked_ && goal_ >= 0)
        {
            spdlog::warn("arm: glide to {} stopped (out of reach or over the body); move it on with the SpaceMouse",
                         goals_[goal_].name);
            goal_ = -1;
        }
    }

    const Vec3 & pos() const { return pos_; }
    const Quat & quat() const { return quat_; }
    bool blocked() const { return blocked_; }
    Status status() const { return status_; }
    int goal() const { return goal_; }   // 0 home, k preset k, -1 none

private:
    void glide_to(int k)
    {
        if (goal_ != k) spdlog::info("arm: gliding to {}", goals_[k].name);
        goal_ = k;
    }

    bool try_move(const Vec3 & dp, const Quat & dq)
    {
        if (dp.norm() == 0.0f && dq.vec().norm() == 0.0f) return false;
        const Vec3 p = pos_ + dp;
        const Quat q = (dq * quat_).normalized();
        if (over_body(p) && !over_body(pos_)) return false;
        const float d = bank_->distance(p, q);
        if (d > bank_->max_dist() && d >= dist_) return false;
        pos_ = p;
        quat_ = q;
        dist_ = d;
        return true;
    }

    bool over_body(const Vec3 & p) const
    {
        return std::fabs(p.x()) < keep_out_.x() && std::fabs(p.y()) < keep_out_.y() && p.z() < keep_out_.z();
    }

    const Bank * bank_ = nullptr;
    float max_speed_ = 0.3f, max_turn_ = 1.0f;
    Vec3 keep_out_ = Vec3::Zero();
    std::vector<Preset> goals_;   // home, then the presets
    Vec3 pos_ = Vec3::Zero();
    Quat quat_ = Quat::Identity();
    float dist_ = 0.0f;
    int goal_ = -1;
    Status status_ = kHolding;
    bool blocked_ = false;
};

// Everything per policy step, run by tcp_target (the first TCP term; deploy.yaml keeps training's
// order) and read by tcp_pose and tcp_error. An episode's first call (episode_length 0, the state's
// entry) puts the target on the gripper's current pose and restarts the floor.
class Wbc
{
public:
    static Wbc & get(isaaclab::ManagerBasedRLEnv * env)
    {
        static Wbc instance(env->cfg["wbc"]);
        return instance;
    }

    void update(isaaclab::ManagerBasedRLEnv * env)
    {
        auto * robot = static_cast<Articulation *>(env->robot.get());
        const auto & q = robot->data.joint_pos;
        const Quat tilt = tilt_of(robot->data.root_quat_w);

        std::array<Vec3, 4> feet;
        std::array<bool, 4> down;
        for (int k = 0; k < 4; ++k)
        {
            feet[k] = tilt * forward(feet_[k], q).first;
            down[k] = robot->foot_force[k] > contact_force_;
        }
        std::tie(tcp_pos_, tcp_quat_) = forward(tcp_, q);

        const auto pad = pad_buttons(robot->data.joystick);
        if (env->episode_length == 0)
        {
            height_ = floor_.reset(feet, down);
            target_.reset(tilt * tcp_pos_ + Vec3(0.0f, 0.0f, height_), tilt * tcp_quat_);
            spacemouse_.clear();
            remote_.clear();
            pad_prev_ = pad;   // a combo held on the way in doesn't count
        }
        else
        {
            height_ = floor_.update(feet, down);
            // The SpaceMouse here, else the remote one while it moves.
            auto in = spacemouse_.read();
            const auto far = remote_.read();
            if (in.lin.norm() == 0.0f && in.ang.norm() == 0.0f) {
                in.lin = far.lin;
                in.ang = far.ang;
            }
            in.home += far.home;
            in.rotation_toggle += far.rotation_toggle;
            if (far.preset > 0) in.preset = far.preset;
            if (far.gripper != 0) in.gripper = far.gripper;
            // Gamepad (on press): R1 + A home, R1 + Y / X / B presets 1-3, R1 + L1 rotation on / off.
            for (int k = 0; k < 5; ++k)
            {
                if (!pad[k] || pad_prev_[k]) continue;
                if (k == 0) ++in.home;
                else if (k == 4) ++in.rotation_toggle;
                else in.preset = k;
            }
            pad_prev_ = pad;
            if (in.gripper != 0 && gripper::config.slot >= 0)
            {
                gripper::target = in.gripper > 0 ? gripper::config.open : gripper::config.closed;
                spdlog::info("gripper: {}", in.gripper > 0 ? "open" : "close");
            }
            if (in.rotation_toggle % 2)
            {
                rotation_ = !rotation_;
                spdlog::info("SpaceMouse: rotation {}.", rotation_ ? "on" : "off (translation only)");
            }
            target_.step(env->step_dt, in, rotation_);
        }

        // Heading frame -> body: undo the tilt about the base, the floor sits height_ below it.
        target_pos_ = tilt.conjugate() * (target_.pos() - Vec3(0.0f, 0.0f, height_));
        target_quat_ = (tilt.conjugate() * target_.quat()).normalized();
        publish();
    }

    std::vector<float> target_obs() const { return pose_obs(target_pos_, target_quat_); }
    std::vector<float> tcp_obs() const { return pose_obs(tcp_pos_, tcp_quat_); }

    std::vector<float> error_obs() const
    {
        const Vec3 dp = target_pos_ - tcp_pos_;
        const Vec3 rv = rotvec(target_quat_ * tcp_quat_.conjugate());
        return {dp.x(), dp.y(), dp.z(), rv.x(), rv.y(), rv.z()};
    }

private:
    explicit Wbc(const YAML::Node & cfg)
    : spacemouse_(param::config["spacemouse"]),
      remote_(param::config["spacemouse"]["remote_topic"].as<std::string>(),
              param::config["spacemouse"]["timeout"].as<float>()),
      marker_(cfg["marker_topic"].as<std::string>())
    {
        tcp_ = load_chain(cfg["kinematics"]["tcp"]);
        for (int k = 0; k < 4; ++k) feet_[k] = load_chain(cfg["kinematics"]["feet"][k]);
        contact_force_ = cfg["contact_force"].as<float>();
        floor_.configure(cfg["foot_radius"].as<float>(), cfg["floor_smoothing"].as<float>(), 0.3f);
        const auto bank = cfg["bank"];
        bank_.load(param::proj_dir / bank["file"].as<std::string>(), bank["count"].as<size_t>(),
                   bank["rad_to_m"].as<float>(), bank["max_dist"].as<float>());
        target_.configure(cfg, &bank_);
        load_presets(param::config["arm_presets"]);
        rotation_ = param::config["spacemouse"]["rotation"].as<bool>(true);
        marker_.InitChannel();
        msg_.frame_id("base_link");
        msg_.data().resize(10);
    }

    // Presets out of reach move to the nearest reachable pose (with a warning).
    void load_presets(const YAML::Node & presets)
    {
        if (!presets) return;
        for (const auto & n : presets)
        {
            Preset p{n["name"].as<std::string>(), yaml_vec3(n["pos"]), quat_from_rpy(yaml_vec3(n["rpy"]))};
            const float d = bank_.distance(p.pos, p.quat);
            if (d > bank_.max_dist())
            {
                std::tie(p.pos, p.quat) = bank_.nearest(p.pos, p.quat);
                spdlog::warn("arm preset {} is out of reach: using the nearest reachable pose, pos [{:.2f}, {:.2f}, {:.2f}]",
                             p.name, p.pos.x(), p.pos.y(), p.pos.z());
            }
            target_.add_preset(p);
            spdlog::info("arm preset {}: {}", target_.presets(), p.name);
        }
    }

    // R1 + A, Y, X, B, L1 held (Unitree names; PS pad: R1 + Cross, Square, Triangle, Circle, L1).
    static std::array<bool, 5> pad_buttons(const unitree::common::UnitreeJoystick * js)
    {
        if (js == nullptr || !js->RB.pressed) return {};
        return {bool(js->A.pressed), bool(js->Y.pressed), bool(js->X.pressed), bool(js->B.pressed),
                bool(js->LB.pressed)};
    }

    static std::vector<float> pose_obs(const Vec3 & p, const Quat & q)
    {
        std::vector<float> out{p.x(), p.y(), p.z()};
        rot6d(q, out);
        return out;
    }

    // The target in base_link's frame for the simulator's markers (simulate/src/wbc_markers.h),
    // then reachable, status (holding, moving, gliding) and goal (0 home, k preset k, -1 none).
    void publish()
    {
        msg_.data() = {target_pos_.x(), target_pos_.y(), target_pos_.z(), target_quat_.w(), target_quat_.x(),
                       target_quat_.y(), target_quat_.z(), target_.blocked() ? 0.0f : 1.0f,
                       float(target_.status()), float(target_.goal())};
        marker_.Write(msg_);
    }

    Chain tcp_;
    std::array<Chain, 4> feet_;
    float contact_force_ = 5.0f;
    Floor floor_;
    Bank bank_;
    Target target_;
    SpaceMouse spacemouse_;
    RemoteInput remote_;
    std::array<bool, 5> pad_prev_{};
    bool rotation_ = true;
    unitree::robot::ChannelPublisher<unitree_go::msg::dds_::HeightMap_> marker_;
    unitree_go::msg::dds_::HeightMap_ msg_;

    float height_ = 0.3f;
    Vec3 tcp_pos_ = Vec3::Zero(), target_pos_ = Vec3::Zero();
    Quat tcp_quat_ = Quat::Identity(), target_quat_ = Quat::Identity();
};

}  // namespace wbc

namespace isaaclab
{
namespace mdp
{

// TCP target in the body frame: position (3), rotation (6) (training: TcpPoseCommand.command).
REGISTER_OBSERVATION(tcp_target)
{
    auto & w = wbc::Wbc::get(env);
    w.update(env);
    return w.target_obs();
}

// Gripper pose in the body frame from the arm's joints (training: tcp_pose_b).
REGISTER_OBSERVATION(tcp_pose)
{
    return wbc::Wbc::get(env).tcp_obs();
}

// Gripper to target in the body frame: offset (3), rotation vector (3) (training: tcp_error_b).
REGISTER_OBSERVATION(tcp_error)
{
    return wbc::Wbc::get(env).error_obs();
}

// cmd_vel with a heading hold (training: HeadingHoldVelocityCommand, stage 2 from v4). A plain
// turn rate holds no heading, so the WBC turned away from tall steps; here the reference
// heading follows the commanded turn rate and the yaw command adds a pull back to it. It
// restarts at the current heading at a stop and at the state's entry (episode_length 0).
REGISTER_OBSERVATION(heading_hold_velocity_commands)
{
    static float ref = 0.0f;
    auto cmd = velocity_commands(env, params);
    const auto & q = env->robot->data.root_quat_w;
    const float heading = std::atan2(2.0f * (q.w() * q.z() + q.x() * q.y()), 1.0f - 2.0f * (q.y() * q.y() + q.z() * q.z()));
    auto wrap = [](float a) { return std::remainder(a, 2.0f * static_cast<float>(M_PI)); };
    const float rate = cmd[2];
    const bool moving = std::hypot(cmd[0], cmd[1]) + std::fabs(rate) > params["hold_threshold"].as<float>();
    ref = (env->episode_length == 0 || !moving) ? heading : wrap(ref + rate * env->step_dt);
    if (moving)
    {
        const float max_rate = params["max_ang_vel"].as<float>();
        cmd[2] = std::clamp(rate + params["hold_stiffness"].as<float>() * wrap(ref - heading), -max_rate, max_rate);
    }
    return cmd;
}

}  // namespace mdp
}  // namespace isaaclab
