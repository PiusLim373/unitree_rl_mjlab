#pragma once

// Go2 + Z1 WBC markers: the gripper's actual pose (site z1_tcp: thin axes and a white dot) and the
// arm target go2_z1_ctrl publishes on rt/wbc_target (unitree_go HeightMap_; data = position and
// quaternion w, x, y, z in base_link's frame, 1 if reachable else 0, then the target's status:
// holding, moving, gliding, and its goal: 0 home, k preset k, -1 none) as thick axes and a pale
// ball (red: refused, out of reach or over the body), axes x red, y green, z blue; a yellow line
// joins the two. text() gives the numbers for the viewer's corner: the error now, and while the
// target holds still the mean error from 0.5 s after it stopped against training's pass mark
// (5 cm, 0.2 rad). A target older than 0.5 s isn't drawn. Nothing is drawn in scenes without the arm.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>

#include <mujoco/mujoco.h>
#include <unitree/idl/go2/HeightMap_.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

class WbcMarkers
{
public:
    static constexpr int kGeoms = 9;

    // Bridge thread, once DDS is up.
    void start()
    {
        sub_ = std::make_unique<unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::HeightMap_>>("rt/wbc_target");
        sub_->InitChannel([this](const void* raw) {
            const auto& msg = *static_cast<const unitree_go::msg::dds_::HeightMap_*>(raw);
            if (msg.data().size() < 8) return;
            std::lock_guard<std::mutex> lock(mutex_);
            target_.fill(-1.0f);   // status and goal unknown from an older controller
            std::copy_n(msg.data().begin(), std::min(msg.data().size(), target_.size()), target_.begin());
            arrived_ = std::chrono::steady_clock::now();
        }, 1);
    }

    // Physics thread, with the sim mutex held.
    void update(const mjModel* m, const mjData* d)
    {
        ngeom_ = 0;
        live_ = false;
        if (m != model_)
        {
            model_ = m;
            base_ = mj_name2id(m, mjOBJ_BODY, "base_link");
            tcp_ = mj_name2id(m, mjOBJ_SITE, "z1_tcp");
            const int jaw = mj_name2id(m, mjOBJ_JOINT, "z1_jointGripper");
            jaw_ = jaw < 0 ? -1 : m->jnt_qposadr[jaw];
        }
        if (tcp_ < 0 || base_ < 0) return;
        if (jaw_ >= 0) jaw_q_ = d->qpos[jaw_];
        const mjtNum* tcp_pos = d->site_xpos + 3 * tcp_;
        const mjtNum* tcp_mat = d->site_xmat + 9 * tcp_;
        add_frame(tcp_pos, tcp_mat, 0.10, 0.003, 0.4f);
        const mjtNum dot[3] = {0.008, 0.0, 0.0};
        const float white[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        mjv_initGeom(&geoms_[ngeom_++], mjGEOM_SPHERE, dot, tcp_pos, nullptr, white);

        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (std::chrono::steady_clock::now() - arrived_ > std::chrono::milliseconds(500))
            {
                restart_hold(d->time);
                last_ = Hold{};
                return;
            }
            t_ = target_;
        }
        live_ = true;
        const mjtNum pos_b[3] = {t_[0], t_[1], t_[2]};
        const mjtNum quat_b[4] = {t_[3], t_[4], t_[5], t_[6]};
        mjtNum pos[3], quat[4], mat[9];
        mju_mulMatVec3(pos, d->xmat + 9 * base_, pos_b);
        mju_addTo3(pos, d->xpos + 3 * base_);
        mju_mulQuat(quat, d->xquat + 4 * base_, quat_b);
        mju_quat2Mat(mat, quat);
        add_frame(pos, mat, 0.12, 0.007, 1.0f);
        const mjtNum ball[3] = {0.025, 0.0, 0.0};
        const float pale[4] = {1.0f, 1.0f, 1.0f, 0.3f}, red[4] = {1.0f, 0.1f, 0.1f, 0.6f};
        mjv_initGeom(&geoms_[ngeom_++], mjGEOM_SPHERE, ball, pos, nullptr, t_[7] < 0.5f ? red : pale);
        const float yellow[4] = {1.0f, 0.85f, 0.1f, 1.0f};
        mjvGeom* line = &geoms_[ngeom_++];
        mjv_initGeom(line, mjGEOM_CAPSULE, nullptr, nullptr, nullptr, yellow);
        mjv_connector(line, mjGEOM_CAPSULE, 0.002, tcp_pos, pos);

        // Errors: the true gripper against the target.
        mjtNum tcp_quat[4], dq[4], inv[4];
        mju_mat2Quat(tcp_quat, tcp_mat);
        mju_negQuat(inv, tcp_quat);
        mju_mulQuat(dq, quat, inv);
        pos_err_ = mju_dist3(pos, tcp_pos);
        ori_err_ = 2.0 * std::acos(std::min(1.0, std::fabs(dq[0])));

        // The hold: from the target stopping; scored from 0.5 s on, every 20 ms of sim time.
        if (int(t_[8]) != 0 || d->time < hold_start_) restart_hold(d->time);
        else if (d->time >= next_sample_)
        {
            sum_pos_ += pos_err_;
            sum_ori_ += ori_err_;
            within_ += pos_err_ < kPosOk && ori_err_ < kOriOk;
            ++hold_n_;
            next_sample_ = d->time + 0.02;
        }
        hold_time_ = d->time - hold_start_;
    }

    const mjvGeom* geoms() const { return geoms_.data(); }
    int ngeom() const { return ngeom_; }

    // A scene with the arm is loaded (physics thread, after update).
    bool arm_scene() const { return tcp_ >= 0 && base_ >= 0; }

    // go2_z1_ctrl's combos (its main.cpp and config.yaml) and the marker legend for the viewer's
    // corner, with PS pad names or Unitree / Xbox ones, and the jaw's opening (physics thread).
    void hints(bool ps, std::string& labels, std::string& values) const
    {
        const std::string a = ps ? "Cross" : "A", b = ps ? "Circle" : "B", x = ps ? "Tri" : "X",
                          y = ps ? "Square" : "Y", start = ps ? "Options" : "Start";
        labels = "L2+" + a + "\n" + start + "\nL2+" + b + "\nSticks, D-pad\nR1+" + a + "\nR1+" + y + "/" + x + "/" + b +
                 "\nR1+L1\nSpaceMouse\nMouse buttons\nAxes\n";
        values = "stand up\n"
                 "JointLock <-> WBC walk\n"
                 "damping\n"
                 "walk, turn; drive\n"
                 "arm home\n"
                 "arm presets 1-3\n"
                 "rotation on/off\n"
                 "move, turn the target\n"
                 "L open, R close gripper\n"
                 "thin gripper, thick target\n";
        if (jaw_ < 0) return;
        labels += "Gripper";
        const double open = -jaw_q_ * 180.0 / M_PI;
        char buf[64];
        std::snprintf(buf, sizeof(buf), open < 2.0 ? "closed" : "open %.0f deg", open);
        values += buf;
    }

    // The numbers for the viewer (two columns: labels, values); false while no target arrives.
    bool text(std::string& labels, std::string& values) const
    {
        if (!live_) return false;
        static const char* goals[] = {"home", "preset 1", "preset 2", "preset 3"};
        const int status = int(t_[8]), goal = int(t_[9]);
        std::string arm = status == 0 ? "holding" : status == 1 ? "moving (SpaceMouse)"
                        : status == 2 ? std::string("gliding to ") + (goal >= 0 && goal < 4 ? goals[goal] : "preset")
                                      : "-";
        if (t_[7] < 0.5f) arm += ", refused: out of reach or over the body";
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%s\n%.1f cm   %.1f deg\n", arm.c_str(), 100.0 * pos_err_, ori_err_ * 180.0 / M_PI);
        values = buf;
        labels = "Arm target\nError now\n";
        const Hold h = hold_n_ > 0 ? current() : last_;
        if (h.n > 0)
        {
            labels += hold_n_ > 0 ? "Holding still" : "Last hold";
            std::snprintf(buf, sizeof(buf), "%.1f cm   %.1f deg   within 5 cm, 11 deg: %.0f%% of %.1f s", 100.0 * h.pos,
                          h.ori * 180.0 / M_PI, 100.0 * h.within, h.time);
            values += buf;
        }
        else
        {
            labels += "Holding still";
            values += "-";
        }
        return true;
    }

private:
    static constexpr double kPosOk = 0.05, kOriOk = 0.2;   // training's eval: within 5 cm and 0.2 rad

    struct Hold
    {
        double pos = 0.0, ori = 0.0, within = 0.0, time = 0.0;
        int n = 0;
    };

    Hold current() const
    {
        return {sum_pos_ / hold_n_, sum_ori_ / hold_n_, double(within_) / hold_n_, hold_time_, hold_n_};
    }

    // A new hold from now (the last scored one is kept for the display).
    void restart_hold(double now)
    {
        if (hold_n_ > 0) last_ = current();
        hold_start_ = now;
        hold_n_ = 0;
        sum_pos_ = sum_ori_ = 0.0;
        within_ = 0;
        next_sample_ = now + 0.5;
    }

    // Three axes of length len from pos; colour = shade of x red, y green, z blue, the rest white.
    void add_frame(const mjtNum* pos, const mjtNum* mat, mjtNum len, mjtNum width, float shade)
    {
        for (int a = 0; a < 3; ++a)
        {
            const mjtNum to[3] = {pos[0] + len * mat[a], pos[1] + len * mat[3 + a], pos[2] + len * mat[6 + a]};
            float rgba[4] = {1.0f - shade, 1.0f - shade, 1.0f - shade, 1.0f};
            rgba[a] = 1.0f;
            mjvGeom* g = &geoms_[ngeom_++];
            mjv_initGeom(g, mjGEOM_CAPSULE, nullptr, nullptr, nullptr, rgba);
            mjv_connector(g, mjGEOM_CAPSULE, width, pos, to);
        }
    }

    std::unique_ptr<unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::HeightMap_>> sub_;
    std::mutex mutex_;
    std::array<float, 10> target_{};
    std::chrono::steady_clock::time_point arrived_{};
    const mjModel* model_ = nullptr;
    int base_ = -1, tcp_ = -1, jaw_ = -1;   // jaw_: the gripper joint's qpos address
    std::array<mjvGeom, kGeoms> geoms_{};
    int ngeom_ = 0;

    // Physics thread only.
    std::array<float, 10> t_{};
    bool live_ = false;
    double jaw_q_ = 0.0;
    double pos_err_ = 0.0, ori_err_ = 0.0;
    double hold_start_ = 0.0, next_sample_ = 0.0, hold_time_ = 0.0, sum_pos_ = 0.0, sum_ori_ = 0.0;
    int hold_n_ = 0, within_ = 0;
    Hold last_;
};
