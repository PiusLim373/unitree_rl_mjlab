#pragma once

// The perceptive walk's terrain scan, cast as in training (mjlab terrain_scan, Go2 Rough): 17 x 11
// rays 0.1 m apart around base_link, turned with its heading only, from 1 m above it straight down,
// terrain only (geom groups 0 and 1; the robot's geoms are 2 and 3). Each value is base_link's height
// above the hit; a miss reads 5 (training's max_distance). Published every 20 ms on rt/height_scan as
// unitree_go HeightMap_: k = iy * 17 + ix (x forward fastest, then y to the left), origin = base_link x, y.
// With l1_cloud (l1_cloud.h) the robot's own height_map_node makes the policy's scan from the
// simulated L1 cloud: this one then only draws, its hits cyan and the scan the policy gets
// (rt/height_scan) orange.

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <random>

#include <mujoco/mujoco.h>
#include <unitree/idl/go2/HeightMap_.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

class HeightScan
{
public:
    static constexpr int kNx = 17, kNy = 11, kRays = kNx * kNy;
    static constexpr int kGeoms = 2 * kRays;  // own hits, then the policy's scan (l1_cloud)
    static constexpr double kRes = 0.1, kLift = 1.0, kMaxDist = 5.0;
    static constexpr std::chrono::milliseconds kPeriod{20};

    HeightScan()
    {
        scn_.maxgeom = kGeoms;
        scn_.geoms = geoms_.data();
    }

    // Bridge thread, once DDS is up. noise: uniform +-noise per value (m); offset: added to every value (m).
    // publish false (l1_cloud): draw only, plus the scan on rt/height_scan.
    void start(double noise, double offset, bool markers, bool publish)
    {
        noise_ = noise;
        offset_ = offset;
        markers_ = markers;
        publish_ = publish;
        msg_.frame_id("base_link");
        msg_.resolution(kRes);
        msg_.width(kNx);
        msg_.height(kNy);
        msg_.data().resize(kRays);
        if (publish)
        {
            publisher_ = std::make_unique<unitree::robot::ChannelPublisher<unitree_go::msg::dds_::HeightMap_>>("rt/height_scan");
            publisher_->InitChannel();
        }
        else
        {
            subscriber_ = std::make_unique<unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::HeightMap_>>("rt/height_scan");
            subscriber_->InitChannel([this](const void* raw) {
                const auto& msg = *static_cast<const unitree_go::msg::dds_::HeightMap_*>(raw);
                if (msg.data().size() != static_cast<size_t>(kRays)) return;
                std::lock_guard<std::mutex> lock(mutex_);
                std::copy_n(msg.data().begin(), kRays, received_.begin());
                arrived_ = std::chrono::steady_clock::now();
            }, 1);
        }
        started_ = true;
    }

    // Hit markers for Simulate::user_scn (set before the model loads, so it takes the scene's flags).
    mjvScene* scene() { return &scn_; }

    // Physics thread, with the sim mutex held (the viewer reads the markers under it).
    void update(const mjModel* m, const mjData* d)
    {
        if (!started_) return;
        const auto now = std::chrono::steady_clock::now();
        if (now < next_) return;
        next_ = now + kPeriod;
        if (m != model_)
        {
            model_ = m;
            base_ = mj_name2id(m, mjOBJ_BODY, "base_link");
        }
        if (base_ < 0) return;

        const mjtNum* p = d->xpos + 3 * base_;
        const mjtNum* q = d->xquat + 4 * base_;  // w, x, y, z
        const double yaw = std::atan2(2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3]));
        const double c = std::cos(yaw), s = std::sin(yaw);
        const mjtByte groups[mjNGROUP] = {1, 1, 0, 0, 0, 0};
        const mjtNum down[3] = {0.0, 0.0, -1.0};
        std::uniform_real_distribution<double> noise(-noise_, noise_);

        scn_.ngeom = 0;
        for (int iy = 0; iy < kNy; ++iy)
        {
            for (int ix = 0; ix < kNx; ++ix)
            {
                const double x = -0.5 * (kNx - 1) * kRes + ix * kRes;
                const double y = -0.5 * (kNy - 1) * kRes + iy * kRes;
                const mjtNum from[3] = {p[0] + c * x - s * y, p[1] + s * x + c * y, p[2] + kLift};
                const mjtNum dist = mj_ray(m, d, from, down, groups, 1, base_, nullptr);
                const bool hit = dist >= 0.0 && dist <= kMaxDist;
                const double value = hit ? p[2] - (from[2] - dist) : kMaxDist;
                msg_.data()[iy * kNx + ix] = static_cast<float>(value + offset_ + (noise_ > 0.0 ? noise(rng_) : 0.0));
                if (markers_ && hit)
                {
                    const mjtNum at[3] = {from[0], from[1], from[2] - dist};
                    const mjtNum size[3] = {0.012, 0.0, 0.0};
                    const float rgba[4] = {0.0f, 0.9f, 0.9f, 1.0f};
                    mjv_initGeom(&geoms_[scn_.ngeom++], mjGEOM_SPHERE, size, at, nullptr, rgba);
                }
            }
        }
        if (publish_)
        {
            msg_.stamp(d->time);
            msg_.origin({static_cast<float>(p[0]), static_cast<float>(p[1])});
            publisher_->Write(msg_);
            return;
        }
        if (!markers_) return;
        std::array<float, kRays> got;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (now - arrived_ > std::chrono::milliseconds(500)) return;
            got = received_;
        }
        for (int k = 0; k < kRays; ++k)
        {
            const double x = -0.5 * (kNx - 1) * kRes + (k % kNx) * kRes;
            const double y = -0.5 * (kNy - 1) * kRes + (k / kNx) * kRes;
            const mjtNum at[3] = {p[0] + c * x - s * y, p[1] + s * x + c * y, p[2] - got[k]};
            const mjtNum size[3] = {0.009, 0.0, 0.0};
            const float rgba[4] = {1.0f, 0.55f, 0.0f, 1.0f};
            mjv_initGeom(&geoms_[scn_.ngeom++], mjGEOM_SPHERE, size, at, nullptr, rgba);
        }
    }

private:
    std::atomic<bool> started_{false};  // set by the bridge thread, read by the physics thread
    double noise_ = 0.0, offset_ = 0.0;
    bool markers_ = true, publish_ = true;
    const mjModel* model_ = nullptr;
    int base_ = -1;
    std::chrono::steady_clock::time_point next_{};
    std::mt19937 rng_{0};
    std::unique_ptr<unitree::robot::ChannelPublisher<unitree_go::msg::dds_::HeightMap_>> publisher_;
    std::unique_ptr<unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::HeightMap_>> subscriber_;
    std::mutex mutex_;
    std::array<float, kRays> received_{};
    std::chrono::steady_clock::time_point arrived_{};
    unitree_go::msg::dds_::HeightMap_ msg_;
    std::array<mjvGeom, kGeoms> geoms_{};
    mjvScene scn_{};
};
