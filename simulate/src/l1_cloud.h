#pragma once

// The L1 LiDAR's raw cloud, for the robot's own height_map_node (goaway, instant mode). The L1's
// sparse pattern never repeats, so real scans are replayed as ray directions (simulate/data/
// l1_rays.bin, made by scripts/make_l1_ray_bank.py) and cast from utlidar_lidar in the sim scene:
// terrain and the robot's legs (geom groups 0-2, not base_link), as in training. Each ray is cast at
// its own time in the scan (wall clock, like the bridge's lowstate). A scan goes out on
// rt/utlidar/cloud (sensor_msgs PointCloud2_) once its last ray is cast, in the robot's layout:
// frame utlidar_lidar, x y z intensity ring time (PCL XYZIRT, 32 bytes a point).

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <mujoco/mujoco.h>
#include <unitree/idl/ros2/PointCloud2_.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>

class L1Cloud
{
public:
    static constexpr double kMaxRange = 30.0;
    // utlidar_lidar in base_link (goaway_description go2.urdf): xyz, then pitch (rpy 0 2.88 0)
    static constexpr double kOffset[3] = {0.28216, 0.0, -0.02467};
    static constexpr double kPitch = 2.88;
    static constexpr int kPointStep = 32;

    // Bridge thread, once DDS is up. False if the ray bank can't be read. keep: share of the rays cast
    // (below 1 thins the cloud, e.g. to the coverage the real robot gets).
    bool start(const std::string& bank_path, double keep = 1.0)
    {
        if (!load(bank_path)) return false;
        keep_ = keep;
        publisher_ = std::make_unique<unitree::robot::ChannelPublisher<sensor_msgs::msg::dds_::PointCloud2_>>("rt/utlidar/cloud");
        publisher_->InitChannel();
        msg_.header().frame_id("utlidar_lidar");
        msg_.height(1);
        msg_.is_bigendian(false);
        msg_.point_step(kPointStep);
        msg_.is_dense(true);
        const auto field = [](const char* name, uint32_t offset, uint8_t type) {
            return sensor_msgs::msg::dds_::PointField_(name, offset, type, 1);
        };
        // PointField FLOAT32 = 7, UINT16 = 4
        msg_.fields({field("x", 0, 7), field("y", 4, 7), field("z", 8, 7),
                     field("intensity", 16, 7), field("ring", 20, 4), field("time", 24, 7)});
        started_ = true;
        return true;
    }

    // Physics thread, with the sim mutex held.
    void update(const mjModel* m, mjData* d)
    {
        if (!started_) return;
        if (m != model_)
        {
            model_ = m;
            base_ = mj_name2id(m, mjOBJ_BODY, "base_link");
        }
        if (base_ < 0) return;

        const auto now = std::chrono::system_clock::now();
        // First scan, or the loop stalled: start a fresh scan now.
        if (!scanning_ || now - scan_start_ > std::chrono::duration<double>(period_ + 0.1))
        {
            scanning_ = true;
            scan_start_ = now;
            next_ray_ = 0;
            data_.clear();
        }
        const double elapsed = std::chrono::duration<double>(now - scan_start_).count();
        const Scan& scan = bank_[scan_];
        size_t end = next_ray_;
        while (end < scan.rays.size() && scan.rays[end].time <= elapsed) ++end;
        if (end > next_ray_) cast(m, d, scan, next_ray_, end);
        next_ray_ = end;
        if (next_ray_ < scan.rays.size()) return;

        publish();
        scan_ = (scan_ + 1) % bank_.size();
        scan_start_ += std::chrono::duration_cast<std::chrono::system_clock::duration>(
            std::chrono::duration<double>(period_));
        next_ray_ = 0;
        data_.clear();
    }

private:
    struct Ray
    {
        mjtNum dir[3];
        float time;
        uint8_t intensity, ring;
    };
    struct Scan
    {
        std::vector<Ray> rays;  // by time
    };

    bool load(const std::string& path)
    {
        std::ifstream f(path, std::ios::binary);
        char magic[4];
        uint32_t version = 0, scans = 0;
        float period = 0.0f;
        f.read(magic, 4);
        f.read(reinterpret_cast<char*>(&version), 4);
        f.read(reinterpret_cast<char*>(&scans), 4);
        f.read(reinterpret_cast<char*>(&period), 4);
        if (!f || std::memcmp(magic, "L1RB", 4) != 0 || version != 1 || scans == 0)
        {
            std::cerr << "[l1_cloud] can't read the ray bank " << path << std::endl;
            return false;
        }
        bank_.resize(scans);
        for (Scan& scan : bank_)
        {
            uint32_t n = 0;
            f.read(reinterpret_cast<char*>(&n), 4);
            std::vector<uint8_t> raw(10 * static_cast<size_t>(n));
            f.read(reinterpret_cast<char*>(raw.data()), raw.size());
            if (!f)
            {
                std::cerr << "[l1_cloud] ray bank " << path << " is cut short" << std::endl;
                return false;
            }
            scan.rays.resize(n);
            for (uint32_t i = 0; i < n; ++i)
            {
                const uint8_t* p = raw.data() + 10 * i;
                int16_t v[3];
                uint16_t t;
                std::memcpy(v, p, 6);
                std::memcpy(&t, p + 6, 2);
                Ray& r = scan.rays[i];
                const double norm = std::sqrt(double(v[0]) * v[0] + double(v[1]) * v[1] + double(v[2]) * v[2]);
                for (int k = 0; k < 3; ++k) r.dir[k] = v[k] / norm;
                r.time = 2e-6f * t;
                r.intensity = p[8];
                r.ring = p[9];
            }
            std::stable_sort(scan.rays.begin(), scan.rays.end(),
                             [](const Ray& a, const Ray& b) { return a.time < b.time; });
        }
        period_ = period;
        std::cout << "[l1_cloud] " << scans << " real L1 scans from " << path << ", one every "
                  << 1000.0 * period << " ms" << std::endl;
        return true;
    }

    // Rays [begin, end) of scan from where the L1 is now; hits become points in its frame.
    void cast(const mjModel* m, mjData* d, const Scan& scan, size_t begin, size_t end)
    {
        const mjtNum* p = d->xpos + 3 * base_;
        const mjtNum* rb = d->xmat + 9 * base_;  // base_link -> world, row major
        const double c = std::cos(kPitch), s = std::sin(kPitch);
        const mjtNum rl[9] = {c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c};  // utlidar_lidar -> base_link
        mjtNum rw[9];
        mju_mulMatMat(rw, rb, rl, 3, 3, 3);
        mjtNum origin[3];
        mju_mulMatVec(origin, rb, kOffset, 3, 3);
        mju_addTo(origin, p, 3);

        const int n = static_cast<int>(end - begin);
        vec_.resize(3 * n);
        dist_.resize(n);
        geom_.resize(n);
        for (int i = 0; i < n; ++i) mju_mulMatVec(&vec_[3 * i], rw, scan.rays[begin + i].dir, 3, 3);
        const mjtByte groups[mjNGROUP] = {1, 1, 1, 0, 0, 0};
        mj_multiRay(m, d, origin, vec_.data(), groups, 1, base_, geom_.data(), dist_.data(), n, kMaxRange);

        for (int i = 0; i < n; ++i)
        {
            if (dist_[i] < 0.0 || dist_[i] > kMaxRange) continue;
            if (keep_ < 1.0 && uniform_(rng_) >= keep_) continue;
            const Ray& r = scan.rays[begin + i];
            const float xyz[3] = {float(r.dir[0] * dist_[i]), float(r.dir[1] * dist_[i]), float(r.dir[2] * dist_[i])};
            const float intensity = r.intensity;
            const uint16_t ring = r.ring;
            const size_t at = data_.size();
            data_.resize(at + kPointStep, 0);
            std::memcpy(&data_[at], xyz, 12);
            std::memcpy(&data_[at + 16], &intensity, 4);
            std::memcpy(&data_[at + 20], &ring, 2);
            std::memcpy(&data_[at + 24], &r.time, 4);
        }
    }

    void publish()
    {
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(scan_start_.time_since_epoch()).count();
        msg_.header().stamp(builtin_interfaces::msg::dds_::Time_(
            static_cast<int32_t>(ns / 1000000000), static_cast<uint32_t>(ns % 1000000000)));
        const uint32_t points = static_cast<uint32_t>(data_.size() / kPointStep);
        msg_.width(points);
        msg_.row_step(points * kPointStep);
        msg_.data(data_);
        publisher_->Write(msg_);
    }

    std::atomic<bool> started_{false};  // set by the bridge thread, read by the physics thread
    std::vector<Scan> bank_;
    double period_ = 0.067;
    double keep_ = 1.0;
    std::mt19937 rng_{0};
    std::uniform_real_distribution<double> uniform_{0.0, 1.0};
    const mjModel* model_ = nullptr;
    int base_ = -1;
    bool scanning_ = false;
    size_t scan_ = 0, next_ray_ = 0;
    std::chrono::system_clock::time_point scan_start_{};
    std::vector<mjtNum> vec_, dist_;
    std::vector<int> geom_;
    std::vector<uint8_t> data_;
    std::unique_ptr<unitree::robot::ChannelPublisher<sensor_msgs::msg::dds_::PointCloud2_>> publisher_;
    sensor_msgs::msg::dds_::PointCloud2_ msg_;
};
