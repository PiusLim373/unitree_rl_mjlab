// The SpaceMouse reader thread (wbc.h). libspnav's header comes last: it brings X11's macros
// (Status, None, ...), which clash with onnxruntime's and Eigen's names.
#include "wbc.h"

#include <spnav.h>

namespace wbc
{

void SpaceMouse::loop()
{
    bool open = false;
    auto last_warn = std::chrono::steady_clock::time_point{};
    auto last_print = std::chrono::steady_clock::time_point{};
    while (running_)
    {
        if (!open)
        {
            if (spnav_open() == -1)
            {
                if (std::chrono::steady_clock::now() - last_warn > std::chrono::seconds(10))
                {
                    spdlog::warn("SpaceMouse: spacenavd not reachable, retrying (the arm target holds).");
                    last_warn = std::chrono::steady_clock::now();
                }
                std::this_thread::sleep_for(std::chrono::seconds(1));
                continue;
            }
            open = true;
            spdlog::info("SpaceMouse: connected to spacenavd.");
        }
        spnav_event ev;
        while (spnav_poll_event(&ev))
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (ev.type == SPNAV_EVENT_MOTION)
            {
                raw_ = {float(ev.motion.x), float(ev.motion.y), float(ev.motion.z),
                        float(ev.motion.rx), float(ev.motion.ry), float(ev.motion.rz)};
                last_motion_ = std::chrono::steady_clock::now();
                if (print_raw_ && last_motion_ - last_print > std::chrono::milliseconds(500))
                {
                    spdlog::info("SpaceMouse raw: x {} y {} z {} rx {} ry {} rz {}", ev.motion.x, ev.motion.y,
                                 ev.motion.z, ev.motion.rx, ev.motion.ry, ev.motion.rz);
                    last_print = last_motion_;
                }
            }
            else if (ev.type == SPNAV_EVENT_BUTTON && ev.button.press)
            {
                if (print_raw_) spdlog::info("SpaceMouse button {}", ev.button.bnum);
                if (ev.button.bnum == home_button_) ++home_presses_;
                if (ev.button.bnum == rotation_button_) ++rotation_presses_;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if (open) spnav_close();
}

}  // namespace wbc
