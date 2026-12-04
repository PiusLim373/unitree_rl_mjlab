#include "FSM/CtrlFSM.h"
#include "FSM/State_Damping.h"
#include "FSM/State_JointLock.h"
#include "FSM/State_RLBase.h"
#include "FSM/State_Velocity.h"

std::unique_ptr<LowCmd_t> FSMState::lowcmd = nullptr;
std::shared_ptr<LowState_t> FSMState::lowstate = nullptr;
std::shared_ptr<Keyboard> FSMState::keyboard = nullptr;

void init_fsm_state()
{
    auto lowcmd_sub = std::make_shared<unitree::robot::go2::subscription::LowCmd>();
    usleep(0.2 * 1e6);
    if(!lowcmd_sub->isTimeout())
    {
        spdlog::critical("The other process is using the lowcmd channel, please close it first.");
        unitree::robot::go2::shutdown();
    }
    FSMState::lowcmd = std::make_unique<LowCmd_t>();
    FSMState::lowstate = std::make_shared<LowState_t>();
    spdlog::info("Waiting for connection to robot...");
    FSMState::lowstate->wait_for_connection();
    spdlog::info("Connected to robot.");
}

int main(int argc, char** argv)
{
    auto vm = param::helper(argc, argv);

    std::cout << " --- Unitree Robotics --- \n";
    std::cout << "     Go2 + Z1 Controller \n";

    unitree::robot::ChannelFactory::Instance()->Init(0, vm["network"].as<std::string>());

    if (const auto g = param::config["gripper"])
    {
        gripper::config = {g["slot"].as<int>(), g["open"].as<float>(), g["closed"].as<float>(),
                           g["kp"].as<float>(), g["kd"].as<float>()};
        gripper::target = gripper::config.closed;
    }
    init_fsm_state();

    auto fsm = std::make_unique<CtrlFSM>(param::config["FSM"]);
    fsm->start();

    std::cout << "Controls (PS pad in Sim2Sim: A Cross, B Circle, X Triangle, Y Square, Start Options, L2 LT):\n"
              << "  [L2 + B]   Damping, from any state\n"
              << "  [L2 + A]   Damping -> JointLock (stand up, arm to its home pose)\n"
              << "  [Start]    JointLock <-> Velocity (the WBC policy); back only when stopped\n"
              << "  in Velocity: left stick walks, right stick turns, D-pad drives at a fixed speed\n"
              << "  [R1 + A]   arm target glides home; [R1 + Y / X / B] arm presets 1-3 (config.yaml)\n"
              << "  [R1 + L1]  SpaceMouse rotation on / off\n"
              << "SpaceMouse (in Velocity): push / lift / press to move the gripper target, tilt and\n"
              << "  twist to turn it (directions in the robot's heading frame); let go to hold.\n"
              << "  [left button] open the gripper, [right button] close it\n";

    while (true)
    {
        sleep(1);
    }

    return 0;
}
