"""
SkyMind simulator: Micro XRCE-DDS agent + Gazebo (server and window) + N PX4 SITL drones, as one ROS 2 launch.

    ros2 launch sim/skymind_sim.launch.py scenario:=ring10 world:=default headless:=false gpu:=true

Order: agent and Gazebo start together; once the Gazebo world answers, ALL drones are started (0.5 s apart) and
join it (PX4_GZ_STANDALONE=1). When every drone has printed "Ready for takeoff", a READY line is printed and
`ready_file` (if given) is written. If the agent, Gazebo or any PX4 instance exits, the whole stack is shut down.
Ctrl+C stops everything. Full output of every process: ~/.ros/log/<run>/launch.log; PX4 logs: rootfs/<i>/log.

Drone spawn poses come from SCENARIOS in skymind_px4/skymind_controller.py (Gazebo x = East, y = North).
"""
import os
import re

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess, OpaqueFunction,
                            RegisterEventHandler, TimerAction)
from launch.event_handlers import OnProcessExit, OnProcessIO
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PX4_DIR = os.environ.get("PX4_DIR", os.path.expanduser("~/PX4-Autopilot"))
PX4_BIN = os.path.join(PX4_DIR, "build/px4_sitl_default/bin/px4")
GAP_S = 0.5                    # starting every PX4 in the same instant lost a drone in testing
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def say(msg):
    print(f"[skymind] {msg}", flush=True)


def scenario_poses(name):
    src = open(os.path.join(REPO, "skymind_px4", "skymind_controller.py")).read()
    s = src.index("SCENARIOS = {")
    e = src.index("SCENARIO = ", s)
    ns = {}
    exec(src[s:e], {"dict": dict}, ns)
    if name not in ns["SCENARIOS"]:
        raise RuntimeError(f"unknown scenario {name!r}; choose from {', '.join(ns['SCENARIOS'])}")
    sc = ns["SCENARIOS"][name]
    rel = ["0,0", sc["gz_pose_uav2"]] + [p for p in sc.get("gz_extra_poses", "").split(";") if p]
    # gz_origin: Gazebo x,y,z of drone 1's pad (real-world maps); the other poses are relative to it
    ox, oy, oz = (float(v) for v in (sc.get("gz_origin", "0,0,0").split(",") + ["0"])[:3])
    poses = []
    for p in rel:
        v = [float(c) for c in p.split(",")]
        x, y = v[0], v[1]
        dz = v[2] if len(v) > 2 else 0.0      # optional 3rd value: spawn height relative to gz_origin z (sloped ground)
        poses.append(f"{x + ox:g},{y + oy:g},{oz + dz:g}" if (ox or oy or oz or dz) else p)
    return poses, sc


def gz_env():
    """What PX4's gz_env.sh exports (Gazebo must find PX4's models, worlds, plugins and server config)."""
    models = os.path.join(PX4_DIR, "Tools/simulation/gz/models")
    worlds = os.path.join(PX4_DIR, "Tools/simulation/gz/worlds")
    plugins = os.path.join(PX4_DIR, "build/px4_sitl_default/src/modules/simulation/gz_plugins")
    join = lambda *p: ":".join(x for x in p if x)
    return {
        "GZ_SIM_RESOURCE_PATH": join(os.environ.get("GZ_SIM_RESOURCE_PATH", ""), models, worlds),
        "GZ_SIM_SYSTEM_PLUGIN_PATH": join(os.environ.get("GZ_SIM_SYSTEM_PLUGIN_PATH", ""), plugins),
        "GZ_SIM_SERVER_CONFIG_PATH": os.path.join(PX4_DIR, "src/modules/simulation/gz_bridge/server.config"),
    }, worlds


def build(context):
    arg = lambda n: LaunchConfiguration(n).perform(context)
    scenario, world = arg("scenario"), arg("world")
    poses, sc = scenario_poses(scenario)
    if world in ("", "auto"):
        world = sc.get("gz_world", "default")
    headless = arg("headless").lower() in ("1", "true", "yes")
    gpu = arg("gpu").lower() in ("1", "true", "yes")
    ready_file = arg("ready_file")

    if not os.access(PX4_BIN, os.X_OK):
        raise RuntimeError(f"PX4 SITL binary not found: {PX4_BIN} (build with: make px4_sitl)")
    genv, worlds = gz_env()
    if "/" in world or world.endswith((".sdf", ".world")):          # a world file (e.g. a real map, sim/make_world.py)
        world_sdf = os.path.expanduser(world)
        genv["GZ_SIM_RESOURCE_PATH"] += ":" + os.path.dirname(world_sdf)
        world = re.search(r'<world name="([^"]+)"', open(world_sdf).read()).group(1)
    else:
        world_sdf = os.path.join(worlds, f"{world}.sdf")
    if not os.path.isfile(world_sdf):
        raise RuntimeError(f"world file not found: {world_sdf}")
    n = len(poses)
    gfx = {"GALLIUM_DRIVER": "d3d12"} if gpu else {}
    say(f"scenario {scenario}: {n} drones | world {world} | {'headless' if headless else 'with window'}"
        f"{' | GPU' if gpu and not headless else ''}")

    actions, critical = [], []
    agent = ExecuteProcess(cmd=["MicroXRCEAgent", "udp4", "-p", "8888"], name="xrce_agent", output="log")
    server = ExecuteProcess(cmd=["gz", "sim", "--verbose=1", "-r", "-s", world_sdf], name="gz_server",
                            output="log", additional_env={**genv, **gfx})
    actions += [agent, server]
    critical += [("XRCE agent", agent), ("Gazebo server", server)]
    if not headless:
        actions.append(ExecuteProcess(cmd=["gz", "sim", "-g"], name="gz_gui", output="log",
                                      additional_env={**genv, **gfx}))

    wait_world = ExecuteProcess(
        cmd=["bash", "-c", f'for i in $(seq 300); do gz service -i --service "/world/{world}/scene/info" 2>&1 '
                           f'| grep -q "Service providers" && exit 0; sleep 1; done; exit 1'],
        name="wait_for_world", output="log")
    actions.append(wait_world)

    # ---- drones ----
    ready, seen = set(), {}
    px4s = []
    for i, pose in enumerate(poses):
        env = {
            "PX4_SYS_AUTOSTART": "4001", "PX4_SIM_MODEL": "gz_x500", "PX4_GZ_MODEL_POSE": pose,
            "PX4_GZ_WORLD": world, "PX4_GZ_STANDALONE": "1",
            "PX4_GZ_NO_FOLLOW": "1",            # otherwise every drone grabs the Gazebo camera
            "PX4_PARAM_NAV_DLL_ACT": "0",       # no ground station in simulation (no QGroundControl)
        }
        if i > 0:
            env["PX4_UXRCE_DDS_NS"] = f"uav_{i}"
        if headless:
            env["HEADLESS"] = "1"
        px4s.append(ExecuteProcess(cmd=[PX4_BIN, "-i", str(i), "-d"], cwd=PX4_DIR, name=f"px4_{i}",
                                   output="log", emulate_tty=True, additional_env=env))
    critical += [(f"PX4 drone {i + 1}", p) for i, p in enumerate(px4s)]

    def on_px4_output(i):
        def handler(event):
            for line in ANSI.sub("", event.text.decode(errors="replace")).splitlines():
                if "Ready for takeoff" in line and i not in ready:
                    ready.add(i)
                    say(f"drone {i + 1} ready ({len(ready)}/{n})")
                    if len(ready) == n:
                        say(f"READY: all {n} drones are up. Nothing is armed.")
                        if ready_file:
                            open(ready_file, "w").write("ready\n")
                elif ("ERROR" in line or "WARN" in line) and i not in ready:
                    msg = line.split("]", 1)[-1].strip()
                    if msg not in seen.setdefault(i, set()):     # each message once per drone while starting
                        seen[i].add(msg)
                        say(f"drone {i + 1}: {msg}")
        return handler

    for i, p in enumerate(px4s):
        actions.append(RegisterEventHandler(OnProcessIO(target_action=p, on_stdout=on_px4_output(i),
                                                        on_stderr=on_px4_output(i))))

    def on_world(event, _ctx):
        if event.returncode != 0:
            say("ERROR: the Gazebo world did not come up within 300 s")
            return [EmitEvent(event=Shutdown(reason="Gazebo world not ready"))]
        say(f"Gazebo world '{world}' ready - starting all {n} drones")
        return [TimerAction(period=GAP_S * i, actions=[p]) for i, p in enumerate(px4s)]

    actions.append(RegisterEventHandler(OnProcessExit(target_action=wait_world, on_exit=on_world)))

    # any essential process dying takes the whole stack down (no half-working simulator)
    for name, p in critical:
        def died(event, _ctx, name=name):
            say(f"ERROR: {name} exited (code {event.returncode}) - shutting the simulator down")
            return [EmitEvent(event=Shutdown(reason=f"{name} exited"))]
        actions.append(RegisterEventHandler(OnProcessExit(target_action=p, on_exit=died)))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("scenario", default_value="xcross"),
        DeclareLaunchArgument("world", default_value="auto",
                              description="PX4 world name, a world file path, or auto (the scenario's gz_world, else default)"),
        DeclareLaunchArgument("headless", default_value="false"),
        DeclareLaunchArgument("gpu", default_value="true"),
        DeclareLaunchArgument("ready_file", default_value=""),
        OpaqueFunction(function=build),
    ])
