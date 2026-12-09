# LiteWing software-in-the-loop (SIL) simulation

Runs the **LiteWing's own flight code** on a PC with a physics model of the drone, so routes from the strategic planner can be tried before the hardware exists (CDP II).

## What is real firmware and what is new
| Part | Source |
|---|---|
| Route following (`planner.c`, `pptraj.c`) | LiteWing firmware, unchanged |
| PID controllers (position, velocity, attitude, rate) | LiteWing firmware, unchanged |
| Motor mixing (`power_distribution_stock.c`, X layout) | LiteWing firmware, unchanged |
| Main loop at 1 kHz, high-level commander | `sil_api.c` (copies the order and rates of `stabilizer.c` and `crtp_commander_high_level.c`) |
| Logging, parameters, motors, RTOS | `stubs/` (do nothing, or capture the motor outputs) |
| Motors, rigid body, sensors | `sim.py` (new physics model) |

Firmware sources are read from `../LiteWing/components/core/crazyflie`; nothing in `LiteWing/` is modified.

## Run
```bash
./build.sh                                   # compiles the firmware into build/liblitewing_sil.so
../venv/bin/python sim.py                    # take off at A (0,0), fly to B (2.5,1.5), land
../venv/bin/python sim.py --b 3,-1 --speed 0.8
../venv/bin/python sim.py --mission square   # 1 m square
../venv/bin/python sim.py --help             # all options (noise, mass, motor thrust, ...)
```
Output (in `output/`):
- a summary in the terminal
- `<mission>.png`: top view, position vs goal, route error, motor commands
- **`<mission>.html`: 3D replay of the flight.** One self-contained file (three.js and the flight data are inside it), so it opens offline in any browser and can be sent as is. Play/pause (space), speed, timeline, Free/Follow/Top camera, drone size 3× or real. Link options: `ab.html#t=7&pause&cam=follow` opens paused at 7 s in the follow view.

The "Unexpected value in sys.prefix" warning comes from calling the venv as `../venv` and is harmless.

## Stage 1 limits
- The firmware gets the **true state** as its position estimate. The Kalman filter with UWB TDoA is stage 2.
- Physical numbers in `sim.py` (`Params`): arm length from the v2.7 KiCad board; mass from the Circuit Digest LiteWing wiki (~45 g without battery) plus an estimated ~15 g battery. Motor thrust, inertia, motor lag and drag are **estimates**: no thrust test of the 720 motor with a 55 mm prop is published. Measure them on the real LiteWing.
- ESP32 timing (Wi-Fi, FreeRTOS tasks) is not simulated; test that on the real chip.

## First results (estimated parameters, 45 g model; rerun gives the 60 g numbers)
- The drone follows the route but **lags behind the planner goal** by about 0.5–1 s (route error up to ~40 cm while moving). This firmware version's position controller replaces the planner's velocity with its own PID output (`position_controller_pid.c`), so there is no velocity feed-forward.
- **Hover thrust check:** the firmware assumes hover at PWM 24000 (`thrustBase`). With a 0.34 N/motor thrust curve the model needs ~37000, so take-off is slow and overshoots to ~1.15 m. With 0.82 N/motor it hovers at ~24000. Measuring the real thrust curve settles which is right.

## Next stages
1. Kalman filter (`kalman_core.c`) + UWB TDoA (`tdoaEngine.c`) with simulated anchors, noise and dropouts.
2. Routes exported from the group's strategic planner instead of the test square.
3. Several LiteWings in one run; spoofed position messages.
