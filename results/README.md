# Results for the presentation (9 Dec 2026)

Includes the **PX4 SITL + Gazebo run** (`rak_ops/px4_run/`) and the **modelled flight** (`rak_ops/modelled/`, labelled comparison where drones follow the receipt exactly plus tactical sidesteps). Both use the ESP-NOW link model (`sim/espnow_emulator.py`, constants in `espnow_summary.json`).

| File / Folder | What |
|---|---|
| `rak_ops/receipt_rak_ops.json` | Strategic receipt: 9 D4ORM deliveries + emergency UAV 10 (no strategic slot), mission stages 1–4 |
| `rak_ops/px4_run/` | Measured PX4 SITL + Gazebo flight (`20261209T183607Z_rak_ops_tactical_p1_77a2ad`): all 10 routes completed (mean tracking error 0.132–0.326 m), emergency encounter UAV 1/UAV 10 (`TAC_AVOID` t 260.8 s, `TAC_RESOLVED` t 270.0 s, min airborne sep 3.847 m at t 267.1 s; `landed_confirmed` timed out at 90 s on sloped destination terrain after touching down), + ESP-NOW logs from measured positions (`33,388` frames, `99.39 %` delivery ≤ 55 m, p95 latency `2.991 ms`) |
| `rak_ops/modelled/` | Modelled comparison (`modelled_rak_ops.json` at 0.1 s + `espnow/`): receipt + tactical sidesteps (UAV 1/UAV 10, t 237.6–246.8 s, min 3.85 m; `28,756` frames, `99.24 %` delivery ≤ 55 m, p95 latency `3.029 ms`) |
| `espnow_sweep/espnow_sweep.csv` | Test 1 on the model: drones on one channel -> delivery and latency |

Show it in the browser (needs internet for the map and Cesium):

    python3 -m http.server 8000 -d sim/replay      # then open http://localhost:8000

`sim/replay/replay.json` is built from the Gazebo PX4 run. To rebuild it or switch to the modelled comparison:

    python3 sim/replay/replay_export.py results/rak_ops/px4_run --espnow results/rak_ops/px4_run/espnow
    python3 sim/replay/replay_export.py --receipt results/rak_ops/modelled/modelled_rak_ops.json --espnow results/rak_ops/modelled/espnow -o sim/replay/replay_modelled.json
