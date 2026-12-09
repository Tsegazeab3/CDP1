# Results for the presentation (9 Dec 2026)

MODELLED results, not a PX4 flight: drones follow the strategic receipt exactly, the onboard tactical layer adds its
sidesteps, and the ESP-NOW link is a model (constants in `rak_ops/espnow/espnow_summary.json`).

| File | What |
|---|---|
| `rak_ops/receipt_rak_ops.json` | Strategic receipt: 9 D4ORM deliveries + emergency UAV 10 (no strategic slot), mission stages 1-4 |
| `rak_ops/modelled_rak_ops.json` | Modelled flight (0.1 s): receipt + tactical sidesteps, avoidance events (t 237.6-246.8 s, UAV 1/UAV 10, min 3.85 m) |
| `rak_ops/espnow/` | ESP-NOW logs: every 40-byte frame (`espnow_tx.csv`), every reception or loss (`espnow_rx.csv`), per-second series, summary |
| `espnow_sweep/espnow_sweep.csv` | Test 1 on the model: drones on one channel -> delivery and latency |

Show it in the browser (needs internet for the map and Cesium):

    python3 -m http.server 8000 -d sim/replay      # then open http://localhost:8000

`sim/replay/replay.json` is already built from these files. To rebuild everything:

    python3 sim/tactical_replay.py results/rak_ops/receipt_rak_ops.json --write results/rak_ops/modelled_rak_ops.json
    python3 sim/espnow_emulator.py --receipt results/rak_ops/modelled_rak_ops.json --out results/rak_ops/espnow
    python3 sim/replay/replay_export.py --receipt results/rak_ops/modelled_rak_ops.json --espnow results/rak_ops/espnow
