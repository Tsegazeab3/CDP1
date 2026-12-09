# Open issues: Brief 1 (tactical avoidance) and Brief 3 (connection protocol)

Reviewed 9 Dec 2026. B1 = Brief 1 (Tinsae), B3 = Brief 3 (Elias).

## Conflicts between the briefs
1. **ORCA vs DMPC.** B3 designs the link around ORCA. B1 picks DMPC, which needs a Raspberry Pi-class computer (B1 Q40). That computer isn't in B3's hardware, cost or power figures, which assume only an ESP32-S3.
2. **Messages.** DMPC and RMADER need neighbours' predicted paths (B1 Q11). B3 sends only position and velocity, plus 3 waypoints at 1–2 Hz.
3. **Test sweeps don't match the link design.**
   - Update rate: B1 tests 1, 5 and 10 Hz; B3 designs for 20–50 Hz.
   - Packet loss: B1 sweeps up to 50%; B3 cites 60% at about 20 m/s (Q14).
   - Typical latency: B1 assumes 200 ms; B3 targets 10 ms.
4. **Channel capacity.** One ESP-NOW channel fits about 26 drones at 50 Hz (B3 Q23). B1 wants DMPC tested with 50 neighbours.
5. **Range.** DMPC looks 20–60 m ahead and DAIDALUS hundreds of metres. Reliable ESP-NOW range is 55 m outdoors (B3).
6. **Non-cooperative timeout.** B1 says 2 missed update cycles, which is 100 ms at 20 Hz. B3 uses 300–500 ms.
7. **Manned aircraft.** B1 relies on DAIDALUS, but B3 makes ADS-B In, the only data source for them, optional.

## Missing from both briefs
8. **No sensor for things that don't broadcast** (birds, drones without Remote ID). B1 mentions "radar-only tracks" without naming any radar. ToF sensors reach only a few metres, while B3 Q18 needs 11–17 m (34 m target).
9. **No UAE rules on sensors were found.** ASTM F3442 is a US voluntary standard, listed in B1's references but never discussed. Check GCAA CAR-UAC and CAR-UAEX.
10. **Security sizing.**
    - The team's 32-byte target vs 46 bytes with HMAC, or 94 bytes with a signature.
    - Signature check time on the ESP32-S3 hasn't been measured. A published benchmark puts it at about 28 ms on the ESP32, which is too slow to sign every 20–50 Hz packet.
    - Key and certificate distribution isn't designed. Our proposal: certificates per flight from the centre, HMAC on the fast packets, a signed 1 Hz beacon.
11. **PX4 SITL.** B1 says it waits for CDP II, but Ferhan's PR already runs SkyMind on PX4 SITL.
12. **Brief 2 not seen.** B1 needs its position-error and update-rate numbers. It may also cover sensing (item 8).

## Still open inside Brief 3
13. The 2.4 GHz power limit: 10 mW or 100 mW. Ask TDRA.
14. Which Remote ID and U-space rules apply to SkyMind (experimental category?).
15. When the R12 50 ms timer stops: at detection or at the start of the manoeuvre.
16. UAE cellular coverage, latency and plan cost at 50–120 m.
17. How to synchronise clocks to 10 ms (needed for replay protection and position extrapolation).
18. **Firmware tampering is not covered.** Neither brief mentions secure boot, flash encryption, disabling debug access, or signed updates. B3 covers only physics checks on received data (Q6) and the captured-drone key risk (Q5).
