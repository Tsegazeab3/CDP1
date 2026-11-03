# CDP1 - Multi-UAV Tactical Deconfliction & Traffic Management

An end-to-end tactical collision avoidance and offboard guidance prototype for autonomous Unmanned Aerial Vehicles (UAVs) in UTM / U-Space operations.

- **Traffic Simulation:** [BlueSky Open Air Traffic Simulator](https://github.com/ProfLoek/BlueSky) (headless server mode streaming dynamic state).
- **Tactical Deconfliction Engine:** [Python-RVO2](https://github.com/sybrenstuvel/Python-RVO2) (Optimal Reciprocal Collision Avoidance / ORCA).
- **Autopilot Interface:** [PyMAVLink](https://github.com/ArduPilot/pymavlink) dispatching offboard velocity setpoints (`SET_POSITION_TARGET_LOCAL_NED`) to PX4 SITL over UDP (`127.0.0.1:14540`).

---

## Team Members & Contributors

| Name | Student ID | Institutional Email |
| :--- | :--- | :--- |
| **Tsegazeab Kebede** (Lead) | H00540222 | H00540222@hct.ac.ae |
| **Firaol Birhanu** | H00540197 | H00540197@hct.ac.ae |
| **Firew Borsamo** | H00540207 | H00540207@hct.ac.ae |
| **Elias Endashaw** | H00540220 | H00540220@hct.ac.ae |
| **Ferhan Ibrahim** | H00540217 | H00540217@hct.ac.ae |

---

## Project Structure

- `uav_deconfliction/` — Core implementation of tactical deconfliction bridge, scenario files, and pipeline launcher.
- `bluesky/` — Air traffic simulation components.
- `research_papers_for_cdp1/` — Research and literature papers on UTM, strategic and tactical deconfliction.
- `requirements.txt` — Python dependencies.
- `run_sim.sh` — Simulation execution script.

For detailed architecture, mathematical foundations, and run instructions, see [`uav_deconfliction/README.md`](uav_deconfliction/README.md).

---

## References & Literature

### Mendeley Reference Library (UAV Traffic Management & Trajectory Planning)

1. **Integrating AI for Autonomous UAV Traffic Management in Drone Logistic Operations: Challenges, Approaches, and Future Directions**
   - **Authors:** Fabio Suim Chagas, Neno Ruseno, Emre Koyuncu, Aurilla Aurelie Arntzen Bechina
   - **Publication:** *IFAC-PapersOnLine*, Vol. 59, No. 10, pp. 1191–1196 (2025)
   - **DOI / Link:** [10.1016/j.ifacol.2025.09.201](https://doi.org/10.1016/j.ifacol.2025.09.201)

2. **Robust MADER: Decentralized Multiagent Trajectory Planner Robust to Communication Delay in Dynamic Environments**
   - **Authors:** Kota Kondo, Reinaldo Figueroa, Juan Rached, Jesus Tordesillas, Parker C. Lusk, Jonathan P. How
   - **Publication:** *IEEE Robotics and Automation Letters* (RA-L) / [arXiv:2303.06222](https://arxiv.org/abs/2303.06222) (2023)

3. **Multi-Strategy Synthesis Based Artificial Bee Colony Algorithm for UAV Path Replanning**
   - **Authors:** Hao Li, Hua Wu
   - **Publication:** *2023 5th International Conference on Artificial Intelligence and Computer Applications (ICAICA)*, IEEE, pp. 835–840 (2023)
   - **DOI / Link:** [10.1109/ICAICA58456.2023.10405637](https://doi.org/10.1109/ICAICA58456.2023.10405637)

4. **Remote ID Spoofing-Aware Trajectory Planning for Small Unmanned Aerial Systems**
   - **Authors:** Jeremiah Webb, Bryce Bjorkman, Abel Diaz Gonzalez, Austin Coursey, Noah Dahle, Kailani Lemieux Mack, Filippos Fotiadis, Gautam Biswas, Bryan C. Ward, Abenezer Taye
   - **Publication:** [arXiv:2607.19650](https://arxiv.org/abs/2607.19650) (2026)

5. **The U-space Concept**
   - **Author:** Mikko Huttunen
   - **Publication:** *Air and Space Law* (2019)

### Additional Project Literature (`research_papers_for_cdp1/`)

6. **Denoising Multi-Robot Trajectories (D4ORM)**
   - **Authors:** Yuhao Zhang, Keisuke Okumura, Ajay Shankar, Amanda Prorok
   - **Publication:** *IEEE Transactions on Robotics* / [arXiv:2609.35651](https://arxiv.org/abs/2609.35651) (2026)

7. **Application of DRL-Based Algorithm for the Resolution of Strategic Conflicts in U-Space Airspaces**
   - **Authors:** Manuel González, Sandra Amarillo, Alex Sanchis, Juan Vicente Balbastre
   - **Publication:** *Aerospace* / 15th EASN International Conference (2025/2026)
