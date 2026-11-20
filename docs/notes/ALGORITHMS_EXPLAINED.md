# Strategic Deconfliction Algorithms — Plain-Language Guide

How each algorithm in the CDP1 framework works, with pros and cons.
Citation keys refer to the reference list in [`DECISION_LOG.md`](DECISION_LOG.md).

---

## Two families

- **Search-based** (SIPP, Corridor SIPP, FCFS, ECBS): split the airspace into places and time slots, then
  *search* for a route through free slots. Usually one drone at a time.
- **Sampling-based optimisation** (MPPI, CEM, D4ORM, D4ORM-D): start with rough flight plans for *all* drones,
  try many random variations, score them, and move towards the better ones. All drones at once.

---

## 1. FCFS on 4D operational intents (industry baseline)
**Idea:** Like booking a meeting room. Each drone files its flight plan as a set of 4D boxes (space + time).
If a new plan overlaps one already approved, it is delayed (or moved) until it doesn't. First come, first served. [ASTM-F3548]

| Pros | Cons |
|---|---|
| This is what real U-space/UTM standards do — the realistic reference | Unfair to late requests: the first drone gets the best route |
| Very fast and simple; easy to explain to regulators | Mostly solves conflicts by waiting, not by smarter routes |
| Separation is guaranteed by construction | Doesn't optimise the whole fleet |

## 2. SIPP — Safe Interval Path Planning (any-angle 3D version planned)
**Idea:** For every point in the airspace, list the *time windows* when it is free ("safe intervals").
Then run A* (a classic shortest-path search) over (place, time window) pairs to find the earliest arrival.
Drones are planned one after another in priority order; each later drone treats earlier ones as moving obstacles.
[Phillips11]; any-angle multi-agent version [Yakovlev17].

| Pros | Cons |
|---|---|
| Fast — grouping time into windows keeps the search small | One drone at a time: early drones are never moved to help later ones |
| Optimal and complete for a single drone on its graph [Phillips11] | Result depends on priority order; can fail where a joint plan exists |
| Easy to explain and verify; separation is checked exactly | Quality limited by how finely space is discretised |
| Any-angle versions remove grid zig-zags [Yakovlev17] | Original assumes drones can stop instantly (no inertia) |

## 3. Corridor SIPP (structured-airspace concept)
**Idea:** Same SIPP search, but drones may only fly along a network of corridors ("roads in the sky") with fixed
altitude layers. A reservation table books each corridor segment and each climb/descent column for a time slot.
Drones can slow down to arrive when a slot opens. [Phillips11], lane-based UTM [Sacharny-Lanes].

| Pros | Cons |
|---|---|
| Very predictable traffic — easy to supervise, like real ATM routes | Rigid: drones detour even when the direct path is free |
| Cheap to compute; scales well in dense, constrained cities [CityU-Routes], [Drones24] | Concentrates traffic on corridors, which can increase local conflicts [Sunil15] |
| Layer changes and climbs are explicitly reserved | Needs someone to design the corridor network |

## 4. MPPI — Model Predictive Path Integral
**Idea:** Take the current plan, make e.g. 64 noisy copies, simulate each one, score them (reach goal, keep
separation, respect limits), then take a **weighted average** where better copies get much more weight. Repeat. [Williams18]
(Our version is an offline full-horizon optimiser, without the paper's receding horizon and smoothing.)

| Pros | Cons |
|---|---|
| Simple and works with any drone model, including non-smooth costs | Fixed noise level: explores poorly, can get stuck in local minima [Zhang26] |
| Runs in parallel on GPU/CPU (JAX) | No guarantee of separation — collisions are only penalised |
| Standard baseline in robotics | Needs tuning (temperature, noise) |

## 5. CEM — Cross-Entropy Method
**Idea:** Like MPPI, but instead of a weighted average it keeps only the **top few** samples (the "elite", 5 % in
our code) and refits both the average plan *and* how much noise to use next time. The search narrows as it improves. [DeBoer05]

| Pros | Cons |
|---|---|
| Adapts its own exploration — shrinks noise as it converges | Can converge too early and lose diversity |
| Very simple, robust, few parameters | Throws away most samples (wasteful) |
| Parallel, model-agnostic | No separation guarantee; soft penalties only |

## 6. D4ORM — Diffusion-based multi-robot trajectory optimisation
**Idea:** Borrowed from image-generating diffusion models, but **without any neural network**. It starts with
lots of noise and removes it step by step. At each step it samples variations, scores them, and nudges the plan
towards the good ones — big exploratory moves early, fine adjustments late. After one full pass it starts again
from the improved plan ("iterative deformation"). All drones are optimised together. [Zhang26]

| Pros | Cons |
|---|---|
| Explores widely early and refines late — escapes local minima that trap MPPI [Zhang26] | Optimises all drones jointly — slows down and weakens with many drones [Zhang26, Sec. V] |
| Finds conflict-free plans faster and more reliably than MPPI/CEM in the paper's tests | Separation is a soft penalty — needs a final safety check for certification |
| Learning-free: no training data needed | Heavier compute (seconds, not milliseconds) |
| Handles mixed fleets and 3D; demonstrated on 10 real quadrotors | Newer method — fewer independent validations |

## 7. D4ORM-D — Decoupled D4ORM (main method)
**Idea:** Run D4ORM, then look at which drones failed (collided or missed their goal). Group drones that collided
with each other, keep successful drones fixed (as moving obstacles), and re-optimise only the failed groups.
Repeat until everyone succeeds; then optionally polish the whole fleet together. Inspired by Conflict-Based Search. [Zhang26, Alg. 3]

| Pros | Cons |
|---|---|
| Scales to many drones (100 in the paper) by working on small groups | More complex to implement and explain |
| Focuses effort where problems actually are | Fixing successful drones can miss better joint solutions |
| Keeps D4ORM's exploration strengths | Still soft-penalty separation; no formal guarantee |

## 8. ECBS — Enhanced Conflict-Based Search (optional)
**Idea:** Plan every drone separately while ignoring others. Find the first conflict, then branch: "drone A must
avoid that spot at that time" vs. "drone B must". Keep resolving conflicts until none remain. ECBS accepts
slightly sub-optimal answers for big speed-ups. Followed by smoothing into flyable trajectories. [Hoenig18]; kinodynamic variant [Moldagalieva24].

| Pros | Cons |
|---|---|
| Standard multi-agent planning baseline — reviewers expect it | Can blow up in very congested scenarios |
| Bounded sub-optimality; complete on its graph | Needs a discretised roadmap, then smoothing |
| Proven on real quadrotor swarms with downwash-aware separation [Hoenig18] | More engineering effort to add |

---

## At a glance

| Algorithm | Family | Plans drones | Separation guaranteed? | Speed | Role in CDP1 |
|---|---|---|---|---|---|
| FCFS | Search / rules | One at a time | Yes | Very fast | Industry baseline |
| SIPP (any-angle 3D) | Search | One at a time | Yes (on its graph) | Fast | Classical baseline |
| Corridor SIPP | Search | One at a time | Yes | Fast | Structured-airspace concept |
| MPPI | Sampling | All together | No (soft) | Seconds | Sampling baseline |
| CEM | Sampling | All together | No (soft) | Seconds | Sampling baseline |
| D4ORM | Sampling (diffusion) | All together | No (soft) | Seconds | Ablation |
| D4ORM-D | Sampling (diffusion) | Groups | No (soft) | Seconds | **Main method** |
| ECBS | Search | All (via conflicts) | Yes (on its graph) | Varies | Optional |

---

## Sources reviewed for this guide
See the full reference list in [`DECISION_LOG.md`](DECISION_LOG.md#references). Most important:
[Zhang26], [Phillips11], [Yakovlev17], [Williams18], [DeBoer05], [Hoenig18], [Moldagalieva24],
[Sacharny-Lanes], [Sunil15], [ASTM-F3548], [CityU-Routes], [Drones24].
