# PushT-v1 CaP-X + ENPIRE Ablation Report (V5 -> V8)

- **Setup**: Multi-turn CaP-Agent over ManiSkill3 `PushT-v1` (strictly unprivileged: `get_progress()` exposes only `steps_used` and `steps_left`), `10` turns x `200` sim steps/turn (`2000` max sim steps), success criterion `overlap >= 0.90`.
- **Models**: Reasoning code model (`CODE_MODEL=deepseek-reasoner`) + VDM vision observer (`VDM_MODEL=claude-haiku-5-5`, sequential `--workers 1`).
- **Held-out Split**: 5 seeds (`11, 12, 16, 18, 19`), disjoint from `skill_library.py` (v1) training seeds `[1, 4, 7, 8, 9]`.
- **Training Source**: `skill_library.py` (v1) compiled via [05_compile_skills.py](../05_compile_skills.py) from V4 privileged trajectories on `[1, 4, 7, 8, 9]`; `skill_library_v2.py` evolved via single-round failure reflection in [06_evolve_skills.py](../06_evolve_skills.py) from V6 `seed 16` + V7 `seed 11` failure dossiers.
- **Process Integrity**: `error_count = 0` across all 20 episode evaluations.

---

## 1. Aggregate Comparison (V5 -> V6 -> V7 -> V8)

| Version | Method | Success | Mean Overlap | Median Overlap | Mean Turns | Mean Steps | Code Out Tokens | Mean Wall Time | Agent Script |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **V5** | Multi-turn + VDM (no skill lib) | **1/5 (20.0%)** | `0.4642` | `0.4085` | `9.6` | `850.0` | `383,547` (`76.7k`/seed) | `616.9s` | [03_cap_agent_v5.py](../03_cap_agent_v5.py) |
| **V6** | V5 + Auto-Synthesized Skills v1 | **4/5 (80.0%)** | `0.7782` | `0.9261` | `3.6` | `608.0` | **`46,846`** (`9.4k`/seed) | **`96.0s`** | [03_cap_agent_v6.py](../03_cap_agent_v6.py) |
| **V7** | V6 + Parallel Ensemble (`K=3`) | **4/5 (80.0%)** | **`0.9282`** | **`0.9479`** | **`3.0`** | **`510.8`** | `230,473` (`46.1k`/seed) | `203.1s` | [03_cap_agent_v7.py](../03_cap_agent_v7.py) |
| **V8** | V6 + Failure-Reflection Skills v2 | **3/5 (60.0%)** | `0.6875` | `0.9188` | `8.0` | `1134.6` | `176,993` (`35.4k`/seed) | `337.8s` | [skill_library_v2.py](../skill_library_v2.py) |

---

## 2. Per-Seed Breakdown (`11, 12, 16, 18, 19`)

| Seed | Init Difficulty (`dist`, `dyaw`, `ov0`) | V5 (No Skills) | V6 (Skills v1) | V7 (Ensemble K=3 + v1) | V8 (Single-Shot v2) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **11** | `0.084m`, `-54.8 deg`, `0.3358` | FAIL `0.1527` (`8t`, `739s`) | **PASS `0.9261`** (`2t`, `388s`, `56.9s`) | FAIL `0.8691` (`1t`, `194s`, `48.9s`) | **PASS `0.9503`** (`8t`, `1362s`, `259.5s`) |
| **12** | `0.031m`, `+137.0 deg`, `0.4400` | **PASS `1.0000`** (`10t`, `680s`, `388.9s`) | **PASS `0.9479`** (`2t`, `348s`, `71.0s`) | **PASS `0.9539`** (`2t`, `305s`, `118.9s`) | **PASS `0.9188`** (`4t`, `686s`, `141.7s`) |
| **16** | `0.110m`, `-34.7 deg`, `0.2024` | FAIL `0.7600` (`10t`, `354s`, `552.6s`) | FAIL `0.1467` (`5t`, `653s`, `151.8s`) | **PASS `0.9479`** (`6t`, `1015s`, `494.6s`) | **PASS `0.9261`** (`8t`, `863s`, `213.2s`) |
| **18** | `0.038m`, `+157.4 deg`, `0.3479` | FAIL `0.0000` (`10t`, `1074s`, `498.4s`) | **PASS `0.9600`** (`5t`, `897s`, `108.6s`) | **PASS `0.9479`** (`4t`, `662s`, `247.2s`) | FAIL `0.0776` (`10t`, `1462s`, peak `0.6145`) |
| **19** | `0.102m`, `-16.8 deg`, `0.0897` | FAIL `0.4085` (`10t`, `1403s`, `578.2s`) | **PASS `0.9103`** (`4t`, `754s`, `91.8s`) | **PASS `0.9224`** (`2t`, `378s`, `106.0s`) | FAIL `0.5648` (`10t`, `1300s`, peak `0.6679`) |

---

## 3. Key Ablation Findings

1. **Skill Library Impact (V5 -> V6)**:
   - Adding [skill_library.py](../skill_library.py) jumped held-out success from **20% (`1/5`) to 80% (`4/5`)**, raised mean overlap from **`0.4642` to `0.7782`** (median `0.4085 -> 0.9261`), cut code output tokens by **8.2x** (`383,547 -> 46,846`), and sped up wall time by **6.4x** (`616.9s -> 96.0s` per episode).
2. **Parallel Ensembled Reasoning Impact (V6 -> V7)**:
   - Adding `K=3` sampling + aggregation ([03_cap_agent_v7.py](../03_cap_agent_v7.py)) achieved the **highest mean overlap (`0.9282`)** and fewest turns (`3.0` mean, `2` median), rescuing V6's hardest geometric failure (`seed 16`: `0.1467 -> 0.9479`), at `4.9x` V6's code token cost (`230,473`).
   - Only `seed 11` failed (`0.8691`), solely due to premature Turn 1 `FINISH` at `dist=6.7mm, dyaw=1.0 deg`.
3. **Why Single-Shot Rewrite V8 Regressed on `seed 18/19` (Motivating Full ENPIRE Keep/Revert)**:
   - [skill_library_v2.py](../skill_library_v2.py) added `41x41` geometric `_est_iou` and multi-angle standoff retries, rescuing `seed 11 -> 0.9503` and `seed 16 -> 0.9261`.
   - However, rewriting from scratch into a shared `_push_line()` helper stripped v1's zero-crossing stops and `3-7mm` micro-stepping + pre-lift backoff, causing overshoot oscillations on `seed 18/19`.
   - This directly motivated implementing full paper-faithful ENPIRE closed-loop evolution with incremental edits and strict Keep/Revert regression gating in [07_enpire_evolve.py](../07_enpire_evolve.py) (see [enpire_unseen_21_25.md](./enpire_unseen_21_25.md)).
