# ENPIRE Closed-Loop Evolution (`dev 1..20`) & Unseen Test (`21..25`) Report

- **Code Brain**: `CODE_MODEL=deepseek-reasoner`
- **Vision Eye (VDM)**: `VDM_MODEL=claude-haiku-5-5` (sequential `--workers 1`)
- **Strict Split Isolation**:
  - **ENPIRE Dev Set (`seeds 1..20`)**: Closed-loop evolution (`EN -> PI -> R -> E` + Keep/Revert gate) via [07_enpire_evolve.py](../07_enpire_evolve.py).
  - **Unseen Held-Out Test Set (`seeds 21, 22, 23, 24, 25`)**: Zero-leakage head-to-head comparison via [03_cap_agent_v6.py](../03_cap_agent_v6.py) (`10` turns x `200` steps/turn, strictly `unprivileged`, `overlap >= 0.90`).
- **Process Integrity**: `error_count = 0` across all 10 unseen test episodes.

---

## 1. ENPIRE Closed-Loop Evolution Ledger (`dev seeds 1..20`)

Source: [enpire_dev20_ledger.json](./enpire_dev20_ledger.json) -> evolved output [skill_library_enpire.py](../skill_library_enpire.py)

| Iter | Gate | Dev Success (`1..20`) | Mean Overlap | False-Aligned | Mean Steps | Hypothesis & Gate Outcome |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `0` | `BASELINE` | `13/20 (65.0%)` | `0.8828` | `4` | `517.0` | Base [skill_library.py](../skill_library.py) (v1) |
| `1` | `REVERT` | `12/20 (60.0%)` | `0.8630` | `1` | `760.6` | Global tolerance tighten (`0.003/0.022`) regressed 8 seeds (`[2, 5, 8, 9, 10, 11, 15, 19]`) -> reverted |
| `2` | `INVALID` | `-` | `-` | `-` | `-` | Syntax error line 434 -> rejected by AST gate |
| **`3`** | **`KEEP`** | **`15/20 (75.0%)`** | **`0.8902`** | **`0`** | `666.5` | Preserved v1 core; added tightly gated `_micro_polish` inside `align_block_to_goal()` -> `+2` solved, `false_aligned 4 -> 0` |
| `4` | `REVERT` | `15/20 (75.0%)` | `0.8902` | `0` | `667.2` | No metric gain (`mean_steps` +0.7) -> reverted |
| `5` | `REVERT` | `13/20 (65.0%)` | `0.8766` | `0` | `694.0` | Low-z repeated lever push regressed 4 seeds (`[1, 5, 8, 14]`) -> reverted |

---

## 2. Unseen Held-Out Test Set (`seeds 21..25`): V6 (v1) vs V8-ENPIRE (`skill_library_enpire.py`)

### Aggregate

| Group | Skill Library | Success | Mean Overlap | Median Overlap | Min-Max | Mean Turns | Mean Steps | Code Out Tokens | Total Wall Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **V6 Baseline** | [skill_library.py](../skill_library.py) (`v1`) | **5/5 (100.0%)** | **`0.9450`** | **`0.9309`** | `0.9285-0.9879` | `5.8` | `938.2` | `45,079` | `831.0s` (`166.2s`/seed) |
| **V8-ENPIRE** | [skill_library_enpire.py](../skill_library_enpire.py) (`iter3`) | **3/5 (60.0%)** | `0.9140` | `0.9164` | `0.8485-0.9552` | **`3.8`** | **`634.8`** | **`35,276`** (`-21.7%`) | **`642.6s`** (`128.5s`/seed) |

### Per-Seed Breakdown

| Seed | Init Difficulty (`dist`, `dyaw`, `ov0`) | V6 Baseline (`v1`) | V8-ENPIRE (`iter3`) | Comparison Notes |
| :---: | :--- | :---: | :---: | :--- |
| **21** | `0.084m`, `-64.3 deg`, `0.2958` | **PASS `0.9309`** (`10t`, `1628s`, `236.6s`) | **PASS `0.9539`** (`3t`, `539s`, `107.9s`) | ENPIRE **2.2x faster**, higher overlap (`+0.0230`) |
| **22** | `0.114m`, `-171.7 deg`, `0.1067` | **PASS `0.9297`** (`2t`, `390s`, `79.1s`) | **PASS `0.9552`** (`6t`, `828s`, `173.3s`) | ENPIRE higher overlap (`+0.0255`) |
| **23** | `0.020m`, `+147.9 deg`, `0.4158` | **PASS `0.9285`** (`4t`, `599s`, `160.5s`) | **PASS `0.9164`** (`5t`, `905s`, `163.2s`) | Comparable pass |
| **24** | `0.054m`, `-87.0 deg`, `0.2533` | **PASS `0.9879`** (`6t`, `1060s`, `174.0s`) | FAIL `0.8485` (`3t`, `552s`, `104.3s`) | Agent bypassed `align_block_to_goal()` and called `FINISH` at `dist=5.0mm` |
| **25** | `0.066m`, `-82.6 deg`, `0.2461` | **PASS `0.9479`** (`7t`, `1014s`, `180.8s`) | FAIL `0.8958` (`2t`, `350s`, `93.9s`) | Agent called `fine_align_block()` (`dist=3.0mm`) & `FINISH` (`0.8958 < 0.90`) |

---

## 3. Root-Cause Diagnosis of the Generalization Gap (`21..25`)

1. **Rollout Harness vs Agent Usage Mismatch**:
   - [07_enpire_evolve.py](../07_enpire_evolve.py) rolled out `align_block_to_goal()` directly on `dev 1..20`, so `iter3` placed `_micro_polish` inside `align_block_to_goal()` while leaving `get_pose_error(dist_tol=0.006, yaw_tol=0.04)` and `fine_align_block(dist_tol=0.005)` unchanged.
   - In unseen tests `24` and `25`, the coding agent manually composed `rotate_block_to_goal -> push_block_toward_goal -> fine_align_block` instead of `align_block_to_goal`, **bypassing `_micro_polish`**, and called premature `FINISH` at Turns 2-3 (`0.8485` and `0.8958`).
2. **Lesson for ENPIRE Skill Evaluation**:
   - Future ENPIRE rollout gates should test both `align_block_to_goal()` and direct sub-skill composition (`fine_align_block()` / `get_pose_error()`), ensuring improvements propagate regardless of which public skill the agent chooses at test time.
