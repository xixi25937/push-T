# Phase 2 Report: `grok-4.7` (`Code=high / VDM=high`) 50-Seed Benchmark (`V6` vs `V8-ENPIRE`)

- **Task & Protocol**: ManiSkill3 3D `PushT-v1`, strictly unprivileged closed-loop control (`get_progress()` exposes only `steps_used` / `steps_left`), `10` turns × `200` sim steps/turn (`2000` max sim steps), success threshold `overlap >= 0.90`, AST sandbox hardened (`02_cap_gym.py`, `05_compile_skills.py`).
- **Model Configuration**: Unified `grok-4.7` with `THINKING_EFFORT=high` (Code Brain) and `VDM_THINKING_EFFORT=high` (VDM Visual Observer).
- **Strict Split Isolation**:
  - `skill_library.py` (`v1`): distilled from training seeds `[1, 4, 7, 8, 9]`.
  - ENPIRE evolution dev set: `dev seeds 1..9` -> [skill_library_enpire_grok_high_dev1_9.py](skill_library_enpire_grok_high_dev1_9.py) (ledger: [enpire_dev1_9_ledger.json](enpire_dev1_9_ledger.json)).
  - Blind evaluation set: **50 strictly unseen seeds `10..59`** (`0` overlap with `v1` train and ENPIRE `dev 1..9`).
- **Process Integrity**: **`50/50` clean episodes (`error_count = 0`)** for both V6 and V8-ENPIRE, with all `50/50` true `wall_sec > 0` preserved.
- **Note on V5 / V7**: Under `high/high`, V5 (no skills) and V7 (`K=3` ensemble) repeatedly exceeded `3600s`/seed and were cancelled; Phase 1's `grok-4.7` (`medium/low`) V5 no-skills baseline (`0/5 = 0.0%`, `2006.1s`/seed) is cited below for skill-library contrast.

---

## 1. ENPIRE Closed-Loop Evolution (`dev 1..9`, `grok-4.7 high`)

Starting from [skill_library.py](../skill_library.py) (`v1`), ENPIRE evolved and kept `iter 3` ([skill_library_enpire_grok_high_dev1_9.py](skill_library_enpire_grok_high_dev1_9.py)):

| Iter | Gate | Dev Success (`1..9`) | Mean Overlap | False-Aligned | Mean Steps | Outcome |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `0` | `BASELINE` | `7/9 (77.8%)` | `0.9402` | `2` | `467.2` | Initial baseline |
| `1` | `REVERT` | `6/9 (66.7%)` | `0.8971` | `1` | `618.6` | REVERT: success 6/9 < 7/9 (improved=[1, 4], regressed=[2, 3, 5, 6, 7, 9]) |
| `2` | `INVALID` | - | - | - | - | Validation error: Disallowed builtin/name: getattr |
| `3` | `KEEP` | `8/9 (88.9%)` | `0.9422` | `1` | `475.6` | KEEP: success 7->8, mean_ov 0.9402->0.9422 (improved=[6], regressed=[]) |
| `4` | `REVERT` | `7/9 (77.8%)` | `0.9491` | `1` | `676.8` | REVERT: success 7/9 < 8/9 (improved=[1, 6], regressed=[2, 3, 4]) |
| `5` | `REVERT` | `7/9 (77.8%)` | `0.9491` | `1` | `676.8` | REVERT: success 7/9 < 8/9 (improved=[1, 6], regressed=[2, 3, 4]) |

**Verified Code-Level Edits (`v1 -> iter3`)**:
1. **`get_pose_error()`**: Added COM-frame two-box T-silhouette phase-averaged raster IoU (`_tee_mask`, `_estimate_iou`) and a near-miss veto band (`dist >= 0.0039 and abs(dyaw) >= 0.025`), cutting `dev 1..9` false-aligned early stops (`2 -> 1`).
2. **`fine_align_block()`**: Added `_hyp_iou()`-guided micro-creep specifically for in-tolerance residuals so borderline poses clear `0.90` without disturbing already-aligned blocks.

---

## 2. Main 50-Seed Comparison (`seeds 10..59`): V6 vs V8-ENPIRE

### Aggregate Success, Overlap & Efficiency

| Metric | V6 Baseline (`skill_library.py`) | V8-ENPIRE (`iter3`, `dev 1..9`) | Delta (`V8 - V6`) |
| :--- | :---: | :---: | :---: |
| **Final Success (`>= 0.90`)** | `34/50 (68.0%)` | **`35/50 (70.0%)`** | **`+1 seed (+2.0 pp)`** |
| **Ever Succeeded (`peak >= 0.90`)** | `38/50 (76.0%)` | **`40/50 (80.0%)`** | **`+2 seeds (+4.0 pp)`** |
| **Mean Final Overlap** | `0.8379` | **`0.8737`** | **`+0.0358`** |
| **Median Final Overlap** | `0.9248` | **`0.9284`** | `+0.0036` |
| **Mean Peak Overlap** | `0.8621` | **`0.8958`** | **`+0.0337`** |
| **Turns (All / Success Only)** | `4.96` (med `4.0`) / `4.38` (med `4.0`) | `4.96` (med `3.5`) / **`3.91` (med `3.0`)** | **`-0.47 turns`** on PASS |
| **Sim Steps (All / Success Only)** | `758.5` (med `622.5`) / `679.9` (med `615.0`) | `783.6` (med `573.5`) / **`635.0` (med `508.0`)** | **`-44.9 steps`** on PASS |
| **Code Output Tokens (Total / Mean)** | **`1,724,105`** (`34.5k`/seed) | `2,486,622` (`49.7k`/seed) | `+44.2%` |
| **VDM Output Tokens (Total / Mean)** | **`492,688`** (`9.9k`/seed) | `542,818` (`10.9k`/seed) | `+10.2%` |
| **Wall Time Total / Mean / Median** | **`35,948.4s`** / **`719.0s`** / **`398.7s`** | `47,622.5s` / `952.4s` / `477.8s` | `+32.5%` mean (`+19.8%` median) |
| **Code Sec Mean / Median** | **`484.4s`** / **`168.2s`** (`67.4%` of wall) | `691.1s` / `216.2s` (`72.6%` of wall) | `+42.7%` mean |
| **VDM Sec Mean / Median** | **`193.1s`** / **`175.6s`** (`26.9%` of wall) | `227.7s` / `178.2s` (`23.9%` of wall) | `+17.9%` mean |
| **Runtime / API Errors** | `0/50` | `0/50` | Clean |

> **Skill Library Contrast (citing Phase 1 V5 Baseline)**: Without a skill library, `grok-4.7` (`V5`, `medium/low`) scored **`0/5 (0.0%)`** at `2006.1s`/seed (`mean_ov=0.5062`). With skills (`V6` / `V8-ENPIRE`), even at the much heavier `high/high` reasoning setting over 50 unseen seeds, success reaches **`68.0%–70.0%`** (`ever_succeeded 76.0%–80.0%`) while cutting wall time by **`2.1×–2.8×`** vs `V5`.

### Paired Win / Loss Breakdown (`seeds 10..59`)
- **Final Outcome**: Both PASS **`24`** · V8-only PASS **`11`** (`20, 21, 35, 41, 43, 46, 47, 49, 50, 52, 54`) · V6-only PASS **`10`** (`14, 22, 26, 27, 29, 37, 42, 44, 45, 58`) · Both FAIL **`5`** (`13, 16, 18, 33, 36`).
- **Ever Succeeded**: Both **`33`** · V8-only **`7`** (`20, 35, 46, 47, 49, 50, 52`) · V6-only **`5`** (`14, 22, 26, 42, 58`) · Neither **`5`** (`13, 16, 18, 33, 36`).

---

## 3. Deep-Dive Diagnostics

### 3.1 The `0.8958–0.8982` Razor-Thin Near-Miss Cluster in V8-ENPIRE
A striking finding explains why V8-ENPIRE's `+0.0358` mean-overlap gain and `80.0%` `ever_succeeded` rate only translated to `+2.0 pp` final PASS (`35/50` vs `34/50`):
- **7 of V8-ENPIRE's 15 failures (46.7%)** finished inside **`0.8958–0.8982`** (`seeds 27, 29, 36, 37, 42, 44, 58`), just `0.0018–0.0042` below the `0.9000` cutoff.
- **4 of those 7 (`seeds 27, 29, 37, 44`)** had *already passed* (`peak 0.9030–0.9297`) on an earlier turn, then regressed by `~0.01` after a VDM false-negative prompted one extra nudge.
- By contrast, V6 had **9 premature `FINISH`es** including catastrophic low-overlap stops (`seed 33: 0.1345`, `seed 46: 0.1915`, `seed 47/49: 0.8485`), whereas V8-ENPIRE eliminated low-overlap false stops almost completely (`6/7` premature finishes were `>= 0.8958`).

### 3.2 Sub-Skill Invocation & `VDM=high` False-Negative Audit
Across all `248` executed turns in both groups:
- **Sub-skill usage**:
  - **V6**: `get_pose_error` (`198`), `fine_align_block` (`110`), `push_block_toward_goal` (`94`), `align_block_to_goal` (`87`), `rotate_block_to_goal` (`85`), `safe_approach` (`47`), fallback raw `move_ee` (`89` turns).
  - **V8-ENPIRE**: `get_pose_error` (`213`), `fine_align_block` (`115`), `rotate_block_to_goal` (`103`), `push_block_toward_goal` (`92`), `safe_approach` (`71`), `align_block_to_goal` (`64`), fallback raw `move_ee` (`108` turns).
- **`VDM=high` Occlusion False-Negatives**: Raising VDM from `low` to `high` did **not** eliminate target-occlusion false negatives. When `gt_success=True`, the closed loop still chose `regenerate` on **27 turns across 18 seeds (V6)** and **22 turns across 14 seeds (V8)**—directly causing **4/50 V6 regressions** (`seeds 21, 41, 43, 54`) and **5/50 V8 regressions** (`seeds 27, 29, 37, 44, 45`). Because the red T-block completely covers the flat gray T target once aligned (and the Panda wrist sits directly overhead in the fixed camera view), VDM frequently reports *"gray target not visible / overlap < 0.90"*.

### 3.3 Environment Bottleneck Exposed by Shared Hard Failures (`seed 18`)
Both V6 and V8 failed on `seeds 13, 16, 18, 33, 36`. Trajectory inspection of `seed 18` (`init_dist=0.038m`, `init_dyaw=+157.4°`) revealed a shared low-level bottleneck in [02_cap_gym.py](../02_cap_gym.py):
- `move_ee()` enforces a strict 6D wrist rotation lock (`rot_err` toward `_R0`) and silently breaks after `stall >= 4` (`< 1 mm` step movement) without reporting reachability failure.
- `safe_approach()` checks only vertical clearance (`ee[2] < tz + 0.009`) and ignores `xy` arrival error. When an approach point lands near a Panda wrist joint limit, the arm stalls ~5 cm short, `safe_approach` returns `clear=True`, and subsequent pushes swing in empty air for 4–5 consecutive turns—prompting both V6 and V8 to abandon skills for multi-kilobyte raw `move_ee` code (burning `1680–2842s`).
*(Kept unchanged here to preserve strict apples-to-apples comparability with Phase 1; flagged as primary Phase 3 engineering improvement.)*

### 3.4 Phase 2 (`high/high`) vs Phase 1 (`medium/low`) on Overlapping Seeds

| Subset | Phase 1 (`medium/low`) | Phase 2 (`high/high`) | Takeaway |
| :--- | :--- | :--- | :--- |
| **Ablation `[11,12,16,18,19]`** | V6: `3/5` (`mean_ov 0.7176`, `568.6s`/seed) | V6: `3/5` (`0.7101`, `1235.2s`/seed)<br>V8: `3/5` (`0.6742`, `939.8s`/seed) | Same `3/5` pass rate; `high/high` costs `~1.7–2.2×` wall time on hard seeds (`16, 18`). |
| **Unseen `[21..25]`** | V6: `4/5` (`ever 4/5`, `0.9154`, `553.4s`)<br>V8: `3/5` (`ever 5/5`, `0.7787`, `801.3s`) | V6: `4/5` (`ever 5/5`, `0.9009`, `798.8s`)<br>V8: **`4/5`** (`ever 4/5`, `0.8507`, `1621.5s`) | `high/high` lifted V8 on `[21..25]` from `3/5 -> 4/5` (`mean_ov 0.7787 -> 0.8507`), rescuing `seed 21` (`0.9685`) and `seed 23` (`0.9479`), at `~2×` wall time. |

---

## 4. Representative Demos (`demos/`)

| Scenario | Seed & Group | Outcome & Speedup | Before | After | Trajectory GIF (`256×256`, `<1MB`) & MP4 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **1-Turn Rescue (`22.8×` faster)** | `seed 41` V8-ENPIRE | V6 FAIL `0.8012` (`10t`, `2768.4s`) → **PASS `0.9479`** (`1t`, `121.2s`) | <img src="demos/seed41_v8_1turn_rescue/before.png" width="130"> | <img src="demos/seed41_v8_1turn_rescue/after.png" width="130"> | <img src="demos/seed41_v8_1turn_rescue/demo.gif" width="190"><br>[MP4](demos/seed41_v8_1turn_rescue/episode.mp4) |
| **Near-Perfect Rescue (`7.7×` faster)** | `seed 43` V8-ENPIRE | V6 FAIL `0.8715` (`10t`, `1666.5s`) → **PASS `0.9988`** (`3t`, `217.8s`) | <img src="demos/seed43_v8_near_perfect/before.png" width="130"> | <img src="demos/seed43_v8_near_perfect/after.png" width="130"> | <img src="demos/seed43_v8_near_perfect/demo.gif" width="190"><br>[MP4](demos/seed43_v8_near_perfect/episode.mp4) |
| **Perfect `1.0000` Alignment** | `seed 57` V8-ENPIRE | **PASS `1.0000`** (`2t`, `315` steps, `220.3s`) | <img src="demos/seed57_v8_perfect_1000/before.png" width="130"> | <img src="demos/seed57_v8_perfect_1000/after.png" width="130"> | <img src="demos/seed57_v8_perfect_1000/demo.gif" width="190"><br>[MP4](demos/seed57_v8_perfect_1000/episode.mp4) |
| **Large-Angle `+159.9°` Rescue** | `seed 50` V8-ENPIRE | V6 FAIL `0.2582` (`10t`) → **PASS `0.9430`** (`10t`, `2511.6s`) | <img src="demos/seed50_v8_160deg_rescue/before.png" width="130"> | <img src="demos/seed50_v8_160deg_rescue/after.png" width="130"> | <img src="demos/seed50_v8_160deg_rescue/demo.gif" width="190"><br>[MP4](demos/seed50_v8_160deg_rescue/episode.mp4) |
| **`7.1×` Speedup (Both PASS)** | `seed 24` V8-ENPIRE | V6 PASS (`7t`, `989.4s`) → **PASS `0.9479`** (`3t`, `140.1s`) | <img src="demos/seed24_v8_7x_speedup/before.png" width="130"> | <img src="demos/seed24_v8_7x_speedup/after.png" width="130"> | <img src="demos/seed24_v8_7x_speedup/demo.gif" width="190"><br>[MP4](demos/seed24_v8_7x_speedup/episode.mp4) |
| **Kinematic Stall Diagnosis** | `seed 18` V6 (`+157.4°`) | FAIL `0.5624` (`10t`, `2842.1s`): wrist rotation-lock silent stall | <img src="demos/seed18_v6_kinematic_stall/before.png" width="130"> | <img src="demos/seed18_v6_kinematic_stall/after.png" width="130"> | <img src="demos/seed18_v6_kinematic_stall/demo.gif" width="190"><br>[MP4](demos/seed18_v6_kinematic_stall/episode.mp4) |

---

## 5. Full 50-Seed Per-Seed Results (`seeds 10..59`)

Sanitized metrics JSON: [metrics/v6_50seeds.json](metrics/v6_50seeds.json) · [metrics/v8_enpire_50seeds.json](metrics/v8_enpire_50seeds.json)

| Seed | Init Difficulty (`dist`, `dyaw`, `ov0`) | V6 Baseline (`skill_library.py`) | V8-ENPIRE (`iter3`, `dev 1..9`) | Paired |
| :---: | :--- | :--- | :--- | :---: |
| **10** | `0.046m`, `-172.5°`, `0.315` | **PASS** `0.9394` (`4t`, `515s`, `278.2s`) | **PASS** `0.9479` (`4t`, `592s`, `431.8s`) | Both PASS |
| **11** | `0.084m`, `-54.8°`, `0.336` | **PASS** `0.9394` (`8t`, `1307s`, `1072.1s`) | **PASS** `0.9624` (`3t`, `546s`, `377.2s`) | Both PASS |
| **12** | `0.031m`, `+137.0°`, `0.440` | **PASS** `0.9539` (`3t`, `305s`, `187.0s`) | **PASS** `0.9539` (`2t`, `305s`, `385.0s`) | Both PASS |
| **13** | `0.093m`, `+8.2°`, `0.144` | FAIL `0.1442` (`10t`, `1382s`, `2779.1s`) | FAIL `0.1442` (`10t`, `1642s`, `3561.7s`) | Both FAIL |
| **14** | `0.100m`, `-34.9°`, `0.153` | **PASS** `0.9127` (`5t`, `805s`, `430.0s`) | FAIL `0.8485` (`7t`, `1251s`, `1090.5s`) | V6 Win |
| **15** | `0.044m`, `+13.0°`, `0.471` | **PASS** `0.9103` (`2t`, `335s`, `156.0s`) | **PASS** `0.9406` (`2t`, `281s`, `168.0s`) | Both PASS |
| **16** | `0.110m`, `-34.7°`, `0.202` | FAIL `0.1467` (`10t`, `1021s`, `1350.6s`) | FAIL `0.2388` (`10t`, `1536s`, `2128.6s`) | Both FAIL |
| **17** | `0.062m`, `+1.1°`, `0.285` | **PASS** `0.9503` (`3t`, `574s`, `351.4s`) | **PASS** `0.9018` (`10t`, `1003s`, `2662.7s`) | Both PASS |
| **18** | `0.038m`, `+157.4°`, `0.348` | FAIL `0.5624` (`10t`, `1366s`, `2842.1s`) | FAIL `0.3091` (`10t`, `1476s`, `1680.2s`) | Both FAIL |
| **19** | `0.102m`, `-16.8°`, `0.090` | **PASS** `0.9479` (`6t`, `978s`, `724.2s`) | **PASS** `0.9067` (`2t`, `381s`, `128.2s`) | Both PASS |
| **20** | `0.048m`, `+6.7°`, `0.425` | FAIL `0.8982` (`1t`, `135s`, `132.6s`) | **PASS** `0.9479` (`1t`, `187s`, `156.6s`) | **V8 Win** |
| **21** | `0.084m`, `-64.3°`, `0.296` | FAIL `0.7673` (pk `0.9673`) (`10t`, `1721s`, `1660.2s`) | **PASS** `0.9685` (`8t`, `1235s`, `2748.5s`) | **V8 Win** |
| **22** | `0.114m`, `-171.7°`, `0.107` | **PASS** `0.9188` (`6t`, `958s`, `778.8s`) | FAIL `0.4412` (`10t`, `1630s`, `2727.3s`) | V6 Win |
| **23** | `0.020m`, `+147.9°`, `0.416` | **PASS** `0.9418` (`4t`, `711s`, `391.6s`) | **PASS** `0.9479` (`8t`, `1434s`, `1703.0s`) | Both PASS |
| **24** | `0.054m`, `-87.0°`, `0.253` | **PASS** `0.9382` (`7t`, `1064s`, `989.4s`) | **PASS** `0.9479` (`3t`, `508s`, `140.1s`) | Both PASS |
| **25** | `0.066m`, `-82.6°`, `0.246` | **PASS** `0.9382` (`3t`, `538s`, `173.8s`) | **PASS** `0.9479` (`4t`, `706s`, `788.8s`) | Both PASS |
| **26** | `0.094m`, `-47.1°`, `0.217` | **PASS** `1.0000` (`5t`, `460s`, `366.7s`) | FAIL `0.8097` (`10t`, `1228s`, `3015.9s`) | V6 Win |
| **27** | `0.122m`, `+108.0°`, `0.062` | **PASS** `0.9248` (`5t`, `556s`, `892.8s`) | FAIL `0.8982` (pk `0.9115`) (`7t`, `1301s`, `1282.8s`) | V6 Win |
| **28** | `0.122m`, `+56.2°`, `0.080` | **PASS** `0.9285` (`2t`, `336s`, `139.7s`) | **PASS** `0.9200` (`2t`, `388s`, `256.9s`) | Both PASS |
| **29** | `0.196m`, `-36.9°`, `0.000` | **PASS** `0.9479` (`5t`, `800s`, `370.0s`) | FAIL `0.8958` (pk `0.9152`) (`7t`, `658s`, `1053.2s`) | V6 Win |
| **30** | `0.148m`, `+130.2°`, `0.161` | **PASS** `0.9139` (`3t`, `560s`, `138.8s`) | **PASS** `0.9394` (`3t`, `409s`, `526.6s`) | Both PASS |
| **31** | `0.060m`, `-159.0°`, `0.359` | **PASS** `0.9261` (`10t`, `1766s`, `1748.1s`) | **PASS** `0.9721` (`3t`, `553s`, `262.4s`) | Both PASS |
| **32** | `0.077m`, `+150.9°`, `0.194` | **PASS** `0.9382` (`4t`, `624s`, `479.5s`) | **PASS** `0.9152` (`3t`, `410s`, `266.5s`) | Both PASS |
| **33** | `0.072m`, `-129.7°`, `0.199` | FAIL `0.1345` (`1t`, `191s`, `194.3s`) | FAIL `0.8630` (`10t`, `1923s`, `2432.7s`) | Both FAIL |
| **34** | `0.099m`, `+45.9°`, `0.141` | **PASS** `0.9333` (`1t`, `187s`, `187.1s`) | **PASS** `0.9333` (`1t`, `187s`, `83.2s`) | Both PASS |
| **35** | `0.073m`, `-37.5°`, `0.253` | FAIL `0.8752` (`9t`, `996s`, `1854.0s`) | **PASS** `0.9600` (`3t`, `481s`, `383.6s`) | **V8 Win** |
| **36** | `0.031m`, `-64.8°`, `0.319` | FAIL `0.8970` (`2t`, `363s`, `176.8s`) | FAIL `0.8970` (`2t`, `363s`, `153.5s`) | Both FAIL |
| **37** | `0.109m`, `+8.7°`, `0.154` | **PASS** `0.9539` (`3t`, `482s`, `314.4s`) | FAIL `0.8958` (pk `0.9297`) (`10t`, `995s`, `1860.8s`) | V6 Win |
| **38** | `0.090m`, `-90.7°`, `0.198` | **PASS** `0.9479` (`4t`, `618s`, `273.1s`) | **PASS** `0.9139` (`5t`, `840s`, `668.0s`) | Both PASS |
| **39** | `0.105m`, `-154.4°`, `0.261` | **PASS** `0.9018` (`6t`, `994s`, `1014.1s`) | **PASS** `0.9006` (`5t`, `947s`, `350.0s`) | Both PASS |
| **40** | `0.162m`, `-122.5°`, `0.006` | **PASS** `0.9479` (`4t`, `612s`, `440.4s`) | **PASS** `0.9236` (`3t`, `470s`, `227.5s`) | Both PASS |
| **41** | `0.062m`, `+11.8°`, `0.332` | FAIL `0.8012` (pk `0.9479`) (`10t`, `1526s`, `2768.4s`) | **PASS** `0.9479` (`1t`, `167s`, `121.2s`) | **V8 Win** |
| **42** | `0.191m`, `+162.2°`, `0.000` | **PASS** `0.9248` (`4t`, `621s`, `315.2s`) | FAIL `0.8982` (`3t`, `549s`, `226.3s`) | V6 Win |
| **43** | `0.042m`, `-31.6°`, `0.427` | FAIL `0.8715` (pk `0.9224`) (`10t`, `1597s`, `1666.5s`) | **PASS** `0.9988` (`3t`, `428s`, `217.8s`) | **V8 Win** |
| **44** | `0.127m`, `+2.0°`, `0.122` | **PASS** `0.9394` (`3t`, `472s`, `246.6s`) | FAIL `0.8958` (pk `0.9030`) (`3t`, `555s`, `366.5s`) | V6 Win |
| **45** | `0.199m`, `+54.0°`, `0.000` | **PASS** `0.9685` (`6t`, `1125s`, `945.6s`) | FAIL `0.8061` (pk `0.9697`) (`10t`, `1524s`, `1329.9s`) | V6 Win |
| **46** | `0.088m`, `+113.7°`, `0.176` | FAIL `0.1915` (`1t`, `192s`, `252.0s`) | **PASS** `0.9479` (`3t`, `504s`, `225.9s`) | **V8 Win** |
| **47** | `0.123m`, `+131.6°`, `0.144` | FAIL `0.8485` (`2t`, `366s`, `99.6s`) | **PASS** `0.9333` (`9t`, `1704s`, `2118.1s`) | **V8 Win** |
| **48** | `0.046m`, `-147.4°`, `0.331` | **PASS** `0.9200` (`2t`, `363s`, `109.9s`) | **PASS** `0.9139` (`2t`, `366s`, `180.4s`) | Both PASS |
| **49** | `0.092m`, `-149.2°`, `0.234` | FAIL `0.8485` (`3t`, `578s`, `152.9s`) | **PASS** `0.9479` (`7t`, `1157s`, `2622.6s`) | **V8 Win** |
| **50** | `0.083m`, `+159.9°`, `0.240` | FAIL `0.2582` (`10t`, `1703s`, `1511.4s`) | **PASS** `0.9430` (`10t`, `1567s`, `2511.6s`) | **V8 Win** |
| **51** | `0.156m`, `+139.3°`, `0.178` | **PASS** `0.9248` (`6t`, `787s`, `1147.5s`) | **PASS** `0.9479` (`4t`, `686s`, `904.5s`) | Both PASS |
| **52** | `0.142m`, `+53.0°`, `0.002` | FAIL `0.8715` (`6t`, `970s`, `1159.7s`) | **PASS** `0.9115` (`2t`, `310s`, `130.1s`) | **V8 Win** |
| **53** | `0.138m`, `+63.0°`, `0.032` | **PASS** `0.9430` (`3t`, `323s`, `278.2s`) | **PASS** `0.9552` (`3t`, `553s`, `542.8s`) | Both PASS |
| **54** | `0.095m`, `-56.2°`, `0.236` | FAIL `0.8655` (pk `0.9188`) (`4t`, `699s`, `423.1s`) | **PASS** `0.9055` (`2t`, `324s`, `161.5s`) | **V8 Win** |
| **55** | `0.193m`, `+32.2°`, `0.000` | **PASS** `0.9479` (`3t`, `401s`, `363.6s`) | **PASS** `0.9442` (`4t`, `646s`, `651.5s`) | Both PASS |
| **56** | `0.113m`, `+172.7°`, `0.423` | **PASS** `0.9248` (`6t`, `1057s`, `405.8s`) | **PASS** `0.9418` (`4t`, `690s`, `523.8s`) | Both PASS |
| **57** | `0.101m`, `-60.8°`, `0.153` | **PASS** `0.9636` (`2t`, `318s`, `209.4s`) | **PASS** `1.0000` (`2t`, `315s`, `220.3s`) | Both PASS |
| **58** | `0.009m`, `+116.9°`, `0.605` | **PASS** `0.9552` (`5t`, `717s`, `528.7s`) | FAIL `0.8982` (`2t`, `323s`, `131.0s`) | V6 Win |
| **59** | `0.195m`, `+150.6°`, `0.002` | **PASS** `0.9479` (`6t`, `849s`, `477.4s`) | **PASS** `0.9527` (`6t`, `944s`, `734.9s`) | Both PASS |
