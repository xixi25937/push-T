# Agentic Robot: CaP-X & ENPIRE on 3D Push-T

在 **ManiSkill3 (`PushT-v1`)** 3D 物理仿真环境中，从零搭建并系统验证 **CaP-X**（CaP-Gym 沙盒原语 + CaP-Agent0 多轮 REPL / VDM 视觉差分 / 自动技能库合成 / 并行推理集成）与 **ENPIRE**（确定性评测 + 跨局失败反思 + Keep/Revert 闭环技能自进化）的完整工程与消融实验项目。

---

## 1. 全流程架构与核心设计

项目坚持 **零先验作弊策略（Zero Hardcoded Strategy）** 与 **严格无特权评测（Strict Unprivileged Evaluation）**：
- 模型只能看见桌面边界、T 型块几何尺寸与 5 个底层原子原语：
  `get_ee_pos()`, `get_block_pose()`, `get_goal_pose()`, `get_progress()`, `move_ee(x, y, z, ...)`
- **特权 vs 无特权切换与防作弊沙盒加固（`02_cap_gym.py`, `05_compile_skills.py`）**：
  - `privileged=False` 时，`get_progress()` 仅向 Agent 暴露 `{'steps_used': int, 'steps_left': int}`，真实 `overlap` 与 `success` 仅由评测 Harness 后台记录。
  - **AST 事前白名单与运行时隔离**：仅允许导入 `math`/`numpy`，禁用双下划线属性遍历与危险内置函数（`eval`/`exec`/`getattr`/`open` 等），最小化 `SAFE_BUILTINS`，并以闭包封装 5 个原语（防止 `__self__` 反射越权）；无特权模式下 AST 严禁读取或引用 `'overlap'` / `'success'` 字面量。
- **训练 / 开发 / 盲测数据完全隔离**：
  - `skill_library.py`（v1）：仅由训练种子 `[1, 4, 7, 8, 9]` 的成功轨迹离线蒸馏；
  - 消融验证集：`seeds [11, 12, 16, 18, 19]`；
  - ENPIRE 开发进化集：`dev seeds [1..20]`；
  - 全新盲测集：`test seeds [21, 22, 23, 24, 25]`。

---

## 2. 仓库文件清单（从环境探测到闭环自进化）

| 文件 | 角色与功能 |
| :--- | :--- |
| [01_inspect_env.py](01_inspect_env.py) | Step 1：探测 `PushT-v1` 观测结构、`pd_ee_delta_pos` 动作响应、桌面与安全升降高度 |
| [02_cap_gym.py](02_cap_gym.py) | Step 2：CaP-Gym 封装（垂直姿态锁、堵转早停、5 原语、`exec()` 沙盒、轨迹视频录制、特权/无特权开关） |
| [llm_client.py](llm_client.py) | 统一流式 LLM/VDM 客户端（支持 OpenAI `/v1/chat/completions` 与 Anthropic `/v1/messages`，含断连退避重连与 Token/Cache 统计） |
| [03_cap_agent.py](03_cap_agent.py) | **V1**：单轮裸提示基线 |
| [03_cap_agent_v2.py](03_cap_agent_v2.py) | **V2**：单轮 + 完整无策略边界约束与原语文档 |
| [03_cap_agent_v3.py](03_cap_agent_v3.py) | **V3**：单轮 + 初始画面 VDM 描述 |
| [03_cap_agent_v4.py](03_cap_agent_v4.py) | **V4**：多轮 REPL 反馈 + 前后视觉差分 VDM（CaP-Agent0 核心循环） |
| [03_cap_agent_v5.py](03_cap_agent_v5.py) | **V5**：严格无特权版多轮 + VDM 基线（移除任何 `overlap`/`success` 泄露，模型须自主决定 `FINISH`） |
| [05_compile_skills.py](05_compile_skills.py) | **CaP-X 自动技能编译器**：从训练种子成功轨迹蒸馏可复用 helper，并通过 AST + 沙盒校验（禁外部导入与特权关键字） |
| [skill_library.py](skill_library.py) | 由训练种子 `[1, 4, 7, 8, 9]` 自动蒸馏出的 6 个通用技能（v1） |
| [03_cap_agent_v6.py](03_cap_agent_v6.py) | **V6**：V5 + 自动技能库注入与函数签名文档暴露 |
| [03_cap_agent_v7.py](03_cap_agent_v7.py) | **V7**：V6 + 并行集成推理（Parallel Ensembled Reasoning，`K=3` 并发采样 + 聚合器） |
| [04_batch_eval.py](04_batch_eval.py) | 可断点续跑的多进程批量评测器，分离统计 Code/VDM Token、Cache 命中与单局耗时并生成 Markdown 报告 |
| [06_evolve_skills.py](06_evolve_skills.py) | **V8 单轮失败反思原型**：基于失败轨迹反思生成 [skill_library_v2.py](skill_library_v2.py)（含 `est_iou` 与多角度可达性回退） |
| [07_enpire_evolve.py](07_enpire_evolve.py) | **完整 ENPIRE 闭环进化器**（`EN -> PI -> R -> E` + 20 种子开发集 `Keep/Revert` 回归门禁，对齐真实子技能 Rollout 习惯），产出 [skill_library_enpire.py](skill_library_enpire.py) 与 [skill_library_enpire_grok.py](skill_library_enpire_grok.py) |
| [reports/](reports/) | 整理后的全套实验对比报告与 ENPIRE 进化台账 |

---

## 3. 环境安装与环境变量配置

### Python 环境
依赖 Python 3.11+（本项目使用 `maniskill` conda 环境）：
- `gymnasium`, `mani-skill`, `torch`, `numpy`, `scipy`, `imageio`, `imageio-ffmpeg`, `Pillow`, `requests`

> 若无头或主机休眠恢复后遇到 Vulkan/CUDA 初始化报错，可切回 CPU + `lavapipe` 软光栅渲染运行仿真：
> ```bash
> export CUDA_VISIBLE_DEVICES=""
> export VK_ICD_FILENAMES="/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"
> ```

### API 环境变量（通过环境变量注入，代码中不含任何 Key 或服务商硬编码地址）
```bash
export LLM_BASE_URL="https://your-openai-or-anthropic-compatible-endpoint/v1"
export LLM_API_KEY="your-code-model-api-key"
export CODE_MODEL="your-code-model"

# 可选：为视觉差分模块 VDM 单独配置多模态端点与模型
export VDM_BASE_URL="https://your-vlm-endpoint/v1"
export VDM_API_KEY="your-vlm-api-key"
export VDM_MODEL="your-vision-model"
```

---

## 4. 核心实验流程与主要结果

### A. 特权 CaP-Agent0 验证（V4，10 颗种子 `1..10`）
- 代码模型 `gemini-4-neon (medium)` + VDM `claude-haiku-5-5`：
- **10/10 (100.0%)** 全部一次通过，平均重合度 **`0.9395`**，平均 **`4.1` 轮**（中位数 `3.0` 轮）。

### B. 严格无特权跨模型与技能库 Rescue（未见种子 `3, 5, 6`）
- **V5（无技能库）`claude-haiku-5-5-thinking`**：**`0/3 (0.0%)`**，平均重合度 `0.5560`。
- **V6（注入蒸馏技能库 v1）同模型**：跃升至 **`2/3 (66.7%)`**，平均重合度 **`0.9160`**（`seed 5: 0.9806`，`seed 6: 0.9188`），代码输出 token 从 `41,931` 降至 **`7,717`（节省 5.4x）**。

### C. 受控消融实验 V5 -> V6 -> V7 -> V8（未见种子 `11, 12, 16, 18, 19`）
代码模型 `deepseek-reasoner` + 视觉眼 `claude-haiku-5-5`（详见 [reports/v5678_ablation.md](reports/v5678_ablation.md)）：

| 版本 | 配置 | 通过率 | 平均重合度 | 中位重合度 | 平均轮数 | 代码输出 Tokens | 单局平均耗时 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **V5** | 多轮 + VDM（无技能库） | `1/5 (20.0%)` | `0.4642` | `0.4085` | `9.6` | `383,547` | `616.9s` |
| **V6** | **V5 + 技能库 v1** | **`4/5 (80.0%)`** | `0.7782` | `0.9261` | `3.6` | **`46,846`** (`-8.2x`) | **`96.0s`** (`-6.4x`) |
| **V7** | **V6 + `K=3` 并行集成** | **`4/5 (80.0%)`** | **`0.9282`** | **`0.9479`** | **`3.0`** | `230,473` | `203.1s` |
| **V8-单轮重写** | V6 + 单次失败反思 `v2` | `3/5 (60.0%)` | `0.6875` | `0.9188` | `8.0` | `176,993` | `337.8s` |

- **发现**：V6 相比无技能基线 V5 提速 **6.4x**、省 **8.2x** token；V7 并行集成攻克了 V6 失败的 `seed 16`（`0.1467 -> 0.9479`），创下最高平均重合度 `0.9282`；单轮全文重写的 V8虽点对点救活了 `seed 11 (0.9503)` 与 `seed 16 (0.9261)`，却因重写丢掉过零刹车和微步控制而在 `seed 18/19` 出现退化。

### D. 完整 ENPIRE 闭环进化（`dev 1..20`）与零泄露盲测（`test 21..25`）
为解决单轮重写的退化问题，通过 [07_enpire_evolve.py](07_enpire_evolve.py) 在 20 颗开发种子上运行 5 轮严格 **Keep/Revert 门禁**（详见 [reports/enpire_unseen_21_25.md](reports/enpire_unseen_21_25.md)）：
- **开发集进化轨迹**：`iter0 (13/20, 65.0%, ov=0.8828)` -> 拦下并回滚 `iter1/2/4/5` 退化与语法错误，**仅保留 `iter3`（`15/20, 75.0%, ov=0.8902`，误判提前结束 `4 -> 0`）** -> [skill_library_enpire.py](skill_library_enpire.py)。
- **全新未见盲测（`seeds 21..25`）同场对比**：

| 组别 | 技能库 | 通过率 | 平均重合度 | 中位重合度 | 平均轮数 | 代码输出 Tokens | 总耗时 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **V6 Baseline** | [skill_library.py](skill_library.py) (`v1`) | **5/5 (100.0%)** | **`0.9450`** | **`0.9309`** | `5.8` | `45,079` | `831.0s` |
| **V8-ENPIRE** | [skill_library_enpire.py](skill_library_enpire.py) (`iter3`) | **3/5 (60.0%)** | `0.9140` | `0.9164` | **`3.8`** | **`35,276`** (`-21.7%`) | **`642.6s`** (`-22.7%`) |

- **工程启示**：ENPIRE 版在 `seed 21/22` 上取得更高精度与 **2.2x** 提速，但开发集仅直接 Rollout `align_block_to_goal()` 使得进化修补集中在其内部；当 `deepseek-reasoner` 在盲测 `seed 24/25` 中绕开顶层技能手动组合 `fine_align_block()` 时，因未触发修补而在 `dist=3~5mm` 提前 `FINISH`（`0.8485` / `0.8958`）。评测门禁需覆盖子技能直接调用场景，才能保证进化增益无死角传递。

### E. `grok-4.7` 全链路统一消融、子技能对齐 ENPIRE 与盲测（防作弊沙盒加固后）
在完成 `02_cap_gym.py` / `05_compile_skills.py` 防作弊沙盒加固与 `07_enpire_evolve.py` 子技能 Rollout 升级（第 2 轮起靠近目标直接调用 `fine_align_block()` 并以 `get_pose_error()["aligned"]` 早停）后，将 **Code Brain 与 VDM 全部切换为 `grok-4.7`** 重跑全套实验（详见 [reports/grok47_ablation_and_enpire.md](reports/grok47_ablation_and_enpire.md)）：

1. **受控消融 `V5 -> V6 -> V7`（未见种子 `11, 12, 16, 18, 19`，`10` 轮 × `200` 步，`error_count = 0`）**：

| 版本 | 配置 | 通过率 | 曾达标 (`ever`) | 平均重合度 | 中位重合度 | 平均轮数 | 代码输出 Tokens | 单局平均耗时 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **V5** | 多轮 + VDM（无技能库） | `0/5 (0.0%)` | `1/5 (20.0%)` | `0.5062` | `0.3491` | `10.0` | `653,039` | `2006.1s` |
| **V6** | **V5 + 技能库 `v1`** | **`3/5 (60.0%)`** | `3/5 (60.0%)` | `0.7176` | `0.9164` | **`6.4`** | **`136,410`** (`-4.8x`) | **`568.6s`** (`-3.5x`) |
| **V7** | **V6 + `K=3` 并行集成** | **`3/5 (60.0%)`** | **`4/5 (80.0%)`** | **`0.7663`** | **`0.9321`** | `7.0` | `776,576` | `1341.3s` |

2. **ENPIRE 闭环进化（`dev seeds 1..20`，纯 `grok-4.7` 隔离演化）**：
   - 台账：[reports/enpire_dev20_grok47_ledger.json](reports/enpire_dev20_grok47_ledger.json) -> [skill_library_enpire_grok.py](skill_library_enpire_grok.py)。
   - `iter0 (11/20, 55.0%, ov=0.8581, false_aligned=4)` -> 沙盒拦截 `iter1/iter2`（非代码文本 / `getattr` 越权） -> **`iter3 KEEP (12/20, ov=0.8599, false_aligned=1)`** -> **`iter4 KEEP (14/20, 70.0%, ov=0.8479, false_aligned=0)`** -> 回滚 `iter5 (7/20)`。
   - 代码 diff 验证改进直接落在 `get_pose_error()`（纯几何 `_tee_iou` + `residual_risk` 门控）和 `fine_align_block()`（短距微步 `1.5-3.5mm`、近距离旋转/平移模式与短退刀）内部。

3. **全新未见盲测（`seeds 21..25`）同场对比**：

| 组别 | 技能库 | 通过率 | 曾达标 (`ever`) | 平均重合度 | 中位重合度 | 平均轮数 | 代码输出 Tokens | 总耗时 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **V6 Baseline** | [skill_library.py](skill_library.py) (`v1`) | **`4/5 (80.0%)`** | `4/5 (80.0%)` | **`0.9154`** | **`0.9358`** | **`5.8`** | **`148,995`** | **`2766.9s`** |
| **V8-ENPIRE** | [skill_library_enpire_grok.py](skill_library_enpire_grok.py) (`iter4`) | `3/5 (60.0%)` | **`5/5 (100.0%)`** | `0.7787` | `0.9321` | `7.2` | `250,429` | `4006.3s` |

- **关键发现**：盲测全部 5 颗种子均实际触发了进化后的 `fine_align_block()` 与 `get_pose_error()`；`V8-ENPIRE` 攻克了 V6 `v1` 失败的 `seed 23`（`0.8194 -> 0.9345`），并在 `seed 25` 上仅用 **`2` 轮 / `67.7s` / `1,201` tokens** 完成收敛（相比 V6 `v1` 提速 **16.2x**、省 **52.9x** token）。`V8-ENPIRE` 在全部 5 颗盲测种子上均达到过达标重合度（`seed 21` 第 3 轮峰值 `0.9745`、`seed 22` 第 3 轮峰值 `0.9321`），但在红 T 完全遮挡灰 T 目标时 `grok-4.7(low)` VDM 误报“目标未见 / 重合度未达 0.90”，导致 Code Brain 未采信 `aligned=True` 并继续微推而推偏。

---

## 5. 代表性实验输出与可视化演示（`demos/` & `reports/metrics/`）

以下精选 9 组关键对比轨迹（含初始帧 `before.png`、终局帧 `after.png` 与完整 `.mp4` 录像），直观展示从特权基线、无特权裸跑、自动技能库、并行集成到 ENPIRE 闭环进化的能力演进：

| 对比维度 | 实验组 & Seed | 模型配置 (`Code / VDM`) | 终局指标 | 初始画面 (`before`) | 终局画面 (`after`) | 动态演示（在线播放） |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **特权基线完美对齐** | V4 Privileged `seed 3` | `gemini-4-neon (medium)` + `claude-haiku-5-5` | **PASS `1.0000`** | <img src="demos/v4_privileged_seed3_perfect/before.png" width="140"> | <img src="demos/v4_privileged_seed3_perfect/after.png" width="140"> | <img src="demos/v4_privileged_seed3_perfect/demo.gif" width="220"><br>[高清 MP4](demos/v4_privileged_seed3_perfect/episode.mp4) |
| **技能库加速比** | V5 无技能 `seed 11` | `deepseek-reasoner` + `claude-haiku-5-5` | FAIL `0.1527` (`8t`, `1066.6s`) | <img src="demos/ablation_seed11_v5_fail/before.png" width="140"> | <img src="demos/ablation_seed11_v5_fail/after.png" width="140"> | <img src="demos/ablation_seed11_v5_fail/demo.gif" width="220"><br>[高清 MP4](demos/ablation_seed11_v5_fail/episode.mp4) |
| **技能库加速比** | V6 技能库 v1 `seed 11` | `deepseek-reasoner` + `claude-haiku-5-5` | **PASS `0.9261`** (`2t`, `56.9s`) | <img src="demos/ablation_seed11_v6_pass/before.png" width="140"> | <img src="demos/ablation_seed11_v6_pass/after.png" width="140"> | <img src="demos/ablation_seed11_v6_pass/demo.gif" width="220"><br>[高清 MP4](demos/ablation_seed11_v6_pass/episode.mp4) |
| **难例攻克** | V6 技能库 v1 `seed 16` | `deepseek-reasoner` + `claude-haiku-5-5` | FAIL `0.1467`（远端极限卡位） | <img src="demos/ablation_seed16_v6_fail/before.png" width="140"> | <img src="demos/ablation_seed16_v6_fail/after.png" width="140"> | <img src="demos/ablation_seed16_v6_fail/demo.gif" width="220"><br>[高清 MP4](demos/ablation_seed16_v6_fail/episode.mp4) |
| **难例攻克** | V7 `K=3` 并行集成 `seed 16` | `deepseek-reasoner` + `claude-haiku-5-5` | **PASS `0.9479`** (`6t`) | <img src="demos/ablation_seed16_v7_ensemble_pass/before.png" width="140"> | <img src="demos/ablation_seed16_v7_ensemble_pass/after.png" width="140"> | <img src="demos/ablation_seed16_v7_ensemble_pass/demo.gif" width="220"><br>[高清 MP4](demos/ablation_seed16_v7_ensemble_pass/episode.mp4) |
| **难例攻克** | V8 失败反思 v2 `seed 16` | `deepseek-reasoner` + `claude-haiku-5-5` | **PASS `0.9261`**（单模攻克） | <img src="demos/ablation_seed16_v8_evolved_pass/before.png" width="140"> | <img src="demos/ablation_seed16_v8_evolved_pass/after.png" width="140"> | <img src="demos/ablation_seed16_v8_evolved_pass/demo.gif" width="220"><br>[高清 MP4](demos/ablation_seed16_v8_evolved_pass/episode.mp4) |
| **全新盲测高光** | V6 技能库 v1 `seed 24` | `deepseek-reasoner` + `claude-haiku-5-5` | **PASS `0.9879`** (`6t`) | <img src="demos/unseen_seed24_v6_0988/before.png" width="140"> | <img src="demos/unseen_seed24_v6_0988/after.png" width="140"> | <img src="demos/unseen_seed24_v6_0988/demo.gif" width="220"><br>[高清 MP4](demos/unseen_seed24_v6_0988/episode.mp4) |
| **全新盲测高光** | V8-ENPIRE `seed 21` | `deepseek-reasoner` + `claude-haiku-5-5` | **PASS `0.9539`** (`3t`, `107.9s`, **2.2x** 提速) | <img src="demos/unseen_seed21_v8_enpire_3turns/before.png" width="140"> | <img src="demos/unseen_seed21_v8_enpire_3turns/after.png" width="140"> | <img src="demos/unseen_seed21_v8_enpire_3turns/demo.gif" width="220"><br>[高清 MP4](demos/unseen_seed21_v8_enpire_3turns/episode.mp4) |
| **全新盲测高光** | V8-ENPIRE `seed 22` (`-171.7°`) | `deepseek-reasoner` + `claude-haiku-5-5` | **PASS `0.9552`** (`6t`) | <img src="demos/unseen_seed22_v8_enpire_172deg/before.png" width="140"> | <img src="demos/unseen_seed22_v8_enpire_172deg/after.png" width="140"> | <img src="demos/unseen_seed22_v8_enpire_172deg/demo.gif" width="220"><br>[高清 MP4](demos/unseen_seed22_v8_enpire_172deg/episode.mp4) |
| **`grok-4.7` 消融对比** | V5 无技能 `seed 12` | `grok-4.7` + `grok-4.7` | FAIL `0.3491` (`10t`, `2338.5s`) | <img src="demos/grok47_seed12_v5_fail/before.png" width="140"> | <img src="demos/grok47_seed12_v5_fail/after.png" width="140"> | <img src="demos/grok47_seed12_v5_fail/demo.gif" width="220"><br>[高清 MP4](demos/grok47_seed12_v5_fail/episode.mp4) |
| **`grok-4.7` 消融对比** | V6 技能库 v1 `seed 12` | `grok-4.7` + `grok-4.7` | **PASS `1.0000`** (`2t`, `71.6s`, **32.7x** 提速) | <img src="demos/grok47_seed12_v6_perfect/before.png" width="140"> | <img src="demos/grok47_seed12_v6_perfect/after.png" width="140"> | <img src="demos/grok47_seed12_v6_perfect/demo.gif" width="220"><br>[高清 MP4](demos/grok47_seed12_v6_perfect/episode.mp4) |
| **`grok-4.7` 集成** | V7 `K=3` 并行集成 `seed 11` | `grok-4.7` + `grok-4.7` | **PASS `0.9479`** (`9t`) | <img src="demos/grok47_seed11_v7_ensemble_pass/before.png" width="140"> | <img src="demos/grok47_seed11_v7_ensemble_pass/after.png" width="140"> | <img src="demos/grok47_seed11_v7_ensemble_pass/demo.gif" width="220"><br>[高清 MP4](demos/grok47_seed11_v7_ensemble_pass/episode.mp4) |
| **`grok-4.7` 盲测攻克** | V6 技能库 v1 `seed 23` | `grok-4.7` + `grok-4.7` | FAIL `0.8194`（T2 提前结束） | <img src="demos/grok47_unseen_seed23_v6_fail/before.png" width="140"> | <img src="demos/grok47_unseen_seed23_v6_fail/after.png" width="140"> | <img src="demos/grok47_unseen_seed23_v6_fail/demo.gif" width="220"><br>[高清 MP4](demos/grok47_unseen_seed23_v6_fail/episode.mp4) |
| **`grok-4.7` 盲测攻克** | V8-ENPIRE `seed 23` | `grok-4.7` + `grok-4.7` | **PASS `0.9345`** (`4t`) | <img src="demos/grok47_unseen_seed23_v8_enpire_pass/before.png" width="140"> | <img src="demos/grok47_unseen_seed23_v8_enpire_pass/after.png" width="140"> | <img src="demos/grok47_unseen_seed23_v8_enpire_pass/demo.gif" width="220"><br>[高清 MP4](demos/grok47_unseen_seed23_v8_enpire_pass/episode.mp4) |
| **`grok-4.7` 盲测速通** | V8-ENPIRE `seed 25` | `grok-4.7` + `grok-4.7` | **PASS `0.9442`** (`2t`, `67.7s`, **16.2x** 提速) | <img src="demos/grok47_unseen_seed25_v8_enpire_2turns/before.png" width="140"> | <img src="demos/grok47_unseen_seed25_v8_enpire_2turns/after.png" width="140"> | <img src="demos/grok47_unseen_seed25_v8_enpire_2turns/demo.gif" width="220"><br>[高清 MP4](demos/grok47_unseen_seed25_v8_enpire_2turns/episode.mp4) |

### 原始汇总指标数据（已脱敏，[reports/metrics/](reports/metrics/)）
- DeepSeek / Gemini：[v4_privileged_10seeds.json](reports/metrics/v4_privileged_10seeds.json) · [v5_no_skills_5seeds.json](reports/metrics/v5_no_skills_5seeds.json) · [v6_skills_v1_5seeds.json](reports/metrics/v6_skills_v1_5seeds.json) · [v7_ensemble_k3_5seeds.json](reports/metrics/v7_ensemble_k3_5seeds.json) · [v8_evolved_v2_5seeds.json](reports/metrics/v8_evolved_v2_5seeds.json) · [unseen_21_25_v6_v1.json](reports/metrics/unseen_21_25_v6_v1.json) · [unseen_21_25_v8_enpire.json](reports/metrics/unseen_21_25_v8_enpire.json)
- `grok-4.7` 全链路（Phase 1，`medium/low`）：[grok47_v5_no_skills_5seeds.json](reports/metrics/grok47_v5_no_skills_5seeds.json) · [grok47_v6_skills_v1_5seeds.json](reports/metrics/grok47_v6_skills_v1_5seeds.json) · [grok47_v7_ensemble_k3_5seeds.json](reports/metrics/grok47_v7_ensemble_k3_5seeds.json) · [grok47_unseen_21_25_v6_v1.json](reports/metrics/grok47_unseen_21_25_v6_v1.json) · [grok47_unseen_21_25_v8_enpire.json](reports/metrics/grok47_unseen_21_25_v8_enpire.json)
- **`grok-4.7` Phase 2 大规模 50-Seed 盲测（`Code=high / VDM=high`，`seeds 10..59`，`error_count = 0`）**：
  - 完整报告与 50-Seed 全量明细：[grok47_high_50seeds/report.md](grok47_high_50seeds/report.md)
  - 核心结论（严格未见 `seeds 10..59`，与 `v1` 训练集及 ENPIRE `dev 1..9` 零重叠）：
    - **V6 (`skill_library.py`)**：`34/50 (68.0%)`（`ever_succeeded 38/50 = 76.0%`，`mean_ov = 0.8379`，均耗时 `719.0s`/seed，中位 `398.7s`）
    - **V8-ENPIRE ([skill_library_enpire_grok_high_dev1_9.py](grok47_high_50seeds/skill_library_enpire_grok_high_dev1_9.py))**：**`35/50 (70.0%)`**（`ever_succeeded 40/50 = 80.0%`，`mean_ov = 0.8737` `+0.0358`，成功样本均轮数 `3.91` vs `4.38`，均耗时 `952.4s`/seed，中位 `477.8s`；15 例失败中有 7 例落在 `0.8958–0.8982` 极窄边界）
  - 脱敏指标与台账：[v6_50seeds.json](grok47_high_50seeds/metrics/v6_50seeds.json) · [v8_enpire_50seeds.json](grok47_high_50seeds/metrics/v8_enpire_50seeds.json) · [enpire_dev1_9_ledger.json](grok47_high_50seeds/enpire_dev1_9_ledger.json) · [代表案例 demos/](grok47_high_50seeds/demos/)

---

## 6. 常用运行命令

```bash
# 1. CaP-Gym 冒烟与碰撞检查
python 02_cap_gym.py

# 2. 单局运行 V6（无特权 + 技能库）
python 03_cap_agent_v6.py --seed 21 --skill-lib skill_library.py

# 3. 批量对比评测（如 V6 vs V7）
python 04_batch_eval.py --agent 03_cap_agent_v6.py --agent-args "--skill-lib skill_library.py" --seeds 21 22 23 24 25 --turns 10 --steps-per-turn 200 --workers 1

# 4. 离线技能编译 / 完整 ENPIRE 闭环进化（含自检）
python 05_compile_skills.py --self-check
python 07_enpire_evolve.py --self-check
python 07_enpire_evolve.py --iters 5 --dev-seeds $(seq 1 20) --out skill_library_enpire.py
```
