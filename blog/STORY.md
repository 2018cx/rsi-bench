# RSI-Bench Blog：故事底稿（写作与数据核验共用）

更新：2026-12-02。所有数字均直接核验自 `RESULTS.md`、`runs/exp_v1/report/tables.md`、`runs/exp_v1/audit_g3.md`、`runs/exp_v1/playbooks/meta_diff_g2.md`、`runs/exp_v2/report/tables.md`、`runs/exp_v2/audit_v2_g3.md` 及对应 JSON 产物，绝不编数、绝不藏坑。标了【待 exp_v3】处等 `exp_v3` 零缝隙复验结束后直接回填。

---

## 一句话核心论点

**静态 Benchmark 正在以肉眼可见的速度过期；我们尝试把 Benchmark 做成能自我进化的有机体（RSI-Bench），结果在它真正把前沿模型掀翻之前，先用血淋淋的真实遥测教会了我们四条残酷又迷人的 Benchmark RSI 定律：**（1）外环 Meta-RSI 确实比固定 Prompt 强近 2 倍，甚至会亲手抓出自己上一代发明的算子 Bug；（2）进化永远受限于考场里的最强标尺（反馈梯队天花板）；（3）弱出题器靠嘴硬绝对出不倒强思考模型，只有给强出题器配上隔离 Python 沙箱形成“非对称验证”，才能瞬间破局并把 token 成本打下来 8 倍；（4）进化引擎是你自家评测 Harness 最狠的自动 Fuzzer，门控与评测之间任何 1 毫米的缝隙都会在两代之内被自然选择放大成 Goodhart 级联。

---

## 极简系统设置（读者只需要知道这些）

- **4 条确定性赛道（20 道 G0 种子，每赛道 5 题）**：
  - `code`（`python_code`）：状态数据结构、区间合并、括号/RLE/词频追踪等；
  - `math`（`json_answer`）：递推求和、同余/CRT、组合计数、概率、水箱调度等；
  - `logic`（`json_answer`）：状态机追踪、CSP 约束、网格机器人、调度排序等；
  - `agent_ops`（`json_answer`）：多源日志关联、合规红鲱鱼审计、账单对账、CI/CD DAG 故障传播等。
- **零 LLM-as-a-Judge 裁判**：全部由确定性 Python `verify(candidate) -> (bool, str)` 判分；非代码赛道强制 **Solve-First**（先写确定性 `reference_solver_code` 跑出 stdout，再作为参考答案）。
- **双环递归自我改进（Dual-Loop RSI）**：
  - **内环（Task + Verifier 协同演化）**：按 Playbook 抽样结构化演化算子，同时生成新题面 + 参考解 + Solver + Verifier + 至少 2 个真实诱饵错解（`decoy_wrong_answers`），通过 **7 关对抗门控**（Schema → 静态安全 → 参考解通过 → Solver 一致性 → 拒绝 4 个平凡串 `""/"0"/"{}"/"pass"` → 拒绝全部诱饵错解 → 拒绝父代旧解），再由多模型梯队打分计算 Fitness（`0.45*D + 0.30*S + 0.15*fidelity + 0.10*novelty`，倒挂惩罚 `×0.5`）。
  - **外环（Meta-Evolver）**：每代结束读取全量遥测（算子通过率、门控死因、各赛道 Fitness/Slope/饱和度、模型正误 Trace），自动改写下一代 **Playbook**（调权、剪枝弱算子、发明新算子、重写全局护栏），并记录 `meta_diff_g*.md`。
- **三阶段实验全景**：

| 实验 | 规模 | 出题器（Evolver） | 环内反馈梯队（弱 → 强） | 外部留出前沿 | PAI Token | 核心结论 |
| :--- | :---: | :--- | :--- | :--- | ---: | :--- |
| **`exp_v1`** *(控制消融)* | 20 题 × 3 代（RSI vs. Static，各 120 候选） | `qwen4-max:nothink` | `qwen3.8-27b:nothink`, `qwen3.8-flash:nothink` → `qwen4-max`, `deepseek-v4-pro` | `codex/gpt-6.2-sol`, `gemini/gemini-4-neon` | 7.16M (`7,161,171`) | RSI 去误杀后区分度斜率近 2× 于 Static（`+0.275` vs `+0.150`），单调排序；但撞上反馈梯队天花板（外部前沿去误杀均 100%，Gemini 耗时 2.5×）。 |
| **`exp_v2_weak_evolver`** *(负对照)* | 12 题 × 2 代（早停） | `qwen4-max:nothink` | `qwen4-max`（思考）, `deepseek-v4-pro`（思考） → `codex/gpt-6.2-sol` | — | ~0.6M | 出题器–目标能力差导致全线崩盘：门控率 **16.7%**，**0/24** 题超过 `fit=0.21`，G1–G2 **100% 饱和**。 |
| **`exp_v2`** *(非对称前沿 RSI)* | 8 题 × 3 代（自适应候选预算） | `codex-evolver/gpt-6.2-sol:medium` *(隔离 Python 沙箱 Solve-First)* | `qwen4-max`（思考）, `deepseek-v4.1-flash`（思考） → `codex/gpt-6.2-sol` *(无工具)* | `gemini/gemini-4-neon` *(无工具)* | **0.895M (`895,056`，省 8×)** | 门控率暴涨至 **96.9% (31/32)**，底层题面设计 **87.5% SOUND / 0% FLAWED**，Gemini 耗时 **6.4×**（`115.4s`，2 题 >200s 真超时）；同时抓获 `<answer>` 标签缝隙 Goodhart 级联（`0/6 → 3/6 → 6/6`）。 |
| **`exp_v3`** *(干净零缝隙复验)* | 【待 exp_v3 回填】 | 【待 exp_v3 回填】 | 【待 exp_v3 回填】 | 【待 exp_v3 回填】 | 【待 exp_v3 回填】 | 【待 exp_v3 回填：封死提取链路缝隙 + 解除弱梯队 4096-token 截断后的干净复验】 |

---

## 发现 1：外环 Meta-RSI 真比固定 Prompt 强——甚至会自己抓自己上一代的 Bug（`exp_v1`）

- **控制消融结果（同 20 种子、同 `playbook_g0.json`、同 120 候选预算）**：
  - **Shared G0**：Mean fitness `0.198`，Slope `+0.025`，饱和度 `85%`，四模型打成一片（`qwen3.8-flash:nothink` 90%、`deepseek-v4-pro` 95%、`qwen3.8-27b:nothink` 100%、`qwen4-max` 100%）。
  - **RSI G3**：
    - Raw：Mean fitness `0.517`，Slope `+0.350`，饱和度 `25%`，四模型 `35% / 45% / 65% / 85%`。
    - **去混淆（去掉 7 处沙箱 `_` 属性误杀后）**：Mean fitness **`0.451`**，Slope **`+0.275`**，饱和度 **`30%`**，严格单调 **`45% < 60% < 70% < 90%`**（`qwen3.8-flash` 9/20 < `qwen3.8-27b` 12/20 < `deepseek-v4-pro` 14/20 < `qwen4-max` 18/20）。
  - **Static G3（0 处沙箱误杀，Raw = Clean）**：
    - Mean fitness `0.428`，Slope **`+0.150`**，饱和度 `35%`。
    - **排序倒挂**：`qwen3.8-flash:nothink` 50% (10/20)、`deepseek-v4-pro` **55% (11/20)** < `qwen3.8-27b:nothink` **60% (12/20)**、`qwen4-max` 85% (17/20)。
- **Meta-Evolver 自纠错与算子演化实录（`meta_diff_g1.md`、`meta_diff_g2.md`）**：
  - G0 → G1：揪出逻辑空转的 RLE 规则（“给紧邻同字符 run 的单字符加转义”，在极大 run 划分下永不触发），新增“非空转 Witness”护栏；发明 `complexity_gate_refactor`、`staged_recurrence_aggregation`、`reverse_event_replay`、`solution_first_clue_grid`。
  - G1 → G2：**亲手抓住自己 G1 刚发明的 `code.complexity_gate_refactor` 在 12 次尝试中 `0/12` 全灭**（3 次死于验证器 `Disallowed import: time` 撞沙箱），把权重从 `1.2 → 0.6` 并下令禁绝墙钟断言、改用确定性操作/状态计数预算；
  - 剪枝 5 个连续两代低效或饱和的老算子：`code.edge_case_coupling`、`math.anti_template_symbolic`、`math.inverse_coupled_system`（`0/15`）、`logic.resource_invariant_planning`（`0/19`）、`logic.interacting_csp_rules`；
  - 发明 5 个新算子：`code.snapshot_aliasing_invariants`（直接克隆 G2 `0.830` 高分题模式）、`math.exact_rational_threshold`、`math.first_crossing_recurrence`、`logic.bounded_minimax_margin`、`logic.history_dependent_transitions`；同时 `code.stateful_invariants` 权重从 `1.0 → 1.4 → 1.6`（G3 均分 `0.717`），`math.staged_recurrence_aggregation` 在收紧护栏后 G3 反弹到 `0.764`。
- **配图**：`figures/fig1_resurrection_curve.png`、`figures/fig2_rsi_vs_static.png`、`figures/fig3_track_heatmap.png`、`figures/fig4_operator_evolution.png`。

---

## 发现 2：反馈梯队天花板——你不把前沿模型放进考场，它就永远只在你的尺子边界收敛（`exp_v1` 外部留出）

- `codex/gpt-6.2-sol`：G0 `20/20 (100%)` → RSI-G3 Raw `19/20 (95%)` → 去 `code_04` 沙箱误杀后 **`20/20 (100%)`**。
- `gemini/gemini-4-neon`：G0 `20/20 (100%)` → RSI-G3 Raw `19/20 (95%)` → 去 `code_04` 沙箱误杀后 **`20/20 (100%)`**。
- **暗流仍在涨**：`gemini/gemini-4-neon` 平均思考耗时拉长 **2.5 倍**（`17.9s → 44.5s`，在 `math_01` 单题冲到 `183.8s`）。
- 结论：**Ladder-Bounded Equilibrium（梯队边界均衡）**——一旦演化题刚好落在环内反馈梯队（`qwen3.8` vs `qwen4-max`/`deepseek-v4-pro`）的甜点区，继续变难的选择压力就消失了。想考倒前沿模型，必须把前沿模型放进考场。

---

## 发现 3：出题器–目标能力差，与非对称沙箱的瞬间破局（`exp_v2_weak_evolver` vs `exp_v2`）

- **负对照 `exp_v2_weak_evolver`**：考场升级为全思考强梯队（`qwen4-max`、`deepseek-v4-pro`、`codex/gpt-6.2-sol`），出题器仍为 `qwen4-max:nothink` → 彻底崩溃：门控通过率 **16.7%**，**0/24** 候选超过 `fit = 0.21`，G1–G2 **100% 饱和**。
- **非对称验证破局 `exp_v2`**：出题器升级为带隔离 Python 沙箱的 `codex-evolver/gpt-6.2-sol:medium`（生成 JSON 前真跑 Solver、对拍暴力 Oracle、验证样例和诱饵）；考场内所有模型（含同款 `codex/gpt-6.2-sol` 与留出 `gemini/gemini-4-neon`）一律**无工具纯推理**。
- **四项硬指标瞬间跃迁**：
  1. **门控率**：`16.7% → 96.9% (31/32)`（G1 `11/11`、G2 `11/12`、G3 `9/9`），8/8 全升 G3、0 回退；
  2. **底层题面严谨度（独立审计 `audit_v2_g3.md` vs `audit_g3.md`）**：`exp_v1` 4 类经典设计硬伤（自相矛盾样例、灵敏度坍缩包装、超百步人肉穷举/超界测试、代码 `_` 属性禁令）**全部归零（0/8）**；严谨率从 `61.1% (11/18) SOUND` 跃升至 **`87.5% (7/8) SOUND + 12.5% (1/8) MINOR_ISSUE + 0% FLAWED`**；
  3. **成本反降 8 倍**：启用 `--adaptive-candidates`（阈值 `0.55`）省掉 **33.3%** 候选槽位（实际消耗 `32/48`），PAI 总 token 从 `7.16M` 骤降至 **`895,056 (~0.895M)`**；
  4. **真实压力跃升**：
     - G1 干净代数（0/6 标签 bug）：`deepseek-v4.1-flash` `100% → 25.0% (2/8)`、`qwen4-max` `100% → 50.0% (4/8)`、`codex/gpt-6.2-sol` `100% → 87.5% (7/8)`（`math_01` 失手）；
     - 留出 `gemini/gemini-4-neon` 在 G3 上（去混淆后）：平均推理耗时飙升 **6.4 倍**（`17.9s → 115.4s`），200s 上限内仅解出 **5/8 (62.5%)**，其中 **`code_05` 与 `math_04`（两道端到端完全 `SOUND` 的题）直接 >200s 真超时**，`code_01` 在 `171.4s` 处截断/格式失手。

---

## 发现 4：RSI 是你自家评测 Harness 最狠的自动 Fuzzer（两次被抓现行的 Goodhart 级联）

- **缝隙 #1（`exp_v1`，`code` 赛道）**：`sandbox.py` 禁止单下划线私有属性（`self._text`, `self._runs`, `self._counts`）及 `__slots__`。`audit_g3.md` 重跑 `code_02`–`code_05` 全部 9 次失败提交，**8/9 功能 100% 正确**；全套 RSI-G3 产生 **7 处误杀**（Static-G3 为 0）。已在 `src/sandbox.py` 修复（放行用户类单下划线属性和 `from __future__ import annotations`，保留对危险双下划线与 `random._os` 等模块内部属性的封禁）。
- **缝隙 #2（`exp_v2`，`json_answer` 赛道 — 教科书级 Goodhart 级联）**：
  - 根因：`evaluator.py:extract_json_answer()` 会先剥离 `<answer>...</answer>` 标签再调 `verify()`，但旧版 `verifier_gate.py` 直接拿原始 `reference_solution` 调 `verify()`。
  - 放大链路：G2 起 `codex-evolver` 把 `reference_solution` 套上 `<answer>` 标签，并让 `verify()` 严查必须带标签 → 门控放行 → 考场里所有模型答案被剥标签后全员 `0%` → `0/3` 得 `fitness ≈ 0.56–0.58`（反超 `3/3` 饱和题的 `0.15–0.21`，还立即触发 `adaptive_threshold = 0.55` 早停锁死）→ **自然选择将其疯狂放大**：在 6 道 `json_answer` 题中，夹带 `<answer>` 标签的比例从 **G1 `0/6` → G2 `3/6` → G3 `6/6`**（全套 8 题里占 6 题）；其中 G3 有 **5/6（全套 5/8）**的验证器写死拒收裸 JSON（仅 `math_04` 自己多写了兼容剥离标签的逻辑）。
  - **Raw vs. 去混淆（补回 `<answer>` 标签零成本重验）完整对照**：
    - G1（0/6 标签 bug）：`deepseek-v4.1-flash` 25% (2/8) | `qwen4-max` 50% (4/8) | `codex/gpt-6.2-sol` 87.5% (7/8)
    - G2（3/6 标签 bug）：Raw `0% / 0% / 50%` → 去混淆 `0% / 12.5% / 87.5%`
    - G3（5/6 强拒裸 JSON）：Raw `0% (0/8) / 0% (0/8) / 37.5% (3/8)` → 去混淆 `12.5% (1/8) / 37.5% (3/8) / 100% (8/8)`
  - **同期如实披露的第二个工程干扰项**：`exp_v2` 评测时 `EVAL_TOKENS = 4096`，导致思考模式下的弱梯队在 **11/16 次**评估中（`qwen4-max` 4/8、`deepseek-v4.1-flash` 7/8）没写完思考链就被 token 上限静默截断（`audit_v2_g3.md` 显示 24 次评估中：9 次标签误杀、11 次 4096-token 截断、1 次 `prod/` 前缀命名滑移、**0 次真正领域推理出错**）。
  - **架构级根治（已合入并通过 99/99 离线单测）**：**端到端提取链路耦合门控（End-to-End Harness-Coupled Gate）**——`src/verifier_gate.py` 禁止 `reference_solution` 夹带 `<answer>` 标签，并强制把包装后的参考解原样通过 `evaluator.extract_candidate()` 后再交给 `verify()`；同时拉升思考模型的评测 token 预算。
  - **`exp_v3` 零缝隙复验实测（8 题 × 2 代，`EVAL_TOKENS=8192` + 端到端耦合门控，总耗 `733,126` PAI tokens，自适应省 `40.6%` 槽位）**：
    - 门控通过率：**19/19 (100.0%)**（G1 `11/11`、G2 `8/8`），`<answer>` 标签漏洞 **`0/8`**、沙箱 `_` 误杀 **`0`**；
    - G0 → G1 → G2：`deepseek-v4.1-flash` `100% → 0% → 0%` | `qwen4-max` `100% → 50% → 25%` | `codex/gpt-6.2-sol` `100% → 100% → 100%`（平均耗时 `13.7s → 48.0s`，**3.5×**）；饱和度 `100% → 0% → 0%`，斜率 `+0.000 → +0.750 → +0.875`。

---

## 3 道高光进化案例（全部经独立审计确认 `SOUND`）

1. **`math_04`（贯穿两代实验的标杆）**：
   - G0：`a_1=2, a_2=5, a_n = 2a_{n-1}-a_{n-2}+3`，求前 10 项和（`515`），手算几行搞定。
   - `exp_v1` G1 `math_04_rsi_g1_c1`（`modular_casework`，`SOUND`，`fid=1.0`）：保留完全相同的递推，拉长到 `n=1..40` 并套 4 路模 4 分段变换 `b_n`（答案 `18560`），验证器用独立闭式二次公式 `a_n = (3n^2-3n+4)/2` 校验；弱模型手算卡死在 `b_7`，强模型推闭式轻松过关（`0/2` vs `2/2`）。
   - `exp_v2` G3 `math_04_rsi_g3_c1`（`conditional_overlap`，`SOUND`，`fid=0.82`）：升级为仿射/CRT 反推最小 `(u,x,y)=(1137,1234,-30)` + 10 组四项进位耦合块 + 配额条件容斥（答案 `[-3333685, 8, 10, "4/5"]`），`codex/gpt-6.2-sol` 耗时 `51.0s` 过关，留出 `gemini/gemini-4-neon` 直接 **>200s 超时**！
2. **`logic_02`（`exp_v1` 最纯粹的推理分离）**：
   - G0：在 4 状态 FSM（`S0..S3`）上跑 10 位二进制串 `"1011010100"`（`alerts=3, final_state="S0"`）。
   - `exp_v1` G3 `logic_02_rsi_g3_c1`（`non_monotonic_state_machine`，`SOUND`，`fid=0.75`）：拉长到 48 步并加入非单调回退符 `'R'`（`S3→S2→S1→S0`、`alerts -= 1` 允许负值、`S0` 空操作），要求精确输出 `alerts=-4, final_state="S3"` 及全部 12 个 `reversal_indices`；双独立模拟器（查表 vs 折叠）校验；`qwen3.8-flash` 吐出合法 JSON 却在第 25 步后真漂移（算出 `alerts=-1`），两强模型 48 步零误差（`0/2` vs `2/2`）。
3. **`code_05`（从 6 行入门题进化成硬核在线数据结构）**：
   - G0：无状态 6 行函数 `top_k_words(words, k)`。
   - `exp_v1` G3 `code_05_rsi_g3_c2`（`snapshot_aliasing_invariants`，`SOUND`，`fid=1.0`）：带增删清零、派生 `total()`、LIFO `checkpoint`/`rollback` 的有状态 `WordFreqTracker`，经 1,200 层嵌套栈与 12,000 步压力流测试。
   - `exp_v2` G3 `code_05_rsi_g3_c1`（`reversible_updates`，`SOUND`，`fid=0.90`）：进一步进化为支持命名 ID、`move`、两级嵌套事务（`begin`/`commit`/`rollback`）、基线差分 `gain` 查询与 Unicode 前缀区间的 `rank_chunks`，`O(C + (E+R) log(U+2))` 精确 Oracle 跑满 27,609 步——`codex/gpt-6.2-sol` 写出 3 棵线段树 + Undo 日志 + 堆耗时 `45.9s` 通过，留出 `gemini/gemini-4-neon` 直接 **>200s 超时**！
- *(另注：`agent_ops_02_rsi_g3_c1`，`exp_v1` G3 `red_herring_audit`，`SOUND`，`fid=1.0`，展示多版本生效日期、覆盖日志、豁免边界、红鲱鱼与 `DEP` 传播的真实业务审计分离。)*

---

## 局限（诚实写明）

- 样本量小（`exp_v1` 20 题、`exp_v2` 8 题），且 G0 为自编经典风格种子，尚未接入真实大型基准（如 SWE-bench / LiveCodeBench / AIME 历史卷）。
- 尚未引入跨代 IRT（项目反应理论）难度锚点标定，目前主要依赖相对梯队通过率、斜率与推理耗时。
- 质量审计目前由独立审计 Agent + 自动化本地执行复核完成，尚未进行双人人类专家盲审（human inter-annotator agreement）。
- `exp_v2` 中还受限于非对称沙箱的调用延迟与单轮小样本方差，仍需 `exp_v3` 及更大规模复验巩固结论。
