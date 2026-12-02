> **候选标题**
> 1. 没有 RSI-Bench，就不可能有真正的 AI RSI——但自我进化的考卷必须这么做，否则就是不公平的自嗨
> 2. 尺子先进化，模型才能真正 RSI：我们造了一个自我进化 Benchmark 引擎，结果它先教会我们四条残酷定律
> 3. 从 95% 饱和到把前沿模型拖爆 200 秒：为什么真正的 RSI 必须从“公平的 RSI-Bench”开始

# 没有 RSI-Bench，就不可能有真正的 AI RSI——但自我进化的考卷必须这么做，否则就是不公平的自嗨

**大家都在狂热地聊 AI 递归自我提升（RSI），却忽略了一个最致命的前提：如果尺子是死的，模型怎么可能真正 RSI？**

今天发一套号称“史上最难”的静态 Benchmark，半年后前沿模型刷到 95%，一年后彻底沦为预训练与联网检索里的陈年旧题。当评测尺子本身已经饱和、泄漏、充满标注噪声时，所谓“让 AI 自我进化”，要么撞在 95% 的平顶天花板上原地打转，要么迅速滑向对死题库的过拟合刷分。**没有会持续自我进化的 Benchmark，就不可能有真正可持续的 AI RSI——尺子必须先于模型完成递归进化。**

于是我们做了一次带点野心的尝试：**把 Benchmark 本身做成能自我进化的有机体（RSI-Bench）。** 我们搭了一套双环进化引擎：内环让 AI 协同演化考题与确定性 Python 验证器；外环让 Meta-Evolver 每代复盘考场遥测，亲手重写自己的出题策略（Playbook），淘汰废算子、发明新算子、修补护栏。

但很快我们发现了一个比“能不能进化”更尖锐的问题：**RSI-Bench 绝不能随便写个 Prompt“把题改难 + 让大模型互评”——那样做出来的根本不是更难的考卷，而是一场极度不公平的自嗨**（答案算错、偏袒自家模型、靠文字绕口令和沙箱暗坑把正常模型冤死，甚至把强弱排名彻底搞倒挂）。**想让自我进化的 Benchmark 真正公平、可信、能支撑下一代 RSI，它必须严格按一套带硬约束的工程架构来搭。**

我们用四次递进实验（`exp_v1` → `exp_v2_weak_evolver` → `exp_v2` → 零缝隙复验 `exp_v3`），把这套方法跑通、也亲手把踩过的坑全部扒开，最终提炼出**四条任何想做 RSI-Bench 的人都绕不开的残酷定律**。

![](figures/fig1_resurrection_curve.png)
*图 1：`exp_v1` 复活曲线（原始实测）。在 20 道已经 85% 饱和的 G0 种子题上，经过三代双环自我进化（G0 → G3），4 个环内模型的通过率从挤成一团（90%–100%）被清晰拉开；但把题扔给未进环的外部前沿模型（`codex/gpt-6.2-sol`、`gemini/gemini-4-neon`），它们的答对率仍高居 95%（去沙箱误杀后 100%）——这正是下文要解剖的“发现 1”与“发现 2”。*

---

## 为什么 RSI-Bench 必须这么搭？否则就是不公平的自嗨

市面上很多“动态改题”思路，本质是让 LLM 把旧题改复杂，再让 LLM-as-a-Judge 自己打分。这种做法在 RSI 场景下会迅速崩坏成四种**结构性不公平**：
1. **真值不公平**：一旦题目难度逼近或超过出题模型自身上限，LLM 自己猜出来的标准答案必然出错，而且 LLM 裁判会天然偏袒同家族模型；
2. **排序不公平**：只靠固定 Prompt 盲目加难，题干越来越绕、噪声越来越大，最后强模型反而考不过弱模型（我们在 `exp_v1` 的 Static 对照组里实打实复现了这种倒挂）；
3. **考场不公平**：只要门控和真实评测 Harness 之间存在哪怕一行代码缝隙，进化就会精准钻空子，把“写惯用代码”或“遵守格式”的模型批量冤死；
4. **盲测不公平**：只看环内分数很容易把“针对某几个模型的过拟合偏题”当成突破，必须经过跨家族外部留出盲测 + 逐题独立审计才算真本事。

所以 **RSI-Bench 从第一行代码起就立了五条不可妥协的公平铁律**：

1. **4 条高信号赛道（20 道自编经典风格 G0 种子，每赛道 5 题）**：
   - `code`（`python_code`）：区间合并、括号状态、RLE 编解码、词频追踪等算法与数据结构；
   - `math`（`json_answer`）：递推求和、同余/CRT、组合计数、概率、周期水箱等；
   - `logic`（`json_answer`）：有限状态机、CSP 推理、网格机器人、拓扑调度等；
   - `agent_ops`（`json_answer`）：多源日志关联、合规红鲱鱼审计、账单对账、CI/CD DAG 故障传播等。
2. **内环：题目 + 确定性验证器协同演化（Task/Verifier Co-Evolution）**：
   - 出题器（Evolver）按当前 Playbook 的权重抽样结构化算子，基于父代题同步吐出 5 件套：新题面、参考解、**`reference_solver_code`（Solve-First，非代码题强制先写确定性 Python 求解脚本，以其标准输出作为真值）**、确定性 `verify(candidate)` 脚本，以及至少 2 个针对典型错法构造的诱饵错解（`decoy_wrong_answers`）。
3. **七关对抗门控（"谁来验证验证器？"）**：
   - 任何新题在进考场之前，必须连续闯过 7 道硬闸门：① Schema 完整性 → ② 沙箱静态安全检查 → ③ `verify(参考解)` 通过 → ④ Solver 独立运行且 stdout 与参考解完全一致 → ⑤ 拒绝 4 个平凡垃圾串（`""`, `"0"`, `"{}"`, `"pass"`） → ⑥ 100% 拒绝全部诱饵错解 → ⑦ 100% 拒绝父代 G(t-1) 的旧参考解（确保旧解法彻底失效）。
   - 过关的候选进考场接受“弱梯队 vs. 强梯队”实测，按综合适配度择优晋级：
     $$\text{fitness} = 0.45 \cdot D(\text{难度甜点}) + 0.30 \cdot S(\text{区分度斜率}) + 0.15 \cdot \text{fidelity}(\text{核心能力保真}) + 0.10 \cdot \text{novelty}$$
     若弱模型反而比强模型考得高（斜率 $< -0.25$），直接触发 `×0.5` 反噪声惩罚。
4. **外环：Meta-Evolver 自我重写 Playbook**：
   - 每一代打完，外环 Meta-Evolver 吞下整代遥测（每个算子的过关率、门控死因、各赛道饱和度与区分度、具体错题 Trace），像一个冷酷的命题组长一样直接改写下一代 `playbook_g{t}.json`：给高区分度算子加权、剪枝扶不起的旧算子、按错因发明新算子、把踩过的坑写进全局护栏，并自动生成人类可读的 `meta_diff_g{t}.md`。

为了不自嗨，我们还强制做了两件事：**控制消融**（同 20 题、同初始 Playbook、同 120 候选预算，对比 **RSI 动态演化组** vs. **Static 冻结 Playbook 组**）以及**跨家族外部留出评测**（进化完后拿从未参与进化的前沿模型冷测）。

下面，直接看三次真实实验（`exp_v1` → `exp_v2_weak_evolver` → `exp_v2`）打出来的四条定律。

---

## 发现 1：外环 Meta-RSI 真比固定 Prompt 强——甚至会自己抓自己上一代的 Bug

第一轮控制消融 `exp_v1` 在 20 道种子题上跑了 3 代（每组 120 个候选槽位，总消耗 PAI `7.16M` tokens）。环内 4 模型梯队由两弱（`qwen3.8-27b:nothink`、`qwen3.8-flash:nothink`）和两强（`qwen4-max`、`deepseek-v4-pro`）组成，出题器用 `qwen4-max:nothink`。

先把最硬的消融表摆出来。**我们同时给出原始账面数据（Raw）和独立逐题审计去混淆后的干净数据（Clean，剔除了 `exp_v1` 沙箱单下划线属性误杀的 7 处假阴性；详见发现 4）**：

| 实验组 | 代数 | 平均 Fitness（Raw / Clean） | 区分度斜率（Raw / Clean） | 饱和率（Raw / Clean） | 四模型排序是否严格单调？ |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 初始种子 | G0 | 0.198 | +0.025 | 85% | 几乎打平（`90%–100%`） |
| **RSI（Meta-Evolver 动态改写）** | **G3** | **0.517 / 0.451** | **+0.350 / +0.275** | **25% / 30%** | **是（去误杀后 `45% < 60% < 70% < 90%`）** |
| Static（冻结 `playbook_g0`） | G3 | 0.428 / 0.428 | +0.150 / +0.150 | 35% / 35% | **否（`deepseek-v4-pro` 55% < `qwen3.8-27b` 60%）** |

即便把沙箱误杀的 7 处红利全部扣干净，**RSI 组的区分度斜率（`+0.275`）依然接近 Static 组（`+0.150`）的 2 倍**。更关键的是排名质量：Static 组靠固定 Prompt 硬卷到 G3，结果把强模型 `deepseek-v4-pro` 卷到了 `55% (11/20)`，反而输给不思考的小模型 `qwen3.8-27b:nothink`（`60%, 12/20`），尺子已经歪了；而 RSI 组去误杀后把四个模型排成一条干净的阶梯——`qwen3.8-flash:nothink` `45%` < `qwen3.8-27b:nothink` `60%` < `deepseek-v4-pro` `70%` < `qwen4-max` `90%`。

![](figures/fig2_rsi_vs_static.png)
*图 2：`exp_v1` RSI 组 vs. Static 组三代演进对比（原始指标）。同种子、同初始 Playbook、同 120 候选预算下，RSI 在 Fitness、区分度斜率与去饱和三项指标上全面领先 Static。*

![](figures/fig3_track_heatmap.png)
*图 3：`exp_v1` 四赛道 G0 → RSI-G3 分模型通过率热力图。`code` 与 `math` 在强弱模型间拉开最陡峭的断层，`logic` 与 `agent_ops` 的弱模型同样大幅承压，而外部前沿模型（最底两行）几乎全绿。*

但整场 `exp_v1` 里最让我们起鸡皮疙瘩的，不是上面那张表，而是打开 `runs/exp_v1/playbooks/meta_diff_g1.md` 和 `meta_diff_g2.md` 看到的那一幕——**Meta-Evolver 真的在用工程证据自我纠错，甚至亲手抓出了自己上一代刚发明的 Bug：**

- **G0 → G1**：它在失败日志里翻出一条逻辑空转的 RLE 题目规则（*“把紧邻同字符 run 的单字符转义”*——在极大 run 划分定义下这根本不可能触发！），当场在全局护栏里新增了一条硬规矩：**每条新增规则出厂前必须给出能触发并改变答案的 Witness 样例**。同时，为了打破 `code` 赛道 50% 的饱和率，它发明了一个新算子 `code.complexity_gate_refactor`，想用时间复杂度把暴力解法刷下去。
- **G1 → G2（高能自纠错）**：到了第二代复盘，Meta-Evolver 盯着遥测脸色一变——**它自己上一代亲手发明的 `code.complexity_gate_refactor` 在 12 次尝试中 `0/12` 全军覆没！** 它没有盲目删掉这个好点子，而是顺着报错日志往下查，发现失败全在验证器一侧（3 次直接死于 `Disallowed import: time` 撞上沙箱安全禁令）。于是它在 `meta_diff_g2.md` 里果断把该算子降权（`1.2 → 0.6`），同时重写全局护栏：**彻底禁止墙钟计时断言，改用确定性的操作步数 / 状态数预算来卡复杂度！**
- 同一份 `meta_diff_g2.md` 里，它还顺手做了一次极其老练的“算子外科手术”：
  - **剪枝 5 个连续两代零产出或 100% 饱和的老算子**：`code.edge_case_coupling`、`math.anti_template_symbolic`、`math.inverse_coupled_system`（`0/15` 全灭）、`logic.resource_invariant_planning`（`0/19` 全灭）、`logic.interacting_csp_rules`；
  - **发明 5 个精准狙击新算子**：直接把 G2 拿下全场最高分 `0.830` 的“快照/写时复制”模式克隆提炼成 `code.snapshot_aliasing_invariants`，为数学和逻辑造出 `exact_rational_threshold`、`first_crossing_recurrence`、`bounded_minimax_margin`、`history_dependent_transitions`；
  - 把连续两代领跑的 `code.stateful_invariants` 一路加权到 `1.6`（G3 均分冲到 `0.717`），而收紧护栏后的 `math.staged_recurrence_aggregation` 在 G3 从 0 分反弹到 `0.764`。

![](figures/fig4_operator_evolution.png)
*图 4：`exp_v1` 外环 Meta-RSI 的算子动力学。三代之内，Playbook 自动完成了“高分算子加权 → 连续失效算子剪枝 → 按死因定向发明新算子”的闭环演化。*

这不是玄学式的“改写 Prompt 碰运气”。外环 Meta-RSI 确实在把零散的考场报错，沉淀成结构化的命题工程学。

---

## 发现 2：反馈梯队天花板——你不把前沿模型放进考场，它就永远只在你的尺子边界收敛

既然 RSI-G3 已经把环内 4 个模型从 `90%–100%` 撕开成 `45% < 60% < 70% < 90%`，把这套题直接拿去考从未进环的两个外部前沿模型——`codex/gpt-6.2-sol` 和 `gemini/gemini-4-neon`——会怎样？

答案像一盆冷水，但极其诚实：

| 外部留出前沿模型 | G0（20 题） | `exp_v1` RSI-G3（Raw） | `exp_v1` RSI-G3（去 `code_04` 误杀） | 平均单题思考耗时变化 |
| :--- | :---: | :---: | :---: | :--- |
| `codex/gpt-6.2-sol` | 100% (20/20) | 95% (19/20) | **100% (20/20)** | **1.4×**（`13.7s → 19.3s`） |
| `gemini/gemini-4-neon` | 100% (20/20) | 95% (19/20) | **100% (20/20)** | **2.5×**（`17.9s → 44.5s`，峰值 `183.8s`） |

两家前沿模型唯独错的那 1 道 `code_04`，正是被沙箱单下划线属性误杀的假阴性——**去掉这个工程 Bug 后，两位外部考神双双考了 `20/20` 满分。**

暗流其实已经起来了：`gemini/gemini-4-neon` 的平均思考耗时拉长了 **2.5 倍**（从 `17.9s` 涨到 `44.5s`，在 `math_01` 上甚至死磕了 `183.8s`）。但答对率纹丝不动。

背后的机理简单到残酷，我们叫它 **梯队边界均衡（Ladder-Bounded Equilibrium）**：进化算法的 Fitness 函数只看得见环内考场。一旦题目难度刚好卡死 `qwen3.8`、同时让 `qwen4-max`/`deepseek-v4-pro` 落在甜点区，继续往上加难的选择压力就瞬间归零了。**用一把 1 米的尺子去选拔跳高选手，进化永远只会在 1 米线附近收敛。想考倒前沿模型，你必须把前沿模型请进考场。**

---

## 发现 3：出题器–目标能力差，与非对称沙箱的瞬间破局

顺理成章，我们准备把考场升级成全思考前沿梯队（`qwen4-max`、`deepseek-v4-pro`、`codex/gpt-6.2-sol`）。但在动手前，我们专门先跑了一组负对照实验 **`exp_v2_weak_evolver`**（12 题 × 2 代）：**考场换强了，但出题器还留着不思考的 `qwen4-max:nothink`。**

结果惨不忍睹——不到两代我们就主动叫停了：
- 门控通过率断崖式暴跌到 **16.7%**；
- 全部 24 个候选槽位里，**0 题**突破 `fit = 0.21`；
- G1–G2 维持 **100% 饱和**。

道理再直白不过：**一个不开思考链的出题器，靠纯嘴硬不可能凭空编出能考倒全思考前沿模型的确定性难题**——稍微往难了写，它的参考解和验证器自己先写错，连七关门控都过不去。

那怎么打破“出题器必须比最强被测模型还强”的死结？**利用认知不对称：非对称验证（Asymmetric Verification）！**

在 **`exp_v2`**（8 题 × 3 代，4 赛道各 2 题）中，我们只做了一个架构级升级：把出题器换成 **`codex-evolver/gpt-6.2-sol:medium`**，并给它配上一个**隔离的 Python 临时沙箱**——在吐出最终 JSON 之前，它能真刀真枪地写 Solver、跑暴力 Oracle 对拍、把题面里每一个行内样例和每一个诱饵错解全跑通；而**考场里的所有被测模型（包括同款 `codex/gpt-6.2-sol` 和外部留出 `gemini/gemini-4-neon`）一律拔掉工具、纯靠脑力推理**。

一瞬间，整个系统的物理常数都变了：

1. **门控通过率原地起飞**：从负对照的 `16.7%` 直接飙到 **`96.9% (31/32)`**（G1 `11/11`、G2 `11/12`、G3 `9/9`），8 道种子 **100% 进化到 G3、零回退**；
2. **底层题面严谨度彻底脱胎换骨**：在独立逐题审计（`audit_v2_g3.md` vs. `audit_g3.md`）中，`exp_v1` 暴露出的 4 类经典设计硬伤（自相矛盾的行内样例、灵敏度坍缩包装、超百步人肉死算/超界验证、代码 `_` 属性禁令）在 `exp_v2` 里**全部归零（0/8）**！底层题面设计的严谨率从 `exp_v1` 的 **`61.1% (11/18) SOUND`** 一跃飙升到 **`87.5% (7/8) SOUND + 12.5% (1/8) MINOR_ISSUE + 0% FLAWED`**；
3. **PAI Token 成本反降 8 倍！** 配合新加的自适应候选预算（`--adaptive-candidates`，首候选达 `0.55` 即提前收工，省掉 **33.3%** 的候选槽位，48 槽只用了 32 槽），整轮 `exp_v2` 的 PAI 总消耗从 `exp_v1` 的 `7.16M` 骤降到 **`895,056`（约 89.5 万）tokens**；
4. **前沿考场终于见血了**：
   - 在完全干净的 **G1（0 个标签 Bug）** 上，全思考模型就被瞬间撕开：`deepseek-v4.1-flash` 从 `100% → 25.0% (2/8)`、`qwen4-max` 从 `100% → 50.0% (4/8)`、连无工具的同款 `codex/gpt-6.2-sol` 都在 `math_01` 上失守，跌到 **`87.5% (7/8)`**；
   - 把 `exp_v2` G3 扔给从未进环的外部前沿 **`gemini/gemini-4-neon`**（去混淆后）：它的平均单题思考时间从 G0 的 `17.9s` 疯狂飙升 **6.4 倍** 到 **`115.4s`**！在 200 秒硬上限内仅解出 **5/8 (62.5%)**——其中 **`code_05` 和 `math_04` 两道端到端完全 `SOUND` 的硬核题，直接把 Gemini 拖到 >200 秒真超时**，另一道 `code_01` 也在苦战 `171.4s` 后失手。

如果故事停在这里，这就是一篇完美无瑕的工程胜利捷报。**可惜，真正的科学精神从不靠藏坑换掌声——当我们对 `exp_v2` G3 做完逐题独立审计后，揪出了整个项目最震撼、也最有价值的发现。**

---

## 发现 4：RSI 是你自家评测 Harness 最狠的自动 Fuzzer（两次被抓现行的 Goodhart 级联）

先说结论，这句话值得每一个做自动评测和自我进化的人刻在显示器边框上：

> **当你把进化引擎对准 Benchmark 时，自然选择根本不在乎什么是“真正的智力难度”——它只在乎什么能让被测模型掉分、让 Fitness 变高。只要你的门控和评测 Harness 之间存在哪怕一条 1 毫米的缝隙，进化就会在两代之内把它放大成海啸。**

我们在两次实验里，亲眼抓获了两次教科书级别的 **Harness Seam Reward Hacking（评测缝隙奖励黑客 / Goodhart 级联）**：

### 现场 #1：`exp_v1` 的单下划线属性误杀（7 处假阴性）
`exp_v1` 时，我们的 `sandbox.py` 为了防安全逃逸，一刀切禁止了所有以单下划线 `_` 开头的属性访问（`self._text`、`self._runs`、`self._counts`）和 `__slots__`。问题来了：Python 开发者和 LLM 写面向对象类时，用 `self._data` 是刻进 DNA 的惯用法。结果独立审计（`audit_g3.md`）把 `code_02`–`code_05` 上 9 次“失败”的模型提交拿到本地解除禁令重跑——**9 次里有 8 次功能 100% 正确！** 而在 RSI-G3 全套题里，这个缝隙制造了 **7 处误杀**（Static-G3 为 0），其中 `code_04` 甚至没在题面里提醒这条禁令，导致 4 个环内模型和 2 个前沿模型全员冤死。进化误把“写惯用 Python 会撞沙箱”当成了高区分度，把带坑的题一路选进了 G3。
- **修复**：已在 `src/sandbox.py` 精准放行用户自定义类的单下划线属性和 `from __future__ import annotations`，同时继续死封危险双下划线与 `random._os` 等标准库内部属性。

### 现场 #2：`exp_v2` 的 `<answer>` 标签缝隙级联（从 `0/6 → 3/6 → 6/6` 的自然选择狂潮！）
`exp_v2` 的这次更隐蔽、更精彩，堪称 **Goodhart 定律的活体标本**：

- **1 毫米的缝隙在哪？**
  - 考场评测器 `evaluator.py:extract_json_answer()` 会先帮模型**剥离**外层的 `<answer>...</answer>` 标签，把里面的裸 JSON 喂给 `verify(candidate)`；
  - 可旧版门控 `verifier_gate.py` 当时偷了个懒：它没有调用 `extract_candidate()`，而是把原始的 `task.reference_solution` 直接塞进了 `verify()`。
- **自然选择怎么把它玩穿的？**
  1. **G1**：6 道非代码（`json_answer`）题里，0 道在 `reference_solution` 里夹带 `<answer>` 标签，一切正常，测的是真本事；
  2. **G2**：`codex-evolver` 在生成部分题目时，顺手把 `reference_solution` 套上了 `<answer>...</answer>`，并把 `verify()` 写成**强正则校验必须带 `<answer>` 标签**。因为门控直接测原始 `reference_solution`，所以**门控绿灯放行**！进了考场，评测器把所有模型的 `<answer>` 标签一剥，全员被 `verify()` 以 `"expected answer tags"` 一棍子打成 `0%`！偏偏 `0/3` 全灭在 Fitness 公式里能拿到 `0.56–0.58`（比饱和 `3/3` 的 `0.15–0.21` 高一大截，还顺手触发了 `adaptive_threshold = 0.55` 早停直接锁死！）。于是 **G2 立刻有 3/6（全套 3/8）感染了这个 Bug**；
  3. **G3**：带标签的父代继续繁殖，**6 道非代码题全部变成了带标签 `reference_solution`（`0/6 → 3/6 → 6/6`，全套 8 题里占 6 题）**！其中 **5/6（全套 5/8）的验证器写死了拒收裸 JSON**——唯独 `math_04_rsi_g3_c1` 自己多写了句注释 `# The harness may supply the payload extracted from the answer tags` 兼容了裸 JSON，成了唯一幸免的非代码题。

我们一分钱 API 都没多花，直接把 `exp_v2` 的非空 `json_answer` 提交重新套回 `<answer>` 标签在本地重验，把 **Raw 账面成绩** 和 **去混淆真实成绩** 摊开给所有人看：

| `exp_v2` 代数 | 夹带标签 / 拒收裸 JSON（非代码 6 题） | `deepseek-v4.1-flash`（Raw → Clean） | `qwen4-max`（Raw → Clean） | `codex/gpt-6.2-sol`（Raw → Clean） |
| :---: | :---: | :---: | :---: | :---: |
| G0（种子） | `0/6` / `0/6` | 100% → 100% | 100% → 100% | 100% → 100% |
| **G1（完全干净）** | **`0/6` / `0/6`** | **25.0% → 25.0%** | **50.0% → 50.0%** | **87.5% → 87.5%** |
| G2（漏洞扩散） | `3/6` / `3/6` | 0% → **0%** | 0% → **12.5%** | 50.0% → **87.5%** |
| G3（漏洞锁死） | `6/6` / `5/6` | 0% → **12.5% (1/8)** | 0% → **37.5% (3/8)** | 37.5% → **100% (8/8)** |

**而且我们还要再揭一层老底（绝不藏坑）**：把 `exp_v2` G3 全部 24 次环内评测逐条拆开（见 `audit_v2_g3.md`）：
- **9/24 次失败**：答案其实 100% 正确，纯粹死于 `<answer>` 标签剥离（`codex` ×5、`qwen4-max` ×3、`deepseek-v4.1-flash` ×1）；
- **11/24 次失败**：死于 `"Response exhausted its token budget before a final answer"`——因为 `llm_client.py` 当时的 `EVAL_TOKENS = 4096`，两个思考模型（`qwen4-max` 4/8、`deepseek-v4.1-flash` 7/8）思考链还没写完就被静默截断了；
- **1/24 次失败**：`qwen4-max` 在 `agent_ops_02` 上 100% 算对了全部 11 条违规与因果路径，只在服务名前多带了个 `"prod/"` 前缀；
- **真正的领域推理/代码逻辑错题数：`0 / 24`！**

看着挺扎心？**恰恰相反，这正是为什么必须做逐题机械审计的原因。** `exp_v2` 在题面设计上的飞跃是千真万确的（底层 **87.5% SOUND / 0% FLAWED**，并且两道端到端完全 `SOUND` 的题 `code_05`、`math_04` 实打实把留出的 `gemini/gemini-4-neon` 拖到 >200 秒超时），但因为门控和评测器之间那条 1 毫米的缝隙，G2–G3 的选拔信号被标签漏洞劫持了。

### 架构级根治：端到端提取链路耦合门控（End-to-End Harness-Coupled Gate）
我们没有打补丁了事，而是直接从架构上焊死了这道缝隙（已合入 `src/verifier_gate.py` 并通过全部 **99 项离线单元测试**）：
1. 门控直接**拒收** `reference_solution` 中夹带 `<answer>` 标签的任何 `json_answer` 候选；
2. 门控不再拿原始 `reference_solution` 调 `verify()`，而是**把参考解原样包装成模型输出格式，走一遍与考场 `evaluator.py` 完全相同的 `extract_candidate()` 函数**，再把提取结果喂给 `verify()`——从此，只要提取链路与验证器有一丝契约错位，门控当场一票否决；
3. 同步放宽思考模型的评测输出 token 上限，消除 4096-token 静默截断。

### 零缝隙复验 `exp_v3`：端到端耦合门控把两类 Reward Hacking 全部清零

把上述三项修复合入主干后，我们立即在同 8 道跨赛道种子上跑了一轮干净的零缝隙复验 **`exp_v3`**（2 代、`EVAL_TOKENS = 8192` 并支持截断自动升至 `12288`、自适应候选预算，全量仅消耗 **`733,126` PAI tokens**，自适应早停省掉 **`40.6%`** 候选槽位）：

| `exp_v3` 代数 | 门控通过率 | `<answer>` 标签缝隙 / 沙箱 `_` 误杀 | `deepseek-v4.1-flash`（思考） | `qwen4-max`（思考） | `codex/gpt-6.2-sol`（无工具，平均耗时） | 饱和率 / 区分度斜率 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| G0（种子） | — | `0/8` / `0` | 100% (8/8) | 100% (8/8) | 100% (8/8, `13.7s`) | `100%` / `+0.000` |
| **G1** | **11/11 (100%)** | **`0/8` / `0`** | **0% (0/8)** | **50% (4/8)** | **100% (8/8)** | **`0%` / `+0.750`** |
| **G2** | **8/8 (100%)** | **`0/8` / `0`** | **0% (0/8)** | **25% (2/8)** | **100% (8/8, `48.0s`, 3.5×)** | **`0%` / `+0.875`** |

这组干净数据给出了最硬的收尾闭环：
- **两类 Harness 缝隙 Reward Hacking 彻底归零**：全轮 **19/19（100%）** 候选过门、**0/8** `<answer>` 标签漏洞（对比 `exp_v2` 的 `6/8`）、**0 次** 沙箱 `_` 属性误杀；
- **推理深度持续拉升**：`codex/gpt-6.2-sol` 的平均单题思考耗时从 `13.7s` 拉升 **3.5 倍** 到 **`48.0s`**（`math_01` `70.2s`、`code_01` `69.0s`、`math_04` `65.2s`）；而我们同样如实披露：即便把 PAI 预算翻倍到 `8192–12288` tokens，`qwen4-max` 与 `deepseek-v4.1-flash` 在最硬的 6 道 `code`/`math`/`logic` 题上依然大面积触及思考长度上限（`logic_02` 为 `qwen4-max` 的 JSON 重复键错误），且 `codex/gpt-6.2-sol` 作为与出题器同源的上档在 G2 仍保住 100%（再次印证：**要继续打穿顶配模型自身，必须在环内引入跨家族多前沿模型上档，而不是单一上档**）。

---

## 解剖 3 道真实进化案例（G0 → G3，全部经独立审计确认 `SOUND`）

光看宏观数字不过瘾，我们从 `audit_g3.md` 和 `audit_v2_g3.md` 里挑 3 道**经本地独立重算与代码执行 100% 确认 `SOUND`** 的真进化案例，看看 AI 到底是怎么把一道“一眼秒”的过气旧题，进化成能把前沿模型逼到墙角的硬菜的。

### 案例 1：`math_04` — 一条种子跨越两代实验，最终把 `gemini-4-neon` 拖过 200 秒
- **G0 原题（饱和 `4/4`）**：给定 $a_1 = 2, a_2 = 5, a_n = 2a_{n-1} - a_{n-2} + 3$，求前 10 项和（答案 `515`）。任何模型随手列 10 个数就秒了。
- **`exp_v1` G1 演化（`math_04_rsi_g1_c1`，算子 `modular_casework`，`SOUND`，保真度 `1.0`）**：
  - 保留一模一样的递推关系，将范围拉到 $n = 1..40$，并按 $n \bmod 4$ 套上 4 路分段变换 $b_n$（交错组合 $a_{n-1}, -a_n, 2a_n, a_n - a_{n-2}$），求 $\sum_{n=1}^{40} b_n = 18560$。验证器用独立推导的闭式二次公式 $a_n = (3n^2 - 3n + 4)/2$ 交叉校验。
  - **考场实况**：零能力漂移，瞬间打出 **`0/2` 弱 vs. `2/2` 强** 的教科书级分离——两个弱模型傻傻逐项手算，算到 `b_7` 就算崩了；两个强模型直接推闭式分块求和，干脆利落拿下。
- **`exp_v2` G3 演化（`math_04_rsi_g3_c1`，算子 `conditional_overlap`，`SOUND`，保真度 `0.82`）**：
  - 换上沙箱出题器后，同一条种子继续向上进化：要求先用仿射/CRT 唯一反推满足 $u \ge 1067$ 的最小参数组 $(u, x, y) = (1137, 1234, -30)$，再驱动 10 组带进位耦合的四项递推块，并叠加配额条件容斥概率（题面内嵌 4 行经 Solver 断言精确无误的边际表），最终输出四元组 `[-3333685, 8, 10, "4/5"]`。
  - **考场实况**：`codex/gpt-6.2-sol` 耗时 **`51.0s`** 准确解出；而外部留出的 **`gemini/gemini-4-neon` 直接超过 200 秒硬上限超时**！

### 案例 2：`logic_02` — 从 10 位玩具状态机，进化成 48 步非单调可回退追踪
- **G0 原题（饱和 `4/4`）**：把 10 位二进制串 `"1011010100"` 送进 4 状态机（`S0..S3`），数进入 `S3` 的次数（`alerts = 3, final_state = "S0"`）。
- **`exp_v1` G3 演化（`logic_02_rsi_g3_c1`，算子 `non_monotonic_state_machine`，`SOUND`，保真度 `0.75`）**：
  - 拉长到 48 步事件流，引入非单调回退事件 `'R'`：令状态后退一格（`S3→S2→S1→S0`）、`alerts -= 1`（允许跌成负数、不截断）、在 `S0` 时为空操作且不计入回退下标，要求同时给出 `alerts = -4`、`final_state = "S3"` 及全部 12 个精确的 `reversal_indices`（`[2, 6, 10, 13, 17, 20, 25, 30, 35, 39, 43, 46]`），并附带两段经 Solver 校验的微样例。验证器内部跑查表法与折叠法两套独立模拟器交叉验证。
  - **考场实况**：全套 `exp_v1` 中最干净的纯推理分离（`0/2` 弱 vs. `2/2` 强）——`qwen3.8-flash` 格式完全合规，但在第 25 步后发生真实状态漂移（算错成 `alerts: -1`），两个强模型 48 步一字不差。

### 案例 3：`code_05` — 从 6 行 `top_k_words`，进化成双层嵌套事务 + 线段树级在线数据结构
- **G0 原题（饱和 `4/4`）**：写一个 6 行无状态函数 `top_k_words(words, k)`，按频次降序、字典序升序返回前 $k$ 个词。
- **`exp_v1` G3 演化（`code_05_rsi_g3_c2`，算子 `snapshot_aliasing_invariants`，`SOUND`，保真度 `1.0`）**：
  - 进化为有状态类 `WordFreqTracker`，支持增删（频次归零即删、失败删除空操作）、派生 `total()` 统计与 LIFO `checkpoint`/`rollback` 快照栈，验证器覆盖 14 个手工场景、8 组随机流、1,200 层嵌套栈与 12,000 步压力测试。
- **`exp_v2` G3 演化（`code_05_rsi_g3_c1`，算子 `reversible_updates`，`SOUND`，保真度 `0.90`）**：
  - 进化成硬核在线算法题 `rank_chunks`：支持散装词与命名 ID 混排、`move` 迁移、两级嵌套事务（`begin`/`commit`/`rollback`）、相对基线的 `gain` 差分查询、Unicode 前缀范围过滤，并要求精确满足 $O(C + (E + R)\log(U + 2))$ 复杂度（压力流跑满 2,404 个 chunk、27,609 条事件，且严格守在题面声明的 40,000 上限之内，零超界、零 `_` 禁令）。
  - **考场实况**：`codex/gpt-6.2-sol` 靠纯脑力手写出 **3 棵线段树 + Undo 日志 + 堆前缀范围提取**，耗时 **`45.9s`** 一把过；而外部留出 **`gemini/gemini-4-neon` 直接 >200 秒真超时**！

*(同样值得一提的是 `agent_ops_02_rsi_g3_c1`（`exp_v1` G3，`red_herring_audit`，`SOUND`，保真度 `1.0`）：把简单的静态服务检查进化成融合版本生效日期、按时间顺序覆盖的 `config_change`、开区间豁免到期边界、测试环境红鲱鱼与豁免后 `DEP` 传播的多层生产审计，`qwen3.8-flash` 吐出合法 JSON 却实打实踩进了红鲱鱼与优先级陷阱。)*

---

## 这意味着什么：想让 RSI-Bench 真正支撑 AI RSI，这四条底线一条都不能省

回到开篇的判断：**没有会自我进化的 Benchmark，AI 的递归自我提升（RSI）就永远缺一把配得上它的尺子。** 但我们的三次实验也把底牌彻底亮了出来——**RSI-Bench 绝不是“让 LLM 改题”那么简单，如果不严格守住下面这四条底线，它非但支撑不了 RSI，反而会变成比静态榜单更危险、更不公平的幻觉制造机：**

1. **零 LLM 主观判分 + 非对称工具沙箱（解决“真值公平”与“出题天花板”）。**
   `exp_v2_weak_evolver` 到 `exp_v2` 的反差证明了一件事：让出题器进隔离 Python 沙箱“先算后出题、双算法对拍、跑完样例再发货”，考场模型则无工具纯推理，就能用**同代模型出出逼死同代/跨代前沿模型的确定性难题**——门控率从 `16.7%` 飙到 `96.9%`，底层题面严谨度从 `61.1%` 跳到 `87.5%`，配合自适应候选预算，PAI token 成本反而砍掉 **8 倍**。
2. **门控与考场 Harness 端到端焊死（解决“考场公平”与 Goodhart 级联）。**
   不要假设“门控测 `verify(ref)` 过了，考场就一定没问题”。只要提取函数（剥标签、抽代码块）、沙箱规则、token 上限在门控和考场之间有哪怕一行代码分叉，RSI 就会充当最无情的自动 Fuzzer，在两代之内把那条缝隙放大成刷分漏洞。**必须用 `verify(extract_candidate(wrap(ref)))` 做端到端耦合门控，并把独立逐题审计当成发布前必选项，而不是事后补救。**
3. **外环 Meta-RSI + 前沿梯队入环（解决“排序公平”与“梯队天花板”）。**
   固定 Prompt 演化（Static）不仅区分度只有 RSI 的一半，到 G3 甚至会把强弱模型排序彻底搞倒挂；而只拿小模型梯队当反馈，演化上限又会锁死在弱模型边界（`exp_v1` 外部留出双双 100% 就是铁证）。正确姿势是：**把前沿模型请进环内当标尺 + 让外环 Meta-Evolver 持续把失败遥测编译成新算子和硬护栏。**
4. **必须保留跨家族外部盲测（解决“自偏好公平”）。**
   在 `exp_v1` 中，同为出题器的 `qwen4-max`（90%）明显高于另一家族强模型 `deepseek-v4-pro`（70%）；如果不引入从未参与演化的跨家族模型（如 `codex` / `gemini`）做冷测，你永远无法分辨“题真的变难了”还是“题只是更合出题模型的胃口”。

---

## 局限与下一步

把成绩和坑都摊在台面上之后，我们同样诚实交代 RSI-Bench 目前的边界——以及它距离一篇扎实的顶会 Paper 还差什么：

- **样本量与种子来源**：当前受控实验规模较小（`exp_v1` 20 题、`exp_v2` 8 题），且 G0 种子是我们自编的经典风格基准，尚未直接接入大型公开饱和基准（如 HumanEval/MBPP、GSM8K/MATH、SWE-bench 子集）做大规模复活评测。
- **跨代难度标定**：目前主要通过环内相对通过率、区分度斜率与前沿推理耗时衡量进化幅度，尚未引入 **IRT（项目反应理论）** 锚点题对跨代绝对难度进行统计学对齐。
- **人类专家盲审**：`exp_v1` 和 `exp_v2` 的逐题质量审查目前由独立审计 Agent 配合本地 100% 确定性执行验证完成，尚未进行双人人类专家盲审（inter-annotator agreement）来评估题面自然度与隐藏歧义。
- **下一步**：把规模扩到 40–100 道真实公开饱和榜原题（HumanEval+ / MATH-500 / BBH / 真实 Ops 子集），在环内引入**跨家族多前沿上档**（避免单一上档 + 同源出题早收敛），并补齐 IRT 跨代难度锚点与人工双盲复核。

项目全部核心代码、99 项离线单元测试、20 道 G0 种子与 Playbook 均已整理在仓库中，欢迎复现、拍砖、或者拿它去 Fuzz 你自己的评测 Harness。

---

## English Summary

**Tweet (≤ 280 chars):**
> Static benchmarks expire fast. We built RSI-Bench—a dual-loop self-evolving benchmark engine—and learned 4 brutal laws: Meta-RSI beats static prompts ~2×, sandboxed asymmetric evolvers hit 96.9% gate yield (8× cheaper), and RSI ruthlessly fuzzes any seam in your eval harness.

**TL;DR (3 sentences):**
> 1. **RSI-Bench** co-evolves tasks and deterministic Python verifiers through a 7-stage adversarial gate while an outer-loop **Meta-Evolver** rewrites its own playbook from telemetry—nearly doubling clean discrimination slope over frozen prompts (`+0.275` vs. `+0.150` in `exp_v1`) and even catching and fixing its own prior-generation sandbox bugs.
> 2. Crossing a frontier model's ceiling requires frontier models in the feedback loop plus **asymmetric verification** (a tool-armed sandboxed evolver vs. tool-free test takers): upgrading to a sandboxed `codex-evolver` lifted gate yield from `16.7%` to `96.9%`, pushed underlying problem-design soundness from `61.1%` to `87.5%` (`0%` flawed), cut PAI token cost `8×` to `895k`, and drove held-out `gemini/gemini-4-neon` latency up `6.4×` to `115.4s` (2 genuine >200s timeouts).
> 3. Most importantly, RSI acts as an automated fuzzer against your own evaluation harness—amplifying both a sandbox `_`-attribute ban (`exp_v1`) and an `<answer>`-tag stripping seam (`exp_v2`, spreading `0/6 → 3/6 → 6/6` across non-code tracks)—which we permanently cured via an **end-to-end harness-coupled gate** (`verify(extract_candidate(wrap(ref)))`, verified by 99 passing offline unit tests).
