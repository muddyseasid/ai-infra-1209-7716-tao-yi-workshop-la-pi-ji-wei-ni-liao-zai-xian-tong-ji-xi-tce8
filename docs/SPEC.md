# 陶艺工坊拉坯机位精排与泥料打散及修窑窗重排引擎 规格契约

## 1. 数据契约与特征规格

### 1.1 输入特征向量
每条拉坯机位候选经 `potter_ctx_prep` 映射为 6 维有序浮点特征向量（`float64`）：

1. `rpm_headroom`: `max_rpm - required_rpm`（转/分）
2. `clay_moisture_pct`: 泥料实时含水率（`[12.0, 38.0]` 百分数）
3. `clay_shrinkage_pct`: 泥料干燥线收缩率（`[3.0, 22.0]` 百分数）
4. `wheel_torque_nm`: 拉坯机头额定扭矩（牛·米）
5. `distance_to_sink_m`: 机位至洗泥水槽步距（米）
6. `historical_finish_rate`: 该机位近 30 日成品率（`[0.0, 1.0]`）

退化样本诊断码：`INVALID_THROW_WEIGHT`、`NEGATIVE_OR_NAN_TELEMETRY`、`UNKNOWN_CLAY_BODY`、`DUPLICATE_WHEEL_ID`、`ZERO_VARIANCE_FEATURE`、`OOD_REJECTED`、`KILN_OUTAGE_EXCLUDED`、`STALE_CONFIG_HASH`、`STORE_READONLY_FALLBACK`、`EMPTY_RELEVANCE_SET`、`EMPTY_CANDIDATES`。

## 2. 核心数学公式与数值容限

### 2.1 Welford 单趟方差归一化
对序列 $\{x_1, \dots, x_n\}$：
$$\mu_k = \mu_{k-1} + \frac{x_k - \mu_{k-1}}{k}, \quad M_{2,k} = M_{2,k-1} + (x_k - \mu_{k-1})(x_k - \mu_k)$$
总体方差 $\sigma^2 = M_{2,n} / n$（$n \ge 1$），标准化输出：
$$z = \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}}, \quad \varepsilon = 10^{-8}$$
数值容限：相对 FP64 参考实现最大绝对误差 `atol <= 1e-10`。推理冻结模式下采用配置中固定的参照均值与标准差（且当参照标准差 $\le 0$ 时以 $\sqrt{\varepsilon}$ 兜底），保证 `batch=1` 与 `batch=N` 绝对差 `< 1e-12`。

### 2.2 平移 LogSumExp、Softmax 与自由能拒识
对未归一化 Logits 向量 $z \in \mathbb{R}^K$ 及温度参数 $T > 0$，令 $m = \max_j (z_j / T)$：
$$\text{LSE}_T(z) = m + \log \sum_{j=1}^K \exp\left(\frac{z_j}{T} - m\right)$$
$$\text{Softmax}_T(z)_i = \exp\left(\frac{z_i}{T} - \text{LSE}_T(z)\right)$$
自由能分数：
$$E(x) = -T \cdot \text{LSE}_T(z(x))$$
当特征向量的局部能量与中心偏离超出策略阈值（`free_energy > ood_energy_threshold` 或马氏距离平方超出 `max_mahalanobis_sq`）时，标记 `is_ood = True` 并附带 `OOD_REJECTED`。

### 2.3 最大余额法泥料配额守恒
给定目标展示席位数 $N \ge 0$ 与非负权重 $\{w_c\}$（归一化后 $q_c = N \cdot w_c / \sum w_k$）：
1. 基础配额 $a_c = \lfloor q_c \rfloor$；
2. 剩余席位 $R = N - \sum_c a_c$；
3. 按余数 $r_c = q_c - a_c$ 降序（同余数按泥料名字典序稳定排序）依次对前 $R$ 类加 1。
不变式：$\sum_c a_c = N$ 恒成立。

### 2.4 电窑检修半开区间
每个修窑断电窗口表示为 $[t_{\text{start}}, t_{\text{end}})$。请求排班时刻 $t$ 命中拦截当且仅当：
$$t_{\text{start}} \le t < t_{\text{end}}$$
若给定排班时段 $[s, e)$，与修窑窗口冲突当且仅当 $\max(s, t_{\text{start}}) < \min(e, t_{\text{end}})$。

### 2.5 配置指纹与乐观锁传播
$$\text{config\_hash} = \text{SHA256}(\text{canonical\_json}(\text{quotas}, \text{kiln\_windows}, \text{weights}, T, \tau_{\text{ood}}))[:16]$$
`studio_policy_vault` 更新策略时要求 `expected_version == current_version`，提交成功后写入新 `config_hash` 并使旧 `config_hash` 对应的精排缓存与重排快照失效。

## 3. 跨批读数故障裁定与回放契约 (`telemetry_adjudicator`)

### 3.1 输入包络
评测入口 `cli fault-replay` / `POST /api/studio/fault-replay`（别名 `/api/studio/adjudicate`、CLI 别名 `adjudicate`/`batch-replay`）接受同一类工坊读数包络，支持三种形态：

1. `batches: [{batch_id, epoch, readings|[stations]}]`：多批面板，目标批由 `target_batch_id` 指定（缺省取最后一批）；
2. `history_batches`/`history` 历史批 + 顶层 `stations`/`readings` 当前批；
3. 仅顶层 `stations`/`readings` 的单批横截面对象（复用 `potter_ctx_prep` 做硬校验）。

每条读数包含 6 个原始遥测通道 `max_rpm, clay_moisture_pct, clay_shrinkage_pct, wheel_torque_nm, distance_to_sink_m, historical_finish_rate`；通道 `f=0` 的 `max_rpm` 映射到特征 `rpm_headroom = max_rpm - required_rpm`，其余通道与 `FEATURE_ORDER[1..5]` 同名。

### 3.2 稳健分解与边界裁定
对通道面板 $X[b,w,f]$（批 $b$、机位 $w$、通道 $f$）做两轮中位数抛光（median polish）：
$$X_{b,w,f} \approx \alpha_{w,f} + \beta_{b,f} + R_{b,w,f}$$
其中 $\alpha_{w,f}$ 为单机位跨批稳健水平，$\beta_{b,f}$ 为整排公共批效应，$R$ 为个体残差；中位数的崩溃点保证单台溅浆探头与一台趋势机位不能移动公共边界。尺度统一使用一致性 MAD：$\sigma = \max(1.4826\,\mathrm{median}|x-\mathrm{median}(x)|,\ \lfloor 0.25\,\sigma^{seed}_f\rfloor)$。

目标批另外计算**先验基线公共漂移**：
$$c_{t,f} = \mathrm{median}_{w}\Big(x_{t,w,f} - \mathrm{median}_{b<t} x_{b,w,f}\Big),\quad z^{drift}_{t,f}=|c_{t,f}|/\sigma^{shift}_{t,f}$$
当 $z^{drift}_{t,f}\ge \tau_{drift}$（默认 `row_drift_z=3.0`）标记 `ROW_COMMON_DRIFT`，并在打分前对所有可用机位统一减去 $c_{t,f}$（公共加性修正，对线性评分只产生全体共同偏移，不改次序）。

单机位目标批异常由三类证据竞争裁定：
- **溅浆跳变**：面板残差稳健 z 或单批横截面稳健 z $\ge \tau_{splash}$（默认 6.0），并以批间跳变 z $\ge \tau_{jump}$（默认 5.0）佐证；触发 `PROBE_SPLASH_JUMP`（必要时叠加 `ABRUPT_BATCH_JUMP`）。
- **物理域越界**：漂移修正后的值超出 SPEC 1.1 域（含水率 `[12,38]`、收缩率 `[3,22]`、成品率 `[0,1]`）触发 `TELEMETRY_PHYSICAL_RANGE`；即使把统计阈值调到极松，越界探头仍被隔离（多层防线）。
- **渐进趋势吸收**：对漂移修正后的跨批序列做 OLS + 稳健残差噪声，当批数 $\ge$ `trend_min_batches=4`、$|\Delta_{total}|/\sigma_{trend}\ge$ `trend_z=3.0`、同号差分占比 $\ge$ `trend_monotonic_ratio=0.7`、末尾连续同号差分 $\ge$ `trend_persist_deltas=3` 且目标点相对趋势线的跟随 z $<$ `trend_target_z=4.0` 时，裁定为 `GRADUAL_TREND`（如电窑烘烤使扭矩走高、含水率走低），目标读数被趋势投影吸收，机位保持 `USABLE` 并进入 `watchlist`，不得当作孤立毛刺隔离。

裁定优先级：硬校验拒绝（沿用 `NEGATIVE_OR_NAN_TELEMETRY`、`UNKNOWN_CLAY_BODY`、`DUPLICATE_WHEEL_ID`、`MISSING_WHEEL_ID` 等码）→ 未被趋势吸收的溅浆/越界 → 可用（附带漂移/趋势咨询标记）。

### 3.3 评分、排位与不变式
仅 `USABLE` 机位进入评分：特征经冻结种子统计量（`studio_seed.json` 的 `reference_stats`，`freeze_reference_stats=True`）逐行标准化，再由 `wheel_fit_ranker.score_single_station` 独立打分；排位按 `(-raw_logit, wheel_id)` 确定性升序赋 `rank`。由此保证：
- **批不变性**：评分不使用本批 Welford 统计，坏探头的极值不污染其他机位的均值/方差；
- **次序不变性**：单台坏探头在评分前被隔离，漂移修正是跨机位公共项；报告内置 `invariance_audit`，将“剔除全部隔离机位后重跑”的排位与分数逐位比对，记录 `order_preserved` 与 `max_score_delta` 作为凭据。

### 3.4 可复核凭据与性能红线
每个机位裁决携带 `evidence`（逐通道原始值、修正值、$\alpha/\beta$、残差、各类 z、跳变、物理域、趋势拟合量、触发规则与边界阈值）与 `evidence_hash = SHA256(canonical_json(evidence))[:16]`；报告级 `audit.adjudication_hash` 覆盖全部裁决/排位/漂移/趋势，同输入重复运行哈希一致。报告 `performance` 给出 `elapsed_seconds`、`process_max_rss_mb`（可选 `trace_memory=true` 的 tracemalloc 峰值）与红线判定，默认红线 `max_elapsed_seconds=10`、`max_peak_memory_mb=256`（可经载荷 `thresholds`、CLI `--max-seconds/--max-memory-mb` 或 `bench` 参数覆盖）。`cli bench` 生成大规模满课批次并同时校验红线与功能不变式，越线或不变式破坏时退出码非 0；`cli fuzz` 随机化漂移/溅浆/趋势参数批量验证同一组不变式。
