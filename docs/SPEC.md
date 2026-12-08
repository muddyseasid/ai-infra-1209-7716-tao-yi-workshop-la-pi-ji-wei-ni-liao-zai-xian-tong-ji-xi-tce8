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
