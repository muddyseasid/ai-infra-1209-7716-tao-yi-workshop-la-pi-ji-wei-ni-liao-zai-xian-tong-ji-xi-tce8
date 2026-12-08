> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 陶艺工坊拉坯机位精排与泥料打散及修窑窗重排引擎 (`pottery_wheel_rank`)

纯 Python 3.11 标准库实现的陶艺工坊拉坯机位在线精排、泥料多样性配额打散与电窑检修断电窗口重排后端引擎。

## 核心能力

- **拉坯请求校验与特征构建 (`potter_ctx_prep`)**：校验陶艺师体量、坯体克重、目标器型与机位传感指标，隔离畸形克重或非法转速。
- **单趟 Welford 泥料特征归一化 (`clay_welford_norm`)**：对泥料含水率、干燥收缩率、机头扭矩及工作台偏置等特征做数值稳健标准化，支持推理冻结统计量与单条/拼批一致性。
- **机位适配精排与温度校准 (`wheel_fit_ranker`)**：采用平移 Softmax 与 LogSumExp 抑制极端 Logits 溢出，结合温度缩放校准概率与自由能分布外样本拒识。
- **泥料配额守恒与滑窗打散 (`bodyclay_div_mixer`)**：通过最大余额法保证高岭瓷泥、宜兴紫砂、粗陶、赤陶、黑陶等机位配额精确守恒，并消除同泥料连续占屏。
- **电窑检修半开窗重排 (`kiln_service_rerank`)**：严格按 `[start_ts, end_ts)` 半开区间剔除受修窑断电影响的拉坯工位并重排可用队列。
- **工坊策略版本库 (`studio_policy_vault`)**：基于 SQLite WAL 与单调版本号乐观锁管理泥料配额、修窑窗口与 `config_hash`，向精排、重排与台账广播失效信号。
- **精排审计台账 (`pottery_rank_ledger`)**：校验上游 `config_hash` 一致性后落盘终排工位、剔除原因与配额分布，支持原子 JSON 导出与不可写路径内存降级。
- **离线精排评测 (`wheel_eval_suite`)**：计算 `NDCG@K`、`MRR`、泥料信息熵与 ECE 校准误差，对空相关集与空候选池返回显式状态码。
- **跨批读数故障裁定与回放评测 (`telemetry_adjudicator` / `fault-replay`)**：对满课日同批（及连续多批历史）传感读数做稳健双向中位数分解，把**整排公共漂移**、**单探头溅浆跳变**与**电窑烘烤渐进失水趋势**分别裁定；输出哪些机位可用（含评分与排位）、哪些隔离（规则码、逐通道凭据与证据哈希），并通过“剔除坏探头后重跑”的次序不变性审计与耗时/峰值内存红线测量，保证单台坏探头不改写同批其他机位评分次序。

## 快速运行

```bash
# 运行标准示例与退化演示
PYTHONPATH=src python3 -m pottery_wheel_rank.cli demo
PYTHONPATH=src python3 -m pottery_wheel_rank.cli degraded

# 满课日故障裁定回放：整排漂移 + 单探头溅浆 + 跨批渐进趋势（输出可用/隔离、评分、排位与凭据）
PYTHONPATH=src python3 -m pottery_wheel_rank.cli fault-replay \
  --input sample_data/studio_full_class_faults.json \
  --output /tmp/fault_replay_report.json

# 大批量压测（默认 3000 机位 × 10 批）与随机对抗不变性验证
PYTHONPATH=src python3 -m pottery_wheel_rank.cli bench --stations 3000 --batches 10
PYTHONPATH=src python3 -m pottery_wheel_rank.cli fuzz --cases 24

# 运行全部单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 启动标准库 HTTP 服务（默认端口 8000，Compose 映射 20216:8000）
PYTHONPATH=src python3 -m pottery_wheel_rank.server --host 0.0.0.0 --port 8000
```

## 目录结构

- `configs/`：`studio_policy.json` 与 `studio_seed.json`
- `src/pottery_wheel_rank/`：存储层、流水线编排、CLI、HTTP 服务与 9 个独立领域子包（含 `telemetry_adjudicator` 跨批故障裁定，另有顶层 `fault_replay.py` 门面）
- `sample_data/`：常规工坊排班、换版冲击、异常退化样例与满课日漂移/溅浆/趋势故障回放样例 `studio_full_class_faults.json`
- `docs/`：`DESIGN.md` 与 `SPEC.md`
- `tests/`：9 个独立子包测试集与端到端回归测试（含 `test_telemetry_adjudicator.py`）
