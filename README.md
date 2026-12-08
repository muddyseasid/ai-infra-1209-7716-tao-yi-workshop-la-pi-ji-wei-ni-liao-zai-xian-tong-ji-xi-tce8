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

## 快速运行

```bash
# 运行标准示例与退化演示
PYTHONPATH=src python3 -m pottery_wheel_rank.cli demo
PYTHONPATH=src python3 -m pottery_wheel_rank.cli degraded

# 运行全部单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 启动标准库 HTTP 服务（默认端口 8000，Compose 映射 20216:8000）
PYTHONPATH=src python3 -m pottery_wheel_rank.server --host 0.0.0.0 --port 8000
```

## 目录结构

- `configs/`：`studio_policy.json` 与 `studio_seed.json`
- `src/pottery_wheel_rank/`：存储层、流水线编排、CLI、HTTP 服务与 8 个独立领域子包
- `sample_data/`：常规工坊排班、换版冲击与异常退化样例数据
- `docs/`：`DESIGN.md` 与 `SPEC.md`
- `tests/`：8 个独立子包测试集与端到端回归测试
