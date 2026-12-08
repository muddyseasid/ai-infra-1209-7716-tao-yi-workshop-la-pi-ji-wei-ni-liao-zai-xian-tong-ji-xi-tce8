# 陶艺工坊拉坯机位精排与泥料打散及修窑窗重排引擎 设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐
- 工程定位：面向陶艺工坊现场排班的纯标准库精排与重排子系统，串联拉坯机位特征标准化、数值稳健精排打分、泥料配额打散、电窑检修断电窗口重排以及 SQLite WAL 策略版本联动台账。
- 目标场景：陶艺工坊主理人与现场助教在多泥料拉坯高峰期、电窑分时段断电检修期以及泥料配额策略调整期，为不同熟练度陶艺师与器型坯重分配无冲突且泥料结构均衡的可用拉坯机位。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `potter_ctx_prep` | 校验陶艺师请求与机位候选传感字段，构建连续特征矩阵 | `POST /api/studio/prepare` / `cli.py rank` | `src/pottery_wheel_rank/potter_ctx_prep/service.py` | `tests/test_potter_ctx_prep.py` |
| `clay_welford_norm` | 单趟 Welford 均值方差计算与批不变特征归一化 | `POST /api/studio/normalize` / `pipeline.py` | `src/pottery_wheel_rank/clay_welford_norm/service.py` | `tests/test_clay_welford_norm.py` |
| `wheel_fit_ranker` | 平移 Softmax/LogSumExp 精排、温度校准与自由能 OOD 拒识 | `POST /api/studio/rank` / `pipeline.py` | `src/pottery_wheel_rank/wheel_fit_ranker/service.py` | `tests/test_wheel_fit_ranker.py` |
| `bodyclay_div_mixer` | 最大余额法泥料名额分配与滑动窗口泥料打散 | `POST /api/studio/diversify` / `pipeline.py` | `src/pottery_wheel_rank/bodyclay_div_mixer/service.py` | `tests/test_bodyclay_div_mixer.py` |
| `kiln_service_rerank` | 按半开检修窗剔除断电机位并校验上游 `config_hash` 重排 | `POST /api/studio/rerank-kiln` / `pipeline.py` | `src/pottery_wheel_rank/kiln_service_rerank/service.py` | `tests/test_kiln_service_rerank.py` |
| `studio_policy_vault` | 泥料配额与修窑窗 SQLite 持久化、乐观锁发版与失效广播 | `POST /api/studio/policy/publish` / `cli.py publish-policy` | `src/pottery_wheel_rank/studio_policy_vault/service.py` | `tests/test_studio_policy_vault.py` |
| `pottery_rank_ledger` | 终排清单落盘、`config_hash` 核验、原子导出与只读退化 | `GET /api/studio/ledger` / `cli.py export-ledger` | `src/pottery_wheel_rank/pottery_rank_ledger/service.py` | `tests/test_pottery_rank_ledger.py` |
| `wheel_eval_suite` | 离线 `NDCG@K`、`MRR`、泥料熵与 ECE 校准评测及空集保护 | `POST /api/studio/eval` / `cli.py eval` | `src/pottery_wheel_rank/wheel_eval_suite/service.py` | `tests/test_wheel_eval_suite.py` |
| `telemetry_adjudicator` | 跨批读数稳健分解、整排漂移校正、单探头溅浆隔离、连续多批渐进趋势裁定、次序不变性审计与红线测量 | `POST /api/studio/fault-replay`（别名 `/api/studio/adjudicate`）/ `cli.py fault-replay`（别名 `adjudicate`）、`bench`、`fuzz` | `src/pottery_wheel_rank/telemetry_adjudicator/service.py`（门面 `src/pottery_wheel_rank/fault_replay.py`） | `tests/test_telemetry_adjudicator.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 极端机位适配 Logits（如 ±500） | 直接求指数引发上溢 `inf` 或全零下溢 `0/0` | 先减去最大值平移后再做 `exp` 与 `LogSumExp` 归约 | `src/pottery_wheel_rank/wheel_fit_ranker/service.py` | `tests/test_wheel_fit_ranker.py::TestWheelFitRanker::test_shifted_softmax_extreme_logits` |
| 高偏置泥料含水特征与零方差常数列 | 两趟平方差公式出现负方差 `NaN` 或零方差除零 | 使用单趟 Welford 更新 `mean/m2` 并将 `eps` 置于 `sqrt(var + eps)` 内部 | `src/pottery_wheel_rank/clay_welford_norm/service.py` | `tests/test_clay_welford_norm.py::TestClayWelfordNorm::test_high_offset_and_zero_variance_stability` |
| 单条推理与长短混批归一化/精排不一致 | 跨样本实时统计导致同一机位在单条和批处理时分值漂移 | 推理态冻结参照统计量并逐行独立变换，保证批不变性 | `src/pottery_wheel_rank/clay_welford_norm/service.py` | `tests/test_clay_welford_norm.py::TestClayWelfordNorm::test_batch_invariance_single_vs_batch` |
| 分布外超标坯重或未校准置信度盲目放行 | 生僻重坯误配低扭矩机位且模型输出虚高置信度 | 温度缩放降低 ECE，并依据自由能门限标记分布外拒识 | `src/pottery_wheel_rank/wheel_fit_ranker/service.py` | `tests/test_wheel_fit_ranker.py::TestWheelFitRanker::test_temperature_calibration_and_ood_rejection` |
| 泥料配额整数舍入尾差 | 各类泥料分别四舍五入后总机位数不等于目标席位 | 采用最大余额法分配余数名额并断言分配总和精确守恒 | `src/pottery_wheel_rank/bodyclay_div_mixer/service.py` | `tests/test_bodyclay_div_mixer.py::TestBodyclayDivMixer::test_largest_remainder_quota_conservation` |
| 电窑检修相邻窗口端点归属 | 闭区间两端重叠导致边界时刻重复拦截或漏排 | 统一按半开区间 `[start_epoch, end_epoch)` 判定断电重叠 | `src/pottery_wheel_rank/kiln_service_rerank/service.py` | `tests/test_kiln_service_rerank.py::TestKilnServiceRerank::test_half_open_kiln_window_boundaries` |
| 策略并发提交与下游缓存陈旧复用 | 旧版本覆盖新配额，或策略更新后仍读取旧排班缓存 | 策略表采用单调版本号乐观锁，`config_hash` 变更后失效下游缓存与台账写入 | `src/pottery_wheel_rank/studio_policy_vault/service.py` | `tests/test_studio_policy_vault.py::TestStudioPolicyVault::test_optimistic_lock_and_hash_invalidation` |
| 只读或非法父路径写入台账 | 容器异常路径下持久化直接崩溃导致服务不可用 | 父路径非目录或不可写时切换内存 SQLite 退化模式并记录原因码 | `src/pottery_wheel_rank/studio_store.py` | `tests/test_pottery_rank_ledger.py::TestPotteryRankLedger::test_non_writable_path_degraded_fallback` |
| 满课日整排读数公共漂移 | 按单台阈值滤波会把整排漂移误判为多台坏探头，或让漂移量污染归一化与排位 | 两轮中位数抛光分离 `α_w+β_b+R`，并以“相对先验批中位数”的队列中位偏差估计公共漂移，打分前对所有可用机位统一修正 | `src/pottery_wheel_rank/telemetry_adjudicator/service.py::_prior_baseline_shifts` | `tests/test_telemetry_adjudicator.py::TestFullClassNarrativeFixture` |
| 单台探头溅浆跳变污染同批次序 | 极值进入批 Welford 统计或 Softmax 后改写其他机位分值与次序；滤松又放进坏探头 | 稳健残差/横截面 z + 跳变佐证 + 物理域三层规则裁定隔离，隔离后才用冻结统计逐行独立打分，并做剔除重跑次序审计与证据哈希 | `telemetry_adjudicator/service.py` | `tests/test_telemetry_adjudicator.py::TestOrderInvarianceAndBoundary` |
| 连续多批走高（电窑烘烤渐进失水）被当孤立毛刺 | 固定紧阈值会把持续趋势端点反复误隔离，漏掉渐进失水信号 | 对漂移修正序列做 OLS 斜率、趋势 z、同号差分占比与末尾持续性检验，目标点落在趋势投影上即吸收为 `GRADUAL_TREND`，机位保留在排位与 watchlist | `telemetry_adjudicator/robust.py::linear_trend` | `tests/test_telemetry_adjudicator.py::TestOrderInvarianceAndBoundary::test_tight_filter_still_keeps_the_gradual_trend_wheel` |
| 满课大批量评测排队超时/内存越线 | 逐对象保留全量原始数据与重复重算导致耗时和峰值内存失控 | 单次面板构建 + 紧凑证据、O(读数) 稳健统计、隔离审计只重跑一次；`bench` 以默认 3000×10 压测并按秒/MB 红线退出非 0，`fuzz` 随机对抗验证 | `telemetry_adjudicator/service.py::run_bench` / `run_fuzz` | `tests/test_telemetry_adjudicator.py::TestRedLinesAndFuzz` |

## 4. 核心一致性与工程不变式
- **版本单调与传播一致性**：`studio_policy_vault` 每次发布新泥料配额或修窑窗时严格校验 `expected_version == current_version`，递增版本号并生成新的 SHA-256 `config_hash`；下游 `wheel_fit_ranker`、`kiln_service_rerank` 与 `pottery_rank_ledger` 在执行及落盘前校验 `config_hash`，阻断跨版本旧结果复用。
- **批不变性与守恒确定性**：推理归一化与精排打分严格按单机位独立执行，`batch=1` 与 `batch=N` 逐行误差小于 `1e-9`；泥料配额经最大余额法分配后总和精确等于目标席位数。
- **故障裁定次序不变性与凭据可复核**：`telemetry_adjudicator` 先隔离坏探头再以冻结统计逐行打分，整排漂移修正为跨机位公共项；任一隔离探头的加入/剔除不得改变其余机位的相对排位（`invariance_audit.order_preserved=true`），每个裁决与整份报告均带确定性 SHA-256 证据指纹，同输入重复运行结果一致。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库离线自足运行，不依赖第三方数值库、外网模型权重或外部数据库服务。
- 已知非目标范围：不包含多工坊分布式时钟同步协议，不包含实体拉坯机 PLC 串口硬件控制驱动。
