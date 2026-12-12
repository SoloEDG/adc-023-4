# 异步循环轨迹训练引擎 · adc-023

Python 3.9+，仅标准库。CPU上的小型部分可观察随机过程，两个实际spawn采样进程向学习器交接轨迹；不涉及游戏图形。源码原创，MIT许可。领域参考：[Ray RLlib IMPALA/APPO](https://docs.ray.io/en/latest/rllib/algorithms.html)。不是Ray接口兼容实现。

```sh
make check
make demo
make bench
```

运行结果包含独立采样PID、片段身份、行为版本、逐步损失、最终参数和动量。demo按轮请求采样，故是有界异步交接基线，并非完全流水化生产调度；每轮允许使用旧策略。相同种子和请求计划产生相同轨迹，进程PID与耗时自然不同。

模型：标量tanh循环状态，二动作Bernoulli策略和线性价值头，共7个参数。输入隐藏状态指当前观测处理之前的状态；每一步处理观测后产生动作及价值。梯度截断在片段入口，输入隐藏状态固定；训练目标和策略优势均停止求导。价值损失系数为0.5，无熵正则；转移等权，整批按有效转移数归一，动量0.9、学习率0.01、折扣0.97。标准V-trace，rho与trace截顶均1，策略优势使用校正后的后继目标。参见原始IMPALA定义；目标只覆盖当前片段，不自动跨片段传播。检查梯度时固定同一次计算的目标与优势，避免用重算目标的差分冒充训练梯度。

数据契约：Fragment(actor, episode, start, version, hidden, rows)，身份为(actor,episode,start)。Transition(observation, action, reward, next_observation, terminated, truncated, behavior_logp)，并新增向后兼容的可选字段 behavior_version 与 source_request_id，用于标明每条动作实际使用的策略版本和切换请求。行为概率为自然对数；行为版本钉住整个片段；不接受未来版本。行连续且不能跨回合重置，长度可不同。端到端只使用合成随机过程，输入可通过公开Python对象构造，未提供通用导入格式。

随机过程内部状态±1，以0.8概率正确观测，动作猜对奖励1否则-0.25，状态翻转概率0.18，真正终止概率0.035，13步时间上限。每个actor私有环境与动作随机源，不共享随机状态。正确时间截断应保留终止前最终观测用于价值估计；真正终止不引入后继价值。当前自动reset的采样行会交付重置后观测，因此时间截断存在可观察偏差；真实终止的目标因折扣为零而不受此字段影响。该限制保留用于问题研究。

职责与所有权：sampling拥有环境、动作随机源及行为隐藏状态；fragments验证不可变轨迹并为学习器重放；handoff拥有有界进程队列及子进程生命周期；targets决定终止/截断下目标传播；correction解释行为/目标概率并控制权重；learner持有不可变训练状态、解析循环反向与动量提交；publication持有最新完整策略快照。model与environment提供真实模型与随机过程。模块间通过值交接，采样端不能修改学习器参数。

已有能力是完整片段训练、步级策略发布，以及 `arl.switching` 提供的回合内多次安全策略切换。切换按零基动作位置提出：位置 `k` 的请求在第 `k` 个动作生成前生效，前 `k` 行及其行为对数概率不可变。生效时用新策略从隐藏状态 0 重放 `rows[0:k]` 的观测前缀，得到新策略“看过这些历史”后的入口隐藏状态；该过程只做纯策略算术，不调用环境或动作随机源。未实现乱序片段拼接、学习器时间分片反向、采样进程接管、异步未完轨迹封闭、多轮样本复用、动态合法动作或奖励尺度自适应。没有检查点/迁移功能。普通完整片段仍可在片段入口复用行为隐藏状态；回合内切换轨迹则以回合起点隐藏 0 作为学习器重放根，逐行保留真实 behavior_logp。极端行为概率的校正尚可能溢出；这与模型稳定计算logp是不同边界。

## 回合内安全切换

核心入口：

```python
from arl.model import Policy
from arl.switching import SwitchRequest, SwitchingActor

requests = [
    SwitchRequest('actor-00-switch-01', seq=1, position=8, policy=new_policy_1),
    SwitchRequest('actor-00-switch-02', seq=2, position=24, policy=new_policy_2),
]
actor = SwitchingActor(actor=0, seed=24, initial_policy=old_policy,
                       horizon=128, termination_probability=0.0)
trajectory = actor.run_episode(requests, max_steps=128)
fragment = trajectory.as_fragment(version=train_policy.version)
```

`SwitchTrajectory` 交付不可变 `rows`、`events`、`segments`；每行包含实际 `behavior_logp`、`behavior_version` 和 `source_request_id`。学习器直接把 `fragment` 交给现有 `TrainState`/`update`：目标策略重放整段，`correction.weights` 仍以每行存储的真实行为对数概率计算离策略比值，因此一次片段中的多次切换不需要把不同策略伪装成同一行为版本。

请求生命周期由 `SwitchBoard` 管理：

- `request_id` 唯一，`seq` 在同一 board 内严格递增；同一 ID 的相同请求重放是幂等的，不同载荷复用 ID 会报错。
- 同一位置选择 `seq` 最大且尚未 `effective/cancelled` 的请求；后到请求不会覆盖已生效切换。
- 请求可直接携带 `Policy`，也可携带 `version` 并通过 `PolicyRegistry` 或 provider 解析。
- 策略不可用时，`step()` 返回 `waiting`；此时不生成动作、不调用 `env.step`、不消费动作 RNG，也不后移位置。发布策略后重试同一请求可在原位置生效；调用 `cancel(request_id)` 后，下一次 `step()` 选择该位置剩余的最新未撤销请求，或继续当前已确认策略。
- 切换在该位置动作生成前原子生效；生效后 `cancel` 抛出 `SwitchAlreadyEffective`，旧请求重放不能覆盖。

逐步驱动可用于外部线程/调度器：

```python
actor.submit(request)
for _ in range(128):
    outcome = actor.step()
    if outcome.status == 'waiting':
        registry.publish(policy)          # 或 actor.cancel(outcome.request_id)
```

固定验收场景为种子 24、8 个采样端、每端 128 步、切换位置 `(8,24,40,56,72,88,104,120)`，共 64 次切换。`benchmarks/switching.py` 同时运行生产路径和 `direct_reference_episode`：后者在每次切换时用 `arl.fragments.replay` 完整重读前缀。执行：

```sh
make check-switch     # 9 个切换契约/数值/失败/随机边界测试
make verify-switch    # 全量核对、一次更新，并写 artifacts/switching_report.json
make bench-switch     # 五轮配对计时与 tracemalloc 峰值对比
```

本机当前报告中，8 个端的动作字段、事件和段记录与完整前缀参照完全一致，行为对数概率最大误差为 `0.0`（限制 `1e-12`）；逐策略来源重放最大误差为 `0.0`。8 个端共 1024 个转移的聚合梯度与参照误差为 `0.0`，固定目标/优势的中心差分（`eps=1e-5`）最大梯度误差约 `3.99e-10`（限制 `1e-9`）；一次动量更新后的参数与参照及手算动量均完全一致。五轮中位耗时生产路径约 `3.26 ms`、直接完整前缀参照约 `3.58 ms`，额外追踪峰值约 `231 KB` 对 `254 KB` 字节；脚本会在任一约束不满足时失败。跨平台浮点结果不承诺逐位相同，但脚本按上述题设阈值校验。


基准固定种子23，32个actor各16段、每段最多8步；输入先生成，学习器更新预热1轮、计时5轮取中位；tracemalloc另跑1轮，从更新开始到返回并持有结果时取峰值，含中间状态和输出，不含预生成输入、解释器底座、子进程启动与IPC。基准不能为未实现扩展提供同语义预算；扩展题需在相同机器、解释器、输入和计量范围建立自己的同语义参照，报告全部样本。容许误差应按对应题约束核查，不承诺跨平台浮点逐位相同。
