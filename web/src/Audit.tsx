import { useState } from 'react'
import { CheckCircle2, FileClock, GitCompareArrows, ListChecks } from 'lucide-react'
import { Segments } from './ui'
const old='gymnax/environments/classic_control/'
const env=old+'remus_v1.py:',base=old+'remus100_env_base1.py:',gnc='python_vehicle_simulator/lib/gnc.py:'
type Issue=[string,string,string,string,string]
const issues:Issue[]=[
  ['P0','导入环境就读取缺失的流场',env+'99-106,481-482','类定义中创建 Karmen_current，缺少 karmen_520_360.pkl 时，连静水测试都无法启动。','flow.py 在运行时生成或读取 NPZ，再把 FlowField 传给环境。旧 pickle 只从指定路径读取。'],
  ['P0','舵角指令大了约 19 倍',env+'520-523\n'+base+'92-96,220-235','旧动作映射输出 [−10, 10] rad，物理限幅只有 ±30°。网络输出稍大，舵面便会饱和。','env.py 的 action_to_control 将归一化动作直接映射到 ±π/6，推进器单独映射至 0–600 RPM。'],
  ['P0','执行器积分后越界',base+'338-348','限制输入指令后，更新出来的执行器状态仍可能超出物理范围。','dynamics.py 在子步积分后再次限幅，分别约束两片舵面和实际转速。'],
  ['P0','自动重置调用已移除的 API','gymnax/environments/environment.py:48','JAX 0.6+ 已移除 jax.tree_map，旧环境在切换状态时报错。','env.py 用 jax.tree.map 在状态树上逐叶选择，两个分支保持相同形状和类型。'],
  ['P0','state_space() 构造失败',env+'1237-1255','标量和不同长度的向量混在同一个数组中，无法构成矩形张量。','env.py 用 EnvState 分字段保存状态，get_obs 单独拼接固定的 22 维观测。'],
  ['P0','PID 在 JIT 内写实例属性',base+'451-497','积分误差保存在 self 上。编译和并行采样后，实例写入不能可靠地代表每条轨迹的历史。','pid.py 为每个环境显式传入、返回 PID 状态，用 vmap 隔离不同回合。'],
  ['P0','几何对象原地写入 JAX 数组','gym_dockauv/objects/shape.py:75-76,260-262,370-390','位置和半径使用切片赋值，在不可变数组上直接报错。','radar.py 使用向量化几何函数。环境按圆心距离计算碰撞，无需逐个改写障碍物。'],
  ['P1','两次自动重置覆盖终止观测','gymnax/environments/environment.py:44-52\nstoix/utils/make_env.py:92-98','Gymnax 先选择重置状态，Stoix 又包了一层 AutoReset。超时时，Critic 可能读到下一回合的起点。','env.py 只重置一次，先保存 terminal_obs。ppo.py 用它估计超时末值，在回合边界截断 GAE。'],
  ['P1','Critic 梯度受价值裁剪限制','stoix/systems/ppo/ff_ppo_continuous.py:175-177\nstoix/utils/loss.py:71-76\nppo_continuous_action.py:99,409-418','高回报下固定 v_clip = 0.2 会限制价值更新。旧训练记录中 vloss 从 855 降到 0.0000，单凭这个数无法判断策略是否收敛。','ppo.py 将奖励缩放与价值裁剪分开配置。实验使用 reward_scale = 0.02、clip_vloss = false，同时观察回报、成功率和 KL。'],
  ['P1','Tzyx 在俯仰极限附近发散',gnc+'111-118','cos θ 接近零时，数组除法可能产生非有限值，Python 异常处理捕获不到。','gnc.py 给分母设置保留符号的最小绝对值，环境另行判定姿态超限。'],
  ['P1','洋流查表回绕到对岸',env+'155-161','逐轴求和是 O(N) 扫描。坐标落在网格下界外时 ind = −1，读到另一侧的海流。','flow.py 直接计算网格坐标，钳位空间边界，再做双线性插值。只有时间轴周期回绕。'],
  ['P1','关闭洋流后仍在采样',env+'215-217,235-240,496-498,570','current_on 虽然存进了对象，速度计算却没有使用它，静水对照会受影响。','env.py 在观测状态时按开关把流速倍率置零，重置和每一步共用同一路径。'],
  ['P1','横流阻力循环展开 21 次',gnc+'220-249','crossFlowDrag 在 Python 中逐段积分，追踪时重复展开相同计算。','gnc.py 一次数组运算求出 21 个截面的力和力矩，再沿截面轴求和。'],
  ['P1','俯仰奖励算完后丢失',env+'791-793,924-926','last_reward_arr_1 没有进入总奖励，调高俯仰权重也不会改变回报。','env.py 将 pitch_error 放回 reward_terms，逐项求和并随轨迹导出。'],
  ['P1','距离观测提前饱和',env+'1073-1075','obs_0 在取对数前先把距离乘以 0.5，接近目标时过早丢失分辨率。','env.py 去掉 0.5 倍偏移，对数输入设下界，按目标容差和最大距离归一化。'],
  ['P1','时变洋流与碰撞判定缺失',env+'164-176,235-236,1146-1159','旧实现固定时间输入，终止条件里的碰撞项始终为 False。','flow.py 按物理时间插值相邻帧，env.py 检查圆柱安全半径并导出独立的碰撞原因码。'],
  ['P2','仓库内拷贝三套框架','gymnax/ · 56 文件\nstoix/ · 202 文件\nstable_baselines3/ · 65 文件\nrequirements.txt:1-35','依赖清单仍包含旧版 Gym、SB3 和文档工具，难以从中还原当时的 JAX 训练环境。','pyproject.toml 声明运行依赖。环境、训练与基准在 remus_jax 内独立实现。'],
  ['P2','共享工具改写影响 NumPy 路径',gnc+'69-70','共享函数改用 JAX 的 .at 更新后，原先的 NumPy 调用路径无法继续按原样工作。','_numpy_reference.py 独立保留双精度对照器，benchmark.py 用同一组输入逐项比较。'],
]
const evolution=[
 ['状态与随机数','函数式环境与可变 PID 并存','不可变 PyTree，显式传入状态和独立密钥'],
 ['动力学','手写 Fossen，五子步积分','保留积分顺序，横流阻力向量化，独立 NumPy 验真'],
 ['海流与几何','启动时读取固定 pickle，最近格点查表','D2Q9 LBM、NPZ 缓存、时空插值、圆柱碰撞'],
 ['训练与重置','Gymnax 与 Stoix 两层重置','一次重置保留终止观测，JIT 编译采样、GAE 和 PPO 更新'],
 ['评估与复现','控制器和训练脚本分别记录','同批起终点配对评估，分离编译计时，导出轨迹和奖励明细'],
]
export function Audit(){
  const [filter,set]=useState('全部')
  const list=issues.filter(([level])=>filter==='全部'||filter===level)
  return <div className="stack audit">
    <div className="pagebar"><h2><FileClock/>2024 旧工程审计与重构复盘</h2><code>daihuiao/gym_dockauv　/　e611(copy)_jax</code></div>
    <div className="highlights">{[
      ['128 组对照，最大误差 0.0','旧版手写的 6-DOF Fossen 动力学在 128 组双精度对照中逐项相符。这里记录的是当年的迁移核对，基准页另列本次单精度结果。'],
      ['五个子步，状态有据可查','当时已用 lax.fori_loop 完成五子步积分，用 flax.struct.dataclass 保存不可变状态。主路径没有发现 PRNGKey 复用。'],
      ['一次改写修掉了跨步计分','原 NumPy 版 gym_dockauv/envs/docking3d_remus.py:723-738 会重复累加前一步奖励。改成每步重算各项后，这个问题也随之消失。'],
    ].map(([a,b])=><section className="panel" key={a}><h3><CheckCircle2 size={17}/>{a}</h3><p>{b}</p></section>)}</div>
    <section className="panel"><div className="bar"><h2><ListChecks/>问题修复账本 <small>{list.length} 项</small></h2><Segments value={filter} change={set} values={['全部','P0','P1','P2']}/></div>
      <div className="scroll"><table><thead><tr><th>级别</th><th>旧版问题与出处</th><th>影响</th><th>remus-jax 的处理</th></tr></thead>
        <tbody>{list.map(([level,title,path,reason,fix])=><tr key={title}><td><b className={level==='P0'?'coral':level==='P1'?'gold':'cyan'}>{level}</b></td><td><strong>{title}</strong><code>{path}</code></td><td>{reason}</td><td>{fix}</td></tr>)}</tbody></table></div>
    </section>
    <section className="panel"><div className="bar"><h2><GitCompareArrows/>架构演进</h2></div>
      <div className="scroll"><table><thead><tr><th>模块</th><th>2024 · gym_dockauv</th><th>2026 · remus-jax</th></tr></thead><tbody>{evolution.map(row=><tr key={row[0]}>{row.map(v=><td key={v}>{v}</td>)}</tr>)}</tbody></table></div>
    </section>
  </div>
}
