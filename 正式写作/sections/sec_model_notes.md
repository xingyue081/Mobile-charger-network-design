# Model 注释

从 `正式写作/sections/sec_model.tex` 移出。`% !TEX root` 仍留在 tex 文件第一行。

短注释按原顺序排列，并记下它原来紧挨的下一行正文。整段被 `%` 注释掉的旧稿单独放在后面。

## 正文旁的注释

### section{Model}

设想一个由单一运营商通过固定充电桩和移动充电桩为电动汽车提供充电服务的城区。该区域被划分为若干区域，记为 \(i \in \mathcal I\)。固定充电桩持续为其所在区域提供服务，而移动充电桩可按日进行调配，从而在不同日期类型下为各区域补充充电容量。固定充电站的日供电能力取决于充电功率以及该站每天可用于供电的小时数。此外，我们还能够刻画这种情形：电动汽车在充满电后仍停留在充电站，即使有其他车辆在排队等候，也必须等到充电位腾出后才能恢复供电服务。我们使用每个充电器的日有效服务容量 \(v^f\)（kWh/天）来量化这些因素对可用供电能力的影响，而不是通过显式建模，因为我们关注整体的充电网络设计。


紧挨的下一行：`Consider an urban area where a single operator provides charging services for electric vehicles via fixed chargers and mobile chargers. The …`



我们考虑一种运营场景：运营商安排所有移动充电车在夜间电价较低时统一进行充电。并且我们假设可用的夜间充电时间和充电容量足以让移动充电车在次日服务开始前充满电。这些假设是合理的，因为这种运营方式不仅利用了非高峰时段的电价优势，还避免了白天为移动充电桩充电而带来的复杂的操作，这些都有助于我们提出的这个运营模式在现实中能够实现。在这些条件下，设 \(v^m\) 表示一台充满电的移动充电器在单个服务日内可向电动汽车提供的最大电量。


紧挨的下一行：`The operator schedules all mobile chargers to charge simultaneously during the night when electricity prices are lower. We also assume that …`



由于固定充电桩按区域部署，而移动充电桩则按日调度，因此我们按区域逐日衡量充电需求。设 \(\tilde d_i\) 表示区域 \(i \in \mathcal I\) 的每日随机充电需求（kWh/天），设 \(\tilde{\bm d} = (\tilde d_i)_{i \in \mathcal I}\) 表示所有区域的每日需求向量。充电需求的空间分布可能因日期类型而异。设 \(s\in\mathcal S\) 表示日期类型，其中 \(\mathcal S=\{\text{工作日},\text{周末},\text{节假日}\}\). 相同的调度策略也可适应更细分的类别，例如将有预定活动的平日与其他平日区分开来。设 \((\tilde{\bm d},s)\sim\mathbb P^\star\)，其中 \(\mathbb P^\star\) 是定义在 \(\mathbb R_+^{|\mathcal I|}\times\mathcal S\) 上的未知联合分布。


紧挨的下一行：`As fixed chargers are deployed by zone, whilst mobile chargers are scheduled on a daily basis, we measure charging demand on a daily basis b…`



运营商可根据实际服务的充电电量产生收入，每单位电量的收入为 \(p\)。运营商安装固定充电桩和购买移动充电桩的成本分别为 \(c^f\) 和 \(c^m\)。为了衡量长期部署计划的日均收入，我们将每项投资根据相应资产的预期使用寿命转换为日等效成本，并按照与充电服务日收入相同的时间尺度进行计算。


紧挨的下一行：`Operators generate revenue based on the actual amount of electricity charged, with revenue per unit of electricity denoted as \(p\). The cos…`



在长期规划阶段，运营商需确定每个区域应安装的固定充电桩数量、整个网络应采购的移动充电桩总数，以及针对每种日期类型（包括工作日、周末和节假日）应调度至各区域的移动充电桩数量。在每一天的开始，运营商知道该日的日期类型 \(s=l\)，并据此执行预先为类型 \(l\) 定义的调度计划。该日的充电需求随后在全天内逐步实现，而每个区域的总需求要到当天结束时才能知道。我们将此称为情境化移动充电桩调度策略。


紧挨的下一行：`During the long-term planning phase, the operator must determine the number of fixed chargers to be installed in each zone, the total number…`



### subsection{Charge-centrally Operation}

在集中充电模式下，移动充电桩以枢纽为停放点和补能点。移动充电桩每天从枢纽前往一个区域服务，服务结束后回到该枢纽充电。记 \(\mathcal{J}\) 为这些枢纽的候选位置集合。规划阶段，运营商决定开放哪些枢纽、每个区域由哪个枢纽服务，以及每个开放的枢纽配置多少台移动充电桩。枢纽 \(j\in\mathcal{J}\) 开放时 \(x_j=1\)，否则 \(x_j=0\)。开放枢纽 \(j\) 的固定成本为 \(f_j\)，按该枢纽的预期寿命折成日等价成本。区域 \(i\) 分配给枢纽 \(j\) 时 \(y_{ij}=1\)，否则 \(y_{ij}=0\)。每个区域至多分配给一个枢纽。没有分配给任何枢纽的区域，只由该区域的固定充电桩服务。记 \(n_i\) 为区域 \(i\) 安装的固定充电桩数量，\(m_j\) 为配置在已开放枢纽 \(j\) 上的移动充电桩数量。


紧挨的下一行：`In ‘charge-centrally’ operation, mobile chargers use depots as distribution centre and recharging stations. Each day, a mobile charger heads…`



日期类型为 \(s=l\) 的当天，运营商观察到日期类型后、在当日需求实现之前派出移动充电桩。调度把 \(z_{ijl}\) 台移动充电桩从枢纽 \(j\) 派往区域 \(i\)，\(z_{ijl}\) 为非负整数。记 \(\bm{z}_l=(z_{ijl})_{i\in\mathcal{I},\,j\in\mathcal{J}}\)。日期类型 \(l\) 一旦已知，该计划就确定下来。移动充电桩要返回枢纽，因此一次往返的成本为 \(t_{ij}=2\gamma\delta_{ij}\)，其中 \(\delta_{ij}\) 是枢纽 \(j\) 到区域 \(i\) 的单程距离，\(\gamma\) 是单位距离的运输成本。固定充电桩与派到该区域的移动充电桩合成一个日供电容量 \(v^{f}n_i+v^{m}\sum_{j\in\mathcal{J}}z_{ijl}\)。


紧挨的下一行：`On days where the date type is \(s=l\), the operator dispatches mobile chargers after observing the date type and before the day’s demand is…`



扣除摊销成本之前的日运营利润为


紧挨的下一行：`The daily operating profit before amortised costs can be expressed as:`



日运营利润为各区域实际服务的充电需求的收入，减去当天派出的全部移动充电桩的往返成本。

他等价于：


紧挨的下一行：`The daily operating profit is the revenue generated from the actual charging demand served in each zone, deducted by the round-trip costs of…`



日期类型 \(l\) 的调度要可行，枢纽 \(j\) 派出的数量不能超过 \(m_j\)，即对所有 \(j\in\mathcal{J}\) 有 \(\sum_{i\in\mathcal{I}}z_{ijl}\le m_j\)；并且只有区域 \(i\) 分配给该枢纽时才能向其派桩，即对所有区域和枢纽有 \(z_{ijl}\le M y_{ij}\)。\(M\) 是一个足够大的数。记这个可行集为 \(\mathcal{Z}_l(\bm{x},\bm{y},\bm{m})\)。每个日期类型各取一个这样的调度，合在一起为 \(\mathcal{Z}(\bm{x},\bm{y},\bm{m})=\prod_{l\in\mathcal{S}}\mathcal{Z}_l(\bm{x},\bm{y},\bm{m})\)。


紧挨的下一行：`To ensure that a scheduling of date type \(l\) is feasible, the number dispatched from depot \(j\) must not exceed \(m_j\), i.e. for all \(j…`



若 \((\tilde{\bm{d}},s)\) 的联合分布 \(\mathbb{P}^{\star}\) 已知，运营商选择枢纽、分配、移动充电桩的配置、固定充电桩的数量和调度，使扣除日等价投资后的期望运营利润最大：


紧挨的下一行：`If the joint distribution \(\mathbb{P}^{\star}\) of \((\tilde{\bm{d}},s)\) is known, the operator determines the locations of depots, the al…`



目标函数为\(\mathbb{P}^{\star}\) 下的期望运营利润减去开放枢纽、采购移动充电桩和安装固定充电桩的日成本。


紧挨的下一行：`The objective function is the expected profit under \(\mathbb{P}^{\star}\) minus the daily costs of opening depots, procuring mobile charger…`



**第8段**

（引用每个constraint说明其含义。）

区域只有在枢纽开放时才能分配给该枢纽。开放的枢纽 \(j\) 至多配置 \(M_j^m\) 台移动充电桩，这是该枢纽能够容纳的数量。区域 \(i\) 至多安装 \(\bar{n}_i\) 台固定充电桩，例如受场地或电网限制。每个日期类型的调度属于上面定义的 \(\mathcal{Z}_l\)。\(x_j\) 与 \(y_{ij}\) 为 0-1 变量，\(m_j\) 与 \(n_i\) 为非负整数。


紧挨的下一行：`**第9段**`



**第9段**


紧挨的下一行：`% 该Stochastic programming模型把 \(\mathbb{P}^{\star}\) 当作已知分布。然而在实际中运营商实际掌握的历史充电需求有限，难以确定真实的联合分布。这种情况在节假日最为明显。节假日的需求高度不确定，节假日在一年中的占比又小，因此即便观察期很…`



该Stochastic programming模型把 \(\mathbb{P}^{\star}\) 当作已知分布。然而在实际中运营商实际掌握的历史充电需求有限，难以确定真实的联合分布。这种情况在节假日最为明显。节假日的需求高度不确定，节假日在一年中的占比又小，因此即便观察期很长，节假日样本仍然远少于工作日和周末.


紧挨的下一行：`The SP model relies on the idealized assumption that the joint distribution \(\mathbb{P}^{\star }\) of \((\tilde{\bm d}, s)\) is fully known…`



We first introduce the charge-centrally operation in this section. In this operation, the government needs to decide which candidate locations to open hubs. Let $\mathcal{J}$ denote the set of candidate locations for mobile charging hubs.


紧挨的下一行：`% At the strategic level, the government must decide which hubs to open, the assignment relationships between each zone and the hubs, and th…`



At the strategic level, the government must decide which hubs to open, the assignment relationships between each zone and the hubs, and the number of mobile chargers to be deployed at each hub. If hub $j\in\mathcal{J}$ is opened, then $x_j=1$; otherwise, $x_j=0$. Opening hub $j$ incurs a fixed cost $f_j$, which is also amortized over its expected lifespan as a daily equivalent cost. If zone $i$ is assigned to hub $j$ to receive mobile charging service, then $y_{ij}=1$; otherwise, $y_{ij}=0$. Each zone is assigned to at most one hub and unassigned zones are served only by fixed chargers. Let $m_j$ denote the number of mobile chargers deployed at an opened hub $j$.


紧挨的下一行：`% At the operational level, the government determines the number $z_{ijl}\in\mathbb{Z}_+$ of mobile chargers to be dispatched from hub $j$ t…`



At the operational level, the government determines the number $z_{ijl}\in\mathbb{Z}_+$ of mobile chargers to be dispatched from hub $j$ to zone $i$ after the date type $s=l$ is observed and before demand is fulfilled. This dispatch policy is contextual: if $s=l$, then $\bm{z}(s)=\bm{z}_l$, where $\bm{z}_l=(z_{ijl})_{i\in\mathcal{I}, j\in\mathcal{J}}$. Since $\bm{z}_l$ depends only on the date type and not on the realized demand $\tilde{\bm{d}}$, it is not a recourse decision made after observing the demand. Each mobile charger is dispatched from hub $j$ to zone $i$ and returns to the hub at the end of the day, incurring a round-trip transportation cost of $t_{ij}=2\gamma\delta_{ij}$, where $\delta_{ij}$ is the one-way distance between hub $j$ and zone $i$, and $\gamma$ is the transportation cost coefficient per unit distance. Therefore, for date type $l$, the total service capacity available in zone $i$ is $v^{f}n_i + v^{m}\sum_{j\in\mathcal{J}}z_{ijl}$.


紧挨的下一行：`% Given the fixed charger deployment $\bm n$, the mobile dispatch plan $\bm z_l$ under date type $l$, and the demand realization $\tilde{\bm…`



The feasible set for the entire contextual dispatch policy can be expressed as follows:

\[

\mathcal Z(\bm x,\bm y,\bm m)

=

\prod_{l\in S}\mathcal Z_l(\bm x,\bm y,\bm m).

\]


紧挨的下一行：`% We first consider the ideal case where the joint distribution $\mathbb{P}^{\star}$ is known. The charge-centrally optimization problem is …`



The objective function consists of two parts. The first three terms represent investment costs at the strategic level. The first term is the cost of opening hubs, the second term is the procurement cost of mobile chargers, and the third term is the installation cost of fixed chargers. The final term is the expected daily operating profit.


紧挨的下一行：`% The first constraint ensures that only opened hubs can be assigned zones. The second constraint ensures that each zone is assigned to at m…`



The first constraint ensures that only opened hubs can be assigned zones. The second constraint ensures that each zone is assigned to at most one hub and unassigned zones are served only by fixed chargers. The third constraint ensures that only opened hubs can be deployed with mobile chargers, and the number of mobile chargers deployed does not exceed the upper bound $M_j^m$ on the number of mobile chargers that hub $j$ can accommodate. The fourth constraint ensures that the number of fixed chargers installed in zone $i$ does not exceed the upper bound $\bar n_i$ for that zone (e.g., due to site constraints or grid limitations). The fifth constraint ensures that $\bm z_l$ belongs to the previously defined feasible dispatch set $\mathcal Z_l(\bm x,\bm y,\bm m)$.


紧挨的下一行：`% The SP model relies on the idealized assumption that the joint distribution \(\mathbb{P}^{\star }\) of \((\tilde{\bm d}, s)\) is fully kno…`



The SP model relies on the idealized assumption that the joint distribution \(\mathbb{P}^{\star }\) of \((\tilde{\bm d}, s)\) is fully known. In practice, however, governments typically have limited access to historical charging demand data, making it very difficult to accurately determine the true distribution. This data scarcity problem is particularly acute during holidays (not only because charging demand on holidays is highly uncertain, but also because holidays account for a very small proportion of the annual calendar). Consequently, even over a long observation period, the historical sample of holiday data remains extremely limited compared to workdays and weekends. To address this challenge, we employ a distributionally robust optimization (DRO) method, which aims to maximize the worst-case expected profit. Specifically, we draw on the framework proposed by Zhang et al. (2026). We first use historical data samples to estimate the support of demand and then construct an ambiguity set around the conditional empirical distribution within that support.


紧挨的下一行：`%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%DRO model-修改后%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%`



**DRO model-修改后**

**第 11 段**


紧挨的下一行：`% 我们以天为单位组织历史需求数据。设 \(\{\hat{\bm d}^t\}_{t=1}^N\) 为 \(N\) 天的历史需求样本，其中 \(\hat{\bm d}^t\) 包含第 \(t\) 天所有分区的充电需求。我们假设不同日期的需求向量相互独立。同一天各分区的需求保留在同…`



我们以天为单位组织历史需求数据。设 \(\{\hat{\bm d}^t\}_{t=1}^N\) 为 \(N\) 天的历史需求样本，其中 \(\hat{\bm d}^t\) 包含第 \(t\) 天所有分区的充电需求。我们假设不同日期的需求向量相互独立。同一天各分区的需求保留在同一个向量中，以便刻画它们的共同变化。记第 \(t\) 天的日期类型为 \(s_t\)，将所有满足 \(s_t=l\) 的日期归入 \(\mathcal T_l\)。该类日期共有 \(N_l\) 个观测，我们以其在全部观测中的占比 \(q_l=N_l/N\) 估计这一日期类型的发生概率。


紧挨的下一行：`We organise historical demand data on a daily basis. Let \(\{\hat{\bm d}^t\}_{t=1}^N\) denote a sample of historical demand data covering \(…`



**第 12 段**


紧挨的下一行：`% 我们合并全部 \(N\) 个需求向量，为各日期类型估计一个共同的椭球支撑。支撑需要描述哪些分区需求水平可能在同一天出现。样本协方差矩阵的非对角元素反映不同分区需求的共同变化，这些协方差与各分区的需求方差共同决定椭球的方向和形状。合并样本可以为估计这种整体空间相关结构提供更多观…`



我们合并全部 \(N\) 个需求向量，为各日期类型估计一个共同的椭球支撑。支撑需要描述哪些分区需求水平可能在同一天出现。样本协方差矩阵的非对角元素反映不同分区需求的共同变化，这些协方差与各分区的需求方差共同决定椭球的方向和形状。合并样本可以为估计这种整体空间相关结构提供更多观测。分类型估计在假日尤其受限。由 \(N_l\) 个观测得到的样本协方差矩阵的秩最多为 \(N_l-1\)，因此，当假日样本数少于分区数时，单独估计的协方差矩阵必然奇异。各日期类型的条件经验分布仍保留该类日期特有的需求水平和空间分布特征，各自的 Wasserstein 半径则控制这些历史需求情景周围允许的扰动幅度。合并后的样本均值 \(\hat{\bm\mu}\) 和样本协方差矩阵 \(\hat\Sigma\) 按下式计算。


紧挨的下一行：`Following Zhang et al., we use a Mahalanobis ellipsoid to estimate the demand support. This method utilises a sample covariance matrix to ch…`



**DRO model-修改后**

**DRO model-修改前**

Let $\{\hat{\bm d}^t\}_{t=1}^N$ denote the historical demand samples for $N$ days, where $\hat{\bm d}^t=(\hat d^t_i)_{i\in\mathcal I}\in\mathbb R_+^{|\mathcal I|}$ represents the daily charging demand for each zone on day $t$, and assume that the observations for each day are independent. Let the date type for day $t$ be $s_t\in\mathcal S$. Let $\mathcal T_l:=\{t\in\{1,\dots,N\}: s_t = l\}$ be the set of day indices corresponding to date type $l$. Then $\{\hat{\bm d}^t\}_{t \in \mathcal T_l}$ constitutes the demand samples belonging to date type $l$, $N_l := |\mathcal T_l|$ is its cardinality, and $q_l := N_l/N$ is used to estimate the probability of occurrence of date type $l$.


紧挨的下一行：`% We construct the support using all $N$ historical demand vectors, meaning that all date types share a common support set. This design is m…`



### subsection{Charge-locally operation}

本节省略与集中补能模式相同的建模内容。在就地补能模式下，移动充电桩完成当天的服务后，在当天服务的分区内使用第三方公共充电桩补能。运营商需要决定两项长期投资：在每个分区 \(i\in\mathcal I\) 安装多少台固定充电桩 \(n_i\)，以及为整个网络采购多少台移动充电桩 \(m\)。车队规模 \(m\) 为非负整数，且不超过上界 \(\bar m\)。在日期类型 \(l\) 已知、当日需求尚未实现时，运营商按照该日期类型的部署计划向分区 \(i\) 派遣 \(z_{il}\) 台移动充电桩。由于就地补能模式没有枢纽可存放闲置设备，运营商在每种日期类型下都将全部 \(m\) 台移动充电桩派往各分区，即 \(\sum_{i\in\mathcal I}z_{il}=m,\quad\forall l\in\mathcal S\)。


紧挨的下一行：`This section omits the modelling details that are identical to those in the ‘charge-centrally’ operation. In ‘charge-locally’ operation, aft…`



在各区域内，固定充电桩优先服务。只有当区域 \(i\) 的需求超过固定充电桩的日服务容量 \(v^f n_i\) 时，移动充电桩才服务剩余需求。因此，移动充电桩的实际供电量为 \(\min\{(\tilde d_i-v^{f}n_i)^+,\,v^{m}z_{il}\}\)。由于在该模式下，移动充电桩使用第三方公共充电桩补能，而第三方公共充电桩除收取电费外，还收取充电服务费。集中补能模式下，运营商则无需支付这项服务费。模型按移动充电桩实际为用户服务的电量计补能服务费，每千瓦时费率为 \(g\)，其中 \(0\le g\le p\)，它代表了本地充电相较于集中充电的超出的充电成本。扣除跨区调动成本之前，日运营利润等于两类充电桩实际供电所获得的收入，减去移动充电桩就地补能产生的服务费。各区域的实际服务的充电需求等于区域的需求减去未满足的需求，因此日运营利润为


紧挨的下一行：`Within each zone, fixed chargers are prioritised to meet charging demand. Only when the demand in zone \(i\) exceeds the daily supply capaci…`



完成当天的服务并就地补能后，运营商按第二天的部署计划调动移动充电桩。若相邻两天的日期类型由 \(k\) 变为 \(l\)，且 \(k\ne l\)，则 \(w_{ii'kl}\in\mathbb Z_+\) 表示从区域 \(i\) 分配到区域 \(i'\) 的移动充电桩台数。其中，\(i'=i\) 表示设备留在原区域。若 \(k=l\)，两天的部署相同，设备留在原区域。运营商根据两天的部署 \(\bm z_k\) 和 \(\bm z_l\) 制定调动计划，实际发生的充电需求不影响这一计划。将一台移动充电桩从区域 \(i\) 调往区域 \(i'\) 的成本按单程距离 \(\delta_{ii'}\) 计算，单位距离成本为 \(\gamma\)。令 \(q_{kl}\) 表示前一天为日期类型 \(k\)、当天为日期类型 \(l\) 的联合概率。我们用训练期内相邻两天出现这一转移的频率估计 \(q_{kl}\)。将各类日期类型切换的调动成本按 \(q_{kl}\) 加权，得到长期日均调动成本


紧挨的下一行：`After completing the day’s services and local recharging, the operator relocates the mobile chargers in accordance with the deployment plan …`



目标函数的前两项分别扣除固定充电桩的等价日安装成本和移动充电桩的等价日采购成本。第三项对充电需求和日期类型取期望，得到日运营利润。最后一项扣除长期日均调动成本，该成本与实际发生的充电需求无关。


紧挨的下一行：`The first two terms of the objective function deduct the equivalent daily installation cost of fixed chargers and the equivalent daily procu…`



真实联合分布未知时，就地补能模式使用与集中补能模式相同的歧义集 \(\mathcal A\)，并沿用 \(\mathrm{SP\text{-}L}\) 的决策变量和约束。对于给定的配置和部署，模型取 \(\mathcal A\) 中各分布下的最坏期望日运营利润。长期日均调动成本由固定的 \(q_{kl}\) 和调动计划计算，直接从目标函数中扣除。分布鲁棒模型为


紧挨的下一行：`Similarly, we formulate a DRO model for the “charge-locally” operation using the same ambiguity set \(\mathcal A\) as in the charge-centrall…`



We now introduce the charge-locally operation. For brevity, we omit the modeling components that remain unchanged from the charge-centrally operation and highlight only the differences below. Under the charge-locally operation, there are no hubs, and mobile chargers replenish their batteries locally within the zones they serve. At the strategic level, in addition to determining the number of fixed chargers $n_i$ in each zone $i\in\mathcal I$, the government decides on the total number of mobile chargers $m\in\mathbb Z_+$, subject to an upper bound $\bar m$. At the operational level, the government determines the number of mobile chargers $z_{il}\in\mathbb Z_+$ dispatched to each zone $i$ after observing the date type $l$ but prior to the realization of demand. Because there are no hubs to store idle mobile chargers, we assume that all of the mobile chargers are deployed across the zones under every date type: $\sum_{i\in\mathcal I}z_{il}=m,\qquad\forall l\in\mathcal S$.


紧挨的下一行：`% We assume that fixed chargers are prioritized to serve charging demand, while mobile chargers only cover the residual demand exceeding the…`



% 对固定的 $(\bm n,\bm z_l)$，zone $i$ 的利润关于 $\tilde d_i$ 是分段线性凹函数，在 $v^{f}n_i$ 与 $v^{f}n_i+v^{m}z_{il}$ 处有两个拐点，三段的斜率依次为 $p$、$p-g$ 与 $-b$。与 charge-centrally operation 的两段结构相比，多出的一段来自 mobile chargers 的增量补能成本。


紧挨的下一行：`% After completing daily service and recharging themselves locally, the mobile chargers are repositioned across zones according to the deplo…`



After completing daily service and recharging themselves locally, the mobile chargers are repositioned across zones according to the deployment plan for the next day. When the date type transitions from $k$ to $l$ ($k\ne l$), let $w_{ii'kl}\in\mathbb Z_+$ denote the number of mobile chargers repositioned from zone $i$ to zone $i'$, where $i'=i$ indicates that the mobile chargers remain stationed in their current zone. If $k=l$, the deployment plans for both days are identical, so no repositioning is required. Notice that $w_{ii'kl}$ is determined solely by $\bm z_k$ and $\bm z_l$ and is likewise independent of demand realizations.


紧挨的下一行：`% Repositioning 按 zone--zone 单程距离 $\delta_{ii'}$ 计费，$\gamma$ 为单位距离成本系数。令 $q_{kl}$ 为前一天 date type 为 $k$、当天为 $l$ 的联合概率，由训练期相邻两天的转移频率估计。若先有条件转移…`



Repositioning 按 zone--zone 单程距离 $\delta_{ii'}$ 计费，$\gamma$ 为单位距离成本系数。令 $q_{kl}$ 为前一天 date type 为 $k$、当天为 $l$ 的联合概率，由训练期相邻两天的转移频率估计。若先有条件转移概率 $P_{kl}$，则 $q_{kl}=q_kP_{kl}$。长期日均 repositioning cost 为 $\sum_{k\in\mathcal S}\sum_{l\in\mathcal S,\,l\ne k} q_{kl}\sum_{i\in\mathcal I}\sum_{i'\in\mathcal I}\gamma\delta_{ii'}w_{ii'kl}$.


紧挨的下一行：`% Repositioning costs are charged based on the one-way distance $\delta_{ii'}$ between zones, where $\gamma$ denotes the unit distance cost.…`



Repositioning costs are charged based on the one-way distance $\delta_{ii'}$ between zones, where $\gamma$ denotes the unit distance cost. Let $q_{kl}$ denote the joint probability that the date type is $k$ on the preceding day and $l$ on the current day, which is estimated from the empirical transition frequencies between consecutive days during the training period. If the conditional transition probabilities $P_{kl}$ are given, then $q_{kl}=q_kP_{kl}$. The long-run average daily repositioning cost is thus given by the $q_{kl}$-weighted sum of the transition transportation costs:

\[

\sum_{k\in\mathcal S}\sum_{l\in\mathcal S,\,l\ne k}

q_{kl}\sum_{i\in\mathcal I}\sum_{i'\in\mathcal I}\gamma\delta_{ii'}w_{ii'kl}.

\]

For each $k\neq l$, the inner summation over $i$ and $i'$ represents the total transportation cost of repositioning the fleet from deployment $\bm z_k$ to $\bm z_l$, and $q_{kl}$ serves as the probability weight for this transition. Because this cost depends solely on the date type transitions and the repositioning decisions $\bm w$—and is independent of the demand distribution—we treat $q_{kl}$ as a fixed parameter rather than including it in the ambiguity set.


紧挨的下一行：`% When the true distribution $\mathbb{P}^{\star}$ is known, the charge-locally problem can be formulated as the following stochastic program…`



In the objective function, the first two terms represent the installation cost of fixed chargers and the procurement cost of mobile chargers, respectively. The third term represents the expected daily operational profit; and the last term corresponds to the long-run average daily repositioning cost derived above. And this repositioning cost does not vary with demand realizations.


紧挨的下一行：`% The first constraint corresponds to Equation~\eqref{eq:local-all-deployed}, ensuring that all $m$ mobile chargers are deployed across the …`



The first set of equations ensures that all mobile chargers deployed in zone $i$ under date type $k$ are assigned to destination zones, whereas the second set ensures that the total number of mobile chargers arriving at zone $i'$ matches its required deployment under date type $l$. Summing either set of equations over all zones and applying the first constraint confirms that both the total outflow and total inflow equal $m$ for every transition $k\neq l$. The subsequent two inequalities impose upper bounds $\bar n_i$ on the number of fixed chargers in zone $i$ and $\bar m$ on the total amount of mobile chargers, respectively. Finally, the decision variables $n_i$, $m$, $z_{il}$, and $w_{ii'kl}$ are non-negative integers.


紧挨的下一行：`% The distributionally robust optimization model of charge-locally operation defines on the same ambiguity set $\mathcal{A}$ and retains the…`



## 整段注释掉的旧稿

### 旧稿 1（位于 subsection{Charge-centrally Operation} 附近）

这段注释之后的下一行正文：`% Given the fixed charger deployment $\bm n$, the mobile dispatch plan $\bm z_l$ under date type $l$, and the demand realization $\tilde{\bm…`

```latex
Given the fixed charger deployment $\bm n$, the mobile dispatch plan $\bm z_l$ under date type $l$, and the demand realization $\tilde{\bm{d}}$, the government's daily profit can be written as
\[
\begin{aligned}
\pi^C(\bm n,\bm z_l,\tilde{\bm{d}})
=
&
\sum_{i\in \mathcal{I}}
p
\min\left\{
\tilde{d}_i,\,
v^{f} n_i+v^{m}\sum_{j\in J}z_{ijl}
\right\}
-
\sum_{i\in \mathcal{I}}\sum_{j\in J}t_{ij}z_{ijl}.
\end{aligned}
\]
% \[
% \begin{aligned}
% \pi^C(\bm n,\bm z_l,\tilde{\bm{d}})
% =
% &
% \sum_{i\in \mathcal{I}}
% p
% \min\left\{
% \tilde{d}_i,\,
% v^{f} n_i+v^{m}\sum_{j\in J}z_{ijl}
% \right\}
% -
% \sum_{i\in \mathcal{I}}
% b
% \left(
% \tilde{d}_i- v^{f} n_i - v^{m}\sum_{j\in J}z_{ijl}
% \right)^+
% \\
% &
% -
% \sum_{i\in \mathcal{I}}\sum_{j\in J}t_{ij}z_{ijl}.
% \end{aligned}
% \]
Equivalently, it can be expressed as
\[
\begin{aligned}
\pi^C(\bm n,\bm z_l,\tilde{\bm{d}})
=
&
\sum_{i\in \mathcal{I}}p \tilde{d}_i
-
\sum_{i\in \mathcal{I}}
p
\left(
\tilde{d}_i- v^{f} n_i - v^{m}\sum_{j\in J}z_{ijl}
\right)^+
-
\sum_{i\in \mathcal{I}}\sum_{j\in J}t_{ij}z_{ijl}.
\end{aligned}
\]
% \[
% \begin{aligned}
% \pi^C(\bm n,\bm z_l,\tilde{\bm{d}})
% =
% &
% \sum_{i\in \mathcal{I}}p \tilde{d}_i
% -
% \sum_{i\in \mathcal{I}}
% (p+b)
% \left(
% \tilde{d}_i- v^{f} n_i - v^{m}\sum_{j\in J}z_{ijl}
% \right)^+
% -
% \sum_{i\in \mathcal{I}}\sum_{j\in J}t_{ij}z_{ijl}.
% \end{aligned}
% \]
```

### 旧稿 2（位于 subsection{Charge-centrally Operation} 附近）

这段注释之后的下一行正文：`% The feasible set for the entire contextual dispatch policy can be expressed as follows:`

```latex
Given the fixed charger deployment $\bm n$, the mobile dispatch plan $\bm z_l$ under date type $l$, and the demand realization $\tilde{\bm{d}}$, the government's daily profit can be denoted as
\[
\mathcal Z_l(\bm x,\bm y,\bm m)
=
\left\{
\bm z_l\in \mathbb Z_+^{|I|\times |J|}
\;\middle|\;
\begin{array}{ll}
\displaystyle \sum_{i\in I} z_{ijl}\le m_j,
& \forall j\in J,\\[0.6em]
z_{ijl}\le M y_{ij},
& \forall i\in I,\ j\in J
\end{array}
\right\}.
\]
The first constraint ensures that the total number of mobile chargers dispatched from hub $j$ does not exceed the number of mobile chargers deployed at that hub. The second constraint ensures that hub $j$ can dispatch mobile chargers to zone $i$ only if zone $i$ is assigned to hub $j$.
```

### 旧稿 3（位于 subsection{Charge-centrally Operation} 附近）

这段注释之后的下一行正文：`% The objective function consists of two parts. The first three terms represent investment costs at the strategic level. The first term is t…`

```latex
We first consider the ideal case where the joint distribution $\mathbb{P}^{\star}$ is known. The charge-centrally optimization problem is formulated as the following stochastic programming (SP) model:
\begin{equation}
\tag{SP}
\label{model:sp}
\begin{aligned}
\max_{\bm x,\bm y,\bm m,\bm n,\bm z}\quad
& -\sum_{j\in J}f_jx_j
-c^m\sum_{j\in J}m_j
-c^f\sum_{i\in I}n_i
+\mathbb E_{\mathbb{P}^{\star}}\Big[\pi^C(\bm n,\bm z_s,\tilde{\bm{d}})\Big]\\[0.4em]
\mathrm{s.t.}\quad
& y_{ij}\le x_j,
&& \forall i\in I,\ j\in J,\\
& \sum_{j\in J}y_{ij}\le 1,
&& \forall i\in I,\\
& 0\le m_j\le M_j^m x_j,
&& \forall j\in J,\\
& 0\le n_i\le \bar n_i,
&& \forall i\in I,\\
& \bm z_l\in\mathcal Z_l(\bm x,\bm y,\bm m),
&& \forall l\in S,\\
& x_j,\,y_{ij}\in\{0,1\},\ m_j,\,n_i\in\mathbb Z_+,
&& \forall i\in I,\ j\in J.
\end{aligned}
\end{equation}
```

### 旧稿 4（位于 subsection{Charge-centrally Operation} 附近）

这段注释之后的下一行正文：`% The radius $r$ of the Mahalanobis ellipsoid is calibrated using bootstrap sampling. For each bootstrap sample, the mean and covariance are…`

```latex
We construct the support using all $N$ historical demand vectors, meaning that all date types share a common support set. This design is motivated by two considerations. First, the support primarily captures the spatial correlation structure of demand across different zones, and pooling samples across all date types allows for a more reliable identification of this structure. Second, because holidays account for a small fraction of the calendar, the holiday sample size $N_{\mathrm{holiday}}$ is typically much smaller than the number of zones $\vert{}\mathcal I\vert{}$. Since a sample covariance matrix computed from $N_{l}$ observations has a rank of at most $N_l - 1$, estimating the covariance matrix separately for holidays would inevitably result in singularity. In contrast, variations in demand levels across different date types are captured by their respective conditional empirical distributions and Wasserstein radii, as detailed below. Specifically, the pooled sample mean and sample covariance matrix are given by
\begin{equation}
\hat{\bm\mu}=\frac1N\sum_{t=1}^N\hat{\bm d}^t,\qquad
\hat\Sigma=\frac1{N-1}\sum_{t=1}^N(\hat{\bm d}^t-\hat{\bm\mu})(\hat{\bm d}^t-\hat{\bm\mu})^\top.
\label{eq:pooled-moments}
\end{equation}
```

### 旧稿 5（位于 subsection{Charge-centrally Operation} 附近）

这段注释之后的下一行正文：`% The charging demand must be non-negative; therefore, we define the support as the intersection of the ellipsoid and the non-negative quadr…`

```latex
The radius $r$ of the Mahalanobis ellipsoid is calibrated using bootstrap sampling. For each bootstrap sample, the mean and covariance are calculated, and the squared Mahalanobis distance from all samples to that mean is computed. The $(1-\gamma_N)$-percentile of these distances is taken to obtain $r_b^2$. Then, the $(1-\hat\gamma)$ percentile of $\{r_b^2\}_{b=1}^B$ is taken to obtain $r^2$. Here, $\gamma_N$ is the target coverage gap, and $\hat\gamma$ is the confidence gap. Thus, with at least $1-\hat\gamma$ confidence, the ellipsoid
\begin{equation}
\mathcal E:=\Big\{\tilde{\bm d}\in\mathbb R^{|\mathcal I|}:
(\tilde{\bm d}-\hat{\bm\mu})^\top\tilde\Sigma^{-1}(\tilde{\bm d}-\hat{\bm\mu})\le r^2\Big\}
\label{eq:ellipsoid}
\end{equation}
covers at least $1-\gamma_N$ of the probability mass of the marginal distribution of $\tilde{\bm d}$ with a confidence level of at least $1-\hat\gamma$.
```

### 旧稿 6（位于 subsection{Charge-centrally Operation} 附近）

这段注释之后的下一行正文：`% For each $l\in\mathcal S$, the ambiguity set is defined on the support $\Omega$, and thus only the samples in $\mathcal T_l$ that fall int…`

```latex
The charging demand must be non-negative; therefore, we define the support as the intersection of the ellipsoid and the non-negative quadrant:
\begin{equation}
\Omega:=\mathcal E\cap\mathbb R_+^{|\mathcal I|}.
\label{eq:support}
\end{equation}
```

### 旧稿 7（位于 subsection{Charge-centrally Operation} 附近）

这段注释之后的下一行正文：`% Given a radius $\epsilon_l\ge0$, the ambiguity set for date type $l$ is defined as the type-$\infty$ Wasserstein ball centered at $\hat{\m…`

```latex
For each $l\in\mathcal S$, the ambiguity set is defined on the support $\Omega$, and thus only the samples in $\mathcal T_l$ that fall into $\Omega$ are used to construct the conditional empirical distribution:
\begin{equation}
\mathcal T_{l,\Omega}:=\{t\in\mathcal T_l:\hat{\bm d}^t\in\Omega\},\qquad
N_{l,\Omega}:=|\mathcal T_{l,\Omega}|,\qquad
\hat{\mathbb P}_{l,\Omega}:=\frac{1}{N_{l,\Omega}}\sum_{t\in\mathcal T_{l,\Omega}}\delta_{\hat{\bm d}^t},
\label{eq:conditional-empirical}
\end{equation}
where $\delta_{\bm d}$ denotes the Dirac measure, and we assume that $N_{l,\Omega}\ge1$。
```

### 旧稿 8（位于 subsection{Charge-centrally Operation} 附近）

这段注释之后的下一行正文：`% The ambiguity set can be expressed as follows:`

```latex
Given a radius $\epsilon_l\ge0$, the ambiguity set for date type $l$ is defined as the type-$\infty$ Wasserstein ball centered at $\hat{\mathbb P}_{l,\Omega}$ and supported on $\Omega$:
\begin{equation}
\mathcal A_l=\Big\{\mathbb P_l\in\mathcal P(\Omega):W_\infty(\mathbb P_l,\hat{\mathbb P}_{l,\Omega})\le\epsilon_l\Big\},
\label{eq:wasserstein-ball}
\end{equation}
where $\mathbb P_l$ denotes a candidate conditional distribution of $\tilde{\bm d}$ given $s=l$, and $\mathcal P(\Omega)$ represents the set of all probability distributions supported on $\Omega$. Here, the type-$\infty$ Wasserstein distance $W_\infty$ is induced by the $\ell_\infty$-norm ground metric, defined as
\[
W_\infty(\mathbb P_l,\hat{\mathbb P}_{l,\Omega})
=\inf_{\Pi}\ \Pi\text{-}\operatorname*{ess\,sup}\|\tilde{\bm d}-\bm d'\|_\infty,
\]
where the infimum is taken over all joint distributions $\Pi$ with marginals $\mathbb P_l$ and $\hat{\mathbb P}_{l,\Omega}$. Intuitively, $\mathbb P_l\in\mathcal A_l$ holds if and only if the probability mass carried by each historical sample can be transported within $\Omega$ to an $\ell_\infty$-neighborhood of radius $\epsilon_l$ centered at that sample. From an operational perspective, $\epsilon_l$ represents the maximum allowable deviation (in kWh) of each zone's daily demand from the historical observations. We adopt $W_\infty$ because it provides sample-wise local robustness and reduces to sample average approximation (SAA) when $\epsilon_l=0$. Moreover, using the $\ell_\infty$-norm ensures that each local neighborhood forms a hyperrectangle (box), whose intersection with the ellipsoidal support admits a tractable second-order cone (SOC) representation. Finally, we allow $\epsilon_l$ to vary across date types: since holidays have fewer historical samples, their empirical distributions may exhibit larger deviations from the true distribution, thus requiring a larger Wasserstein radius. The specific calibration procedure for $\epsilon_l$ is detailed later.
```

### 旧稿 9（位于 subsection{Charge-centrally Operation} 附近）

这段注释之后的下一行正文：`% The distributionally robust optimization (DRO) model is formulated as follows:`

```latex
The ambiguity set can be expressed as follows:
\begin{equation}
\mathcal A=\Big\{\mathbb P\in\mathcal P(\Omega\times\mathcal S):\
\mathbb P(s=l)=q_l,\ \
\mathbb P_{\tilde{\bm d}\mid s=l}\in\mathcal A_l,\ \ \forall l\in\mathcal S\Big\}.
\label{eq:ambiguity-set}
\end{equation}
```

### 旧稿 10（位于 subsection{Charge-centrally Operation} 附近）

这段注释之后的下一行正文：`\subsection{Charge-locally operation}`

```latex
The distributionally robust optimization (DRO) model is formulated as follows:
\begin{equation}
\tag{DRO}
\label{model:dro}
\begin{aligned}
\max_{\bm x,\bm y,\bm m,\bm n,\bm z}\quad
& -\sum_{j\in\mathcal J}f_jx_j-c^m\sum_{j\in\mathcal J}m_j-c^f\sum_{i\in\mathcal I}n_i
+\inf_{\mathbb P\in\mathcal A}\mathbb E_{\mathbb P}\Big[\pi^C(\bm n,\bm z_s,\tilde{\bm d})\Big]\\
\mathrm{s.t.}\quad
& \text{constraint from (SP) 。}
\end{aligned}
\end{equation}
When $\epsilon_l=0$ ，$\mathcal A_l$ reduces to the singleton $\{\hat{\mathbb P}_{l,\Omega}\}$，and the model degenerates into an SAA model with sample weights $q_l/N_{l,\Omega}$。
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%DRO model-修改前%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
```

### 旧稿 11（位于 subsection{Charge-locally operation} 附近）

这段注释之后的下一行正文：`The first constraint requires the operator to deploy all \(m\) mobile chargers across the zones for each date type. The next two constraints…`

```latex
第一条约束要求在每种日期类型下将全部 \(m\) 台移动充电桩部署到各分区。接下来的两条约束分别规定每个出发分区和每个到达分区的流量平衡：
\[
\sum_{i'\in\mathcal I}w_{ii'kl}=z_{ik},\ \ \forall i\in\mathcal I;
\qquad
\sum_{i\in\mathcal I}w_{ii'kl}=z_{i'l},\ \ \forall i'\in\mathcal I;
\qquad\forall k\ne l.
\]
对任一转移 \(k\ne l\)，第一组等式要求从分区 \(i\) 分配出去的台数等于该分区在类型 \(k\) 下的部署量 \(z_{ik}\)。第二组等式要求分配到分区 \(i'\) 的台数等于该分区在类型 \(l\) 下的部署量 \(z_{i'l}\)。分别对所有出发分区和所有到达分区求和，两侧的总台数均为 \(m\)，其中包括留在原分区的设备。其余约束给出各分区的固定充电桩数量上限 \(\bar n_i\) 和全网车队规模上限 \(\bar m\)，并要求各决策变量取非负整数。
```

### 旧稿 12（位于 subsection{Charge-locally operation} 附近）

这段注释之后的下一行正文：`% % \begin{equation}`

```latex
We assume that fixed chargers are prioritized to serve charging demand, while mobile chargers only cover the residual demand exceeding the capacity of fixed chargers. Consequently, the actual demand served by mobile chargers in zone $i$ is given by $\min\{(\tilde d_i-v^{f}n_i)^+,\,v^{m}z_{il}\}$, and the unmet demand is $(\tilde d_i-v^{f}n_i-v^{m}z_{il})^+$. Under the charge-locally operation, mobile chargers replenish at third-party public chargers in the zones they serve. Those chargers bill a charging service fee on top of the electricity charge. A hub under the charge-centrally operation is metered on its own and pays an industrial or commercial time-of-use price, and it does not pay that service fee. Let $g\ge0$ denote the charging service fee per kWh. It is incurred only on the demand served by mobile chargers, with $0\le g\le p$. Therefore, the daily operational profit excluding repositioning costs is given by
\begin{equation}
\pi^L(\bm n,\bm z_l,\tilde{\bm d})
=\sum_{i\in\mathcal I}\Big[
p\big(\tilde d_i-(\tilde d_i-v^{f}n_i-v^{m}z_{il})^+\big)
-g\min\{(\tilde d_i-v^{f}n_i)^+,\,v^{m}z_{il}\}
\Big].
\label{eq:local-profit}
\end{equation}
```

### 旧稿 13（位于 subsection{Charge-locally operation} 附近）

这段注释之后的下一行正文：`% % \begin{equation}`

```latex
% \begin{equation}
% \pi^L(\bm n,\bm z_l,\tilde{\bm d})
% =\sum_{i\in\mathcal I}\Big[
% p\big(\tilde d_i-(\tilde d_i-v^{f}n_i-v^{m}z_{il})^+\big)
% -b\,(\tilde d_i-v^{f}n_i-v^{m}z_{il})^+
% -g\min\{(\tilde d_i-v^{f}n_i)^+,\,v^{m}z_{il}\}
% \Big].
% \label{eq:local-profit}
% \end{equation}
Here, the first term represents the revenue generated from served demand, while the second term represents the incremental recharging cost incurred by mobile chargers. By substituting the identity $\min\{(\tilde d_i-v^{f}n_i)^+,\,v^{m}z_{il}\}=(\tilde d_i-v^{f}n_i)^+-(\tilde d_i-v^{f}n_i-v^{m}z_{il})^+$, Equation~\eqref{eq:local-profit} can be equivalently rewritten as
\begin{equation}
\pi^L(\bm n,\bm z_l,\tilde{\bm d})
=\sum_{i\in\mathcal I}\Big[
p\tilde d_i
-g(\tilde d_i-v^{f}n_i)^+
-(p-g)(\tilde d_i-v^{f}n_i-v^{m}z_{il})^+
\Big].
\label{eq:local-profit-compact}
\end{equation}
```

### 旧稿 14（位于 subsection{Charge-locally operation} 附近）

这段注释之后的下一行正文：`% % 对固定的 $(\bm n,\bm z_l)$，zone $i$ 的利润关于 $\tilde d_i$ 是分段线性凹函数，在 $v^{f}n_i$ 与 $v^{f}n_i+v^{m}z_{il}$ 处有两个拐点，三段的斜率依次为 $p$、$p-g$ 与 $-b$。与 cha…`

```latex
% \begin{equation}
% \pi^L(\bm n,\bm z_l,\tilde{\bm d})
% =\sum_{i\in\mathcal I}\Big[
% p\tilde d_i
% -g(\tilde d_i-v^{f}n_i)^+
% -(p+b-g)(\tilde d_i-v^{f}n_i-v^{m}z_{il})^+
% \Big].
% \label{eq:local-profit-compact}
% \end{equation}
```

### 旧稿 15（位于 subsection{Charge-locally operation} 附近）

这段注释之后的下一行正文：`% In the objective function, the first two terms represent the installation cost of fixed chargers and the procurement cost of mobile charge…`

```latex
When the true distribution $\mathbb{P}^{\star}$ is known, the charge-locally problem can be formulated as the following stochastic program:
\begin{equation}
\tag{SP-L}
\label{model:local-X}
\begin{aligned}
\max_{\bm n,m,\bm z,\bm w}\quad
&-c^f\sum_{i\in I}n_i
-c^m m
+\mathbb E_{\mathbb P^{\star}}\Big[\pi^L(\bm n,\bm z_s,\tilde{\bm{d}})\Big]
-\sum_{k\in\mathcal S}\sum_{l\in\mathcal S,\,l\ne k}
q_{kl}\sum_{i\in\mathcal I}\sum_{i'\in\mathcal I}\gamma\delta_{ii'}w_{ii'kl}\\
\mathrm{s.t.}\quad
&\sum_{i\in\mathcal I}z_{il}=m,
&&\forall l\in\mathcal S,\\
&\sum_{i'\in\mathcal I}w_{ii'kl}=z_{ik},
&&\forall i\in\mathcal I,\ k\ne l,\\
&\sum_{i\in\mathcal I}w_{ii'kl}=z_{i'l},
&&\forall i'\in\mathcal I,\ k\ne l,\\
&0\le n_i\le\bar n_i,
&&\forall i\in\mathcal I,\\
&0\le m\le\bar m,\\
&n_i,\,m,\,z_{il},\,w_{ii'kl}\in\mathbb Z_+.
\end{aligned}
\end{equation}
```

### 旧稿 16（位于 subsection{Charge-locally operation} 附近）

这段注释之后的下一行正文：`% The first set of equations ensures that all mobile chargers deployed in zone $i$ under date type $k$ are assigned to destination zones, wh…`

```latex
The first constraint corresponds to Equation~\eqref{eq:local-all-deployed}, ensuring that all $m$ mobile chargers are deployed across the zones under every date type. For each transition $k\neq l$, the balance constraints requires that
\begin{equation}
\sum_{i'\in\mathcal I}w_{ii'kl}=z_{ik},\ \ \forall i\in\mathcal I;
\qquad
\sum_{i\in\mathcal I}w_{ii'kl}=z_{i'l},\ \ \forall i'\in\mathcal I;
\qquad\forall k\ne l.
\label{eq:local-flow}
\end{equation}
```

### 旧稿 17（位于 subsection{Charge-locally operation} 附近）

```latex
The distributionally robust optimization model of charge-locally operation defines on the same ambiguity set $\mathcal{A}$ and retains the same decision variables and constraints as~\eqref{model:local-X}. Replacing the expectation under $\mathbb{P}^{\star}$ with the worst-case expectation over $\mathcal{A}$, we obtain the following formulation:
\begin{equation}
\tag{DRO-L}
\label{model:dro-local}
\begin{aligned}
\max_{\bm n,m,\bm z,\bm w}\quad
&-c^f\sum_{i\in I}n_i
-c^m m
+\inf_{\mathbb{P}\in\mathcal{A}}
\mathbb E_{\mathbb{P}}\Big[\pi^L(\bm n,\bm z_s,\tilde{\bm{d}})\Big]
-\sum_{k\in\mathcal S}\sum_{l\in\mathcal S,\,l\ne k}
q_{kl}\sum_{i\in\mathcal I}\sum_{i'\in\mathcal I}\gamma\delta_{ii'}w_{ii'kl}.
\end{aligned}
\end{equation}
```
