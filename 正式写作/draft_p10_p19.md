# 第10–19段草稿（中文）

仍是草稿，`sec_model.tex` 还没改。每句单独成行，方便继续批注。

## 第10段

随机规划里的期望要求联合分布 `\mathbb P^\star` 已知。

历史充电记录不足以确定这个分布，节假日的记录又远少于工作日。

因此把这个期望换成歧义集上的最坏期望，决策仍是第6段的投资和调度。

歧义集沿用 Zhang et al. (2026) 对两阶段报童网络的数据驱动构造，分成支撑和支撑上的分布球两层。

支撑取马氏椭球。

马氏距离把需求向量相对样本均值的偏离，用样本协方差的逆来度量：`(\tilde{\bm d}-\hat{\bm\mu})^\top\hat\Sigma^{-1}(\tilde{\bm d}-\hat{\bm\mu})`。

协方差写在这个度量里，区域之间的线性相关就写在椭球的形状里；椭球是该距离不超过半径 `r^2` 的需求向量。

分布球取 `\infty`-Wasserstein 球。

`\infty`-Wasserstein 距离由地面距离诱导，它等于把一个分布变成另一个分布时，概率质量必须移动的最大距离。

球以落在支撑内的经验分布为中心：每个历史样本上的质量，只能搬到与该样本的地面距离不超过半径的位置，并且仍然落在支撑里。

Zhang 等对一组需求样本建立一个马氏椭球，再围绕这组样本的经验分布建立一个 Wasserstein 球。

本文的需求带有日期类型，两层的分法因此不同。

马氏椭球只有一个，用全部日期的样本估计，用来容纳区域之间的相关。

每个日期类型在这个共同支撑上各自有一个条件经验分布，并各自有一个 Wasserstein 半径。

按日期类型分开建立的是这两个球，不是各自一个椭球。

## 第11段

设 `\{\hat{\bm d}^t\}_{t=1}^N` 为 `N` 天的历史需求，`\hat{\bm d}^t=(\hat d_i^t)_{i\in\mathcal I}` 是第 `t` 天各区域的充电需求。

各天的观测相互独立。

第 `t` 天的日期类型为 `s_t\in\mathcal S`。

日期类型 `l` 所对应的天组成 `\mathcal T_l:=\{t\in\{1,\dots,N\}:s_t=l\}`，样本量是 `N_l:=|\mathcal T_l|`，该类的发生概率用频率 `q_l:=N_l/N` 估计。

## 第12段

各日期类型共用一个支撑。

这个支撑放进模型的是区域之间的空间相关。

固定充电桩留在各自的区域里；移动充电桩是一支车队，在日期类型已经看到、当日需求尚未实现时就要分到各区域。

一天的服务收入和这一天的派车是否够用，取决于各区域需求组成的向量：哪些区域在同一天同时偏高，车队能不能只覆盖真正会同时出现的那一组高峰。

样本协方差记录的就是这种同日搭配。

马氏椭球把该协方差收成对需求向量的限制，后面每个历史样本的 Wasserstein 邻域都只能落在这个椭球里。

相关一旦进入支撑，邻域里保留的是与历史共变相符的联合偏离。

我们使用全部日期类型的样本来估计这个支撑。

这个处理出于如下考量。

区域间的相关由 `|\mathcal I|` 维的协方差表示，识别它要求样本量足以把这个矩阵估成正定，马氏距离才有定义。

节假日占日历的比例小，`N_{\mathrm{holiday}}` 通常小于区域数 `|\mathcal I|`。

由 `N_l` 个观测得到的样本协方差，秩至多为 `N_l-1`，节假日单独估计会得到奇异矩阵，这类日期自己的样本不足以识别上述相关。

全部日期合在一起，样本量才覆盖得住这个维度。

这个相关也没有必要按日期类型分开估计。

它描述的是区域之间怎样一起偏离，各类日期共用这一几何。

日期类型要分开写的是历史样本落在支撑的哪一簇，以及这簇样本周围的 Wasserstein 半径；这两部分在第15段到第17段按日期类型各自建立。

合并后的样本均值和样本协方差是

```
\hat{\bm\mu}=\frac1N\sum_{t=1}^N\hat{\bm d}^t,\qquad
\hat\Sigma=\frac1{N-1}\sum_{t=1}^N(\hat{\bm d}^t-\hat{\bm\mu})(\hat{\bm d}^t-\hat{\bm\mu})^\top.
```

`\hat\Sigma` 通过马氏距离进入支撑：沿样本协方差较大的方向，需求向量可以离 `\hat{\bm\mu}` 更远；沿样本里几乎不出现的区域对比，很小的偏离就会落在椭球外面。

## 第13段

椭球的半径 `r` 由 bootstrap 标定。

中心和形状仍用全样本的 `\hat{\bm\mu}` 和 `\hat\Sigma`，bootstrap 只产生半径。

每次从 `N` 天中有放回地抽样，计算该次的均值和协方差，再计算这些点到该均值的马氏距离平方，取 `1-\gamma_N` 分位数，得到 `r_b^2`。

`B` 次重复给出 `\{r_b^2\}_{b=1}^B`，再取它的 `1-\hat\gamma` 分位数作为 `r^2`。

这里 `\gamma_N` 是覆盖缺口，`\hat\gamma` 是置信缺口。

参数估计里使用的是 `\gamma_N=0.05`、`\hat\gamma=0.10`：每次 bootstrap 取马氏距离平方的 0.95 分位数，再在这些分位数中取 0.90 分位数。

由此，椭球

```
\mathcal E:=\Big\{\tilde{\bm d}\in\mathbb R^{|\mathcal I|}:
(\tilde{\bm d}-\hat{\bm\mu})^\top\hat\Sigma^{-1}(\tilde{\bm d}-\hat{\bm\mu})\le r^2\Big\}
```

沿用 Zhang et al. (2026) 对这一半径的覆盖解释：以至少 `1-\hat\gamma` 的置信，覆盖 `\tilde{\bm d}` 边际分布至少 `1-\gamma_N` 的概率质量。

覆盖的是合并之后需求向量的边际分布。

这个覆盖比例没有在样本上另行检验；实现的是上面的分位数规则。

## 第14段

充电需求非负，所以放进歧义集的支撑是椭球与非负象限的交

```
\Omega:=\mathcal E\cap\mathbb R_+^{|\mathcal I|}.
```

第13段的覆盖是对 `\mathcal E` 说的。

与非负象限相交之后，出现负坐标的点被去掉。

## 第15段

日期类型 `l` 的条件经验分布只用落在 `\Omega` 里的该类样本。

落在支撑外的日子不进入这个分布；它们仍算在 `N_l` 里，因此仍算在 `q_l` 里。

```
\mathcal T_{l,\Omega}:=\{t\in\mathcal T_l:\hat{\bm d}^t\in\Omega\},\qquad
N_{l,\Omega}:=|\mathcal T_{l,\Omega}|,\qquad
\hat{\mathbb P}_{l,\Omega}:=\frac{1}{N_{l,\Omega}}\sum_{t\in\mathcal T_{l,\Omega}}\delta_{\hat{\bm d}^t},
```

其中 `\delta_{\bm d}` 是 Dirac 测度，并设 `N_{l,\Omega}\ge 1`。

## 第16段

给定半径 `\epsilon_l\ge 0`，日期类型 `l` 的不确定集是支撑 `\Omega` 上、以 `\hat{\mathbb P}_{l,\Omega}` 为中心的 `\infty`-Wasserstein 球

```
\mathcal A_l=\Big\{\mathbb P_l\in\mathcal P(\Omega):W_\infty(\mathbb P_l,\hat{\mathbb P}_{l,\Omega})\le\epsilon_l\Big\}.
```

`W_\infty` 由 `\ell_\infty` 地面距离诱导。

球里的一个分布，可以把每个历史样本上的质量搬到 `\Omega` 之内、与该样本的 `\ell_\infty` 距离不超过 `\epsilon_l` 的位置。

`\epsilon_l` 的单位是 kWh。

它是各区域日需求相对这条历史观测允许的最大偏差：只要有一个区域的绝对偏差超过 `\epsilon_l`，这一天就在该样本的邻域之外。

## 第17段

这个球把稳健性放在每一个历史样本自己的邻域上。

半径取 0 时，`\mathcal A_l` 退化为单点 `\{\hat{\mathbb P}_{l,\Omega}\}`，条件分布回到样本平均近似。

地面距离用 `\ell_\infty`，每个邻域是各区域偏差不超过 `\epsilon_l` 的箱子，它与椭球支撑的交可以写成二阶锥约束。

半径按日期类型分开。

节假日的历史样本少，其经验分布离真实条件分布可以更远，因此该类型的 `\epsilon_l` 可以更大。

各半径怎么取，放到后面标定。

## 第18段

联合不确定集把日期类型的概率固定为 `q_l`，只允许条件分布落在第16段的球里：

```
\mathcal A=\Big\{\mathbb P\in\mathcal P(\Omega\times\mathcal S):\ 
\mathbb P(s=l)=q_l,\ \ 
\mathbb P_{\tilde{\bm d}\mid s=l}\in\mathcal A_l,\ \ \forall l\in\mathcal S\Big\}.
```

## 第19段

现在可以写出分布鲁棒模型。

决策变量和约束与第6段相同。

```
\max_{\bm x,\bm y,\bm m,\bm n,\bm z}\quad
-\sum_{j\in\mathcal J}f_jx_j
-c^m\sum_{j\in\mathcal J}m_j
-c^f\sum_{i\in\mathcal I}n_i
+\inf_{\mathbb P\in\mathcal A}\mathbb E_{\mathbb P}\big[\pi^C(\bm n,\bm z_s,\tilde{\bm d})\big].
```

全部 `\epsilon_l=0` 时，`\mathcal A_l=\{\hat{\mathbb P}_{l,\Omega}\}`，目标中的最坏期望退回带样本权重的样本平均近似

```
\sum_{l\in\mathcal S}\frac{q_l}{N_{l,\Omega}}\sum_{t\in\mathcal T_{l,\Omega}}\pi^C(\bm n,\bm z_l,\hat{\bm d}^t).
```
