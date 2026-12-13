\subsection{从 DRO 到 RO 的等价重构}

模型 \eqref{model:dro} 的目标函数中含有 $\inf_{\mathbb P\in\mathcal A}$，它是在无穷维的概率分布空间上求解的，求解器无法直接处理。
一个直接的做法是用传输计划离散化 $W_\infty$ 球：为每个 date type $l$ 引入 $\Omega\times\Omega$ 上的联合分布 $\Pi_l$，
并把 $W_\infty(\mathbb P_l,\hat{\mathbb P}_{l,\Omega})\le\epsilon_l$ 写成关于 $\Pi_l$ 的约束。
但这样需要在乘积空间上引入决策变量，变量个数随 $N_{l,\Omega}$ 至少呈二次增长（参见 Zhang et al.\ (2026)）。
幸运的是，$W_\infty$ 距离具有逐点（pointwise）的性质：$\mathbb P_l\in\mathcal A_l$ 意味着每个历史样本所携带的概率质量
只能被移动到该样本附近的一个有限范围内。这使得无穷维的 $\inf$ 可以按样本分解为有限个相互独立的局部问题。
为此，对每个 $l\in\mathcal S$ 与每个 $t\in\mathcal T_{l,\Omega}$，定义局部需求集合
\begin{equation}
\Lambda_l^t:=\Big\{\bm d\in\Omega:\ \|\bm d-\hat{\bm d}^t\|_\infty\le\epsilon_l\Big\}.
\label{eq:local-set}
\end{equation}
$\Lambda_l^t$ 是历史样本 $\hat{\bm d}^t$ 所携带的概率质量允许被移动到的范围：每个 zone 的日需求相对该样本最多偏离 $\epsilon_l$ kWh，
且需求向量仍落在 support $\Omega$ 内。由于 $\hat{\bm d}^t\in\Omega$ 且 $\epsilon_l\ge0$，有 $\hat{\bm d}^t\in\Lambda_l^t$，故 $\Lambda_l^t$ 非空。
又因 $\Omega=\mathcal E\cap\mathbb R_+^{|\mathcal I|}$，$\Lambda_l^t$ 实际上是椭球 $\mathcal E$ 与一个截断盒的交集，需求非负性已并入盒的下界：
\begin{equation}
\Lambda_l^t=\mathcal E\cap\prod_{i\in\mathcal I}\big[\max\{0,\hat d_i^t-\epsilon_l\},\ \hat d_i^t+\epsilon_l\big].
\label{eq:local-set-box}
\end{equation}
这一几何结构将在下一节用到。

\begin{proposition}[Charge-centrally 的 DRO--RO 等价]\label{prop:dro-ro}
模型 \eqref{model:dro} 等价于如下 robust optimization (RO) model：
\begin{equation}
\tag{RO-C}
\label{model:ro}
\begin{aligned}
\max_{\bm x,\bm y,\bm m,\bm n,\bm z}\quad
&-\sum_{j\in\mathcal J}f_jx_j
-c^m\sum_{j\in\mathcal J}m_j
-c^f\sum_{i\in\mathcal I}n_i
+\sum_{l\in\mathcal S}\frac{q_l}{N_{l,\Omega}}
\sum_{t\in\mathcal T_{l,\Omega}}
\min_{\bm d\in\Lambda_l^t}\pi^C(\bm n,\bm z_l,\bm d)\\[0.4em]
\mathrm{s.t.}\quad
&\text{式 (SP) 中的全部约束。}
\end{aligned}
\end{equation}
即两个模型的可行域相同，且在每个可行决策处目标值相等。
\end{proposition}

证明见附录~\ref{app:dro-ro-C}。

命题~\ref{prop:dro-ro} 把 \eqref{model:dro} 中分布上的 $\inf$ 化成了有限个确定性需求向量上的 $\min$。
\eqref{model:ro} 的前三项与 \eqref{model:dro} 相同，是 strategic level 的 investment costs；
最后一项是 worst-case expected daily operating profit：
对 date type $l$ 的每个样本 $t$，在其局部集合 $\Lambda_l^t$ 内取最不利的需求向量，再按权重 $q_l/N_{l,\Omega}$ 加权求和。
权重由两部分相乘而成，$q_l$ 是 date type $l$ 的发生概率，$1/N_{l,\Omega}$ 是该样本在条件经验分布中的权重。
当 $\epsilon_l=0$ 时，$\Lambda_l^t=\{\hat{\bm d}^t\}$，\eqref{model:ro} 退化为 SAA。
与 \eqref{model:dro} 相比，\eqref{model:ro} 中不再出现分布变量，规模只随样本数 $\sum_lN_{l,\Omega}$ 线性增长。

需要强调的是，调度决策 $\bm z_l$ 只依赖 date type，而不依赖实现后的需求，因此同一 date type 下的全部样本与局部集合共用同一个 $\bm z_l$。
在 Zhang et al.\ (2026) 的 newsvendor network 中，第二阶段的 recourse 决策依赖于实现后的需求，
必须为每个局部集合配置各自的 linear decision rule，并通过 multiple-linear-decision-rule (MLDR) 近似求解；
本文的调度决策不依赖实现后的需求，不需要这一近似，因此命题~\ref{prop:dro-ro} 的等价是精确的。

然而，\eqref{model:ro} 仍然不能直接求解。其一，内层 $\min_{\bm d\in\Lambda_l^t}\pi^C$ 是在椭球与盒的交集上最小化一个关于 $\bm d$ 的分段线性函数，
其二，决策变量 $(\bm n,\bm z_l)$ 嵌在 $\pi^C$ 的 $\min\{\cdot\}$ 之中。
下一小节利用 $\pi^C$ 逐 zone 的两段线性结构，把 \eqref{model:ro} 重构为有限维的 mixed-integer linear program (MILP)。

\begin{proposition}[Charge-locally 的 DRO--RO 等价]\label{prop:dro-ro-L}
模型 \eqref{model:dro-local} 等价于如下 RO model：
\begin{equation}
\tag{RO-L}
\label{model:ro-local}
\begin{aligned}
\max_{\bm n,m,\bm z,\bm w}\quad
&-c^f\sum_{i\in\mathcal I}n_i
-c^m m
+\sum_{l\in\mathcal S}\frac{q_l}{N_{l,\Omega}}
\sum_{t\in\mathcal T_{l,\Omega}}
\min_{\bm d\in\Lambda_l^t}\pi^L(\bm n,\bm z_l,\bm d)
-R(\bm w)\\[0.4em]
\mathrm{s.t.}\quad
&\text{式 \eqref{model:local-X} 中的全部约束。}
\end{aligned}
\end{equation}
\end{proposition}

证明见附录~\ref{app:dro-ro-L}。Charge-locally 的 DRO 使用同一个 ambiguity set $\mathcal A$，因此局部需求集合 \eqref{eq:local-set} 不变。
与 charge-centrally 相比只有两处不同：
第一，利润函数换成三段线性的 $\pi^L$；
第二，repositioning cost $R(\bm w)$ 只依赖固定参数 $q_{kl}$ 与决策 $\bm w$，不依赖需求分布，
因此位于 $\inf$ 之外，直接保留在 \eqref{model:ro-local} 的目标函数中。


\subsection{从 RO 到 MILP 的有限重构}
\label{sec:ro-milp}

\subsubsection{利润函数的有限仿射表示}

对每个 zone，$\pi^C$ 中的收入项 $p\min\{d_i,\ v^{f}n_i+v^{m}\sum_{j\in\mathcal J}z_{ijl}\}$ 是需求 $d_i$ 的两段线性函数：
需求不超过总服务容量 $v^{f}n_i+v^{m}\sum_{j\in\mathcal J}z_{ijl}$ 时等于 $p\,d_i$，
超过时等于 $p\big(v^{f}n_i+v^{m}\sum_{j\in\mathcal J}z_{ijl}\big)$，取二者中较小者。
把每个 zone 选取哪一段记为 $a_i\in\{0,1\}$，全部 zone 的选择构成一个 pattern。
令 $\mathcal K:=\{0,1\}^{|\mathcal I|}$。对 $\bm a=(a_i)_{i\in\mathcal I}\in\mathcal K$，定义
\begin{equation}
\bm g(\bm a):=p\,\bm a-p\,\bm 1,
\label{eq:direction}
\end{equation}
其中 $\bm 1\in\mathbb R^{|\mathcal I|}$ 为全 1 向量。对每个 $l\in\mathcal S$，定义
\begin{equation}
\phi_{\bm a,l}(\bm n,\bm z_l,\bm d)
:=-\sum_{i\in\mathcal I}\sum_{j\in\mathcal J}t_{ij}z_{ijl}
-\bm g(\bm a)^\top\bm d
+p\sum_{i\in\mathcal I}a_i\Big(v^{f}n_i+v^{m}\sum_{j\in\mathcal J}z_{ijl}\Big).
\label{eq:affine-piece}
\end{equation}
这里下标 $\bm a,l$ 是枚举指标，括号内的 $(\bm n,\bm z_l,\bm d)$ 才是函数的自变量。
下文中 $\bm d\in\mathbb R^{|\mathcal I|}$ 表示需求向量的一个取值，随机需求向量记为 $\tilde{\bm d}$。

\begin{lemma}[利润函数的 $2^{|\mathcal I|}$ 段仿射表示]\label{lem:profit-pieces}
设 $p\ge0$。则对任意 $l\in\mathcal S$、任意 $(\bm n,\bm z_l)$ 与任意 $\bm d\in\mathbb R^{|\mathcal I|}$，
\begin{equation}
\pi^C(\bm n,\bm z_l,\bm d)=\min_{\bm a\in\mathcal K}\phi_{\bm a,l}(\bm n,\bm z_l,\bm d).
\label{eq:profit-min}
\end{equation}
\end{lemma}
证明见附录~\ref{app:reformulation-C}。

$a_i=0$ 对应 zone $i$ 的需求被完全满足的那一段，收入为 $p\,d_i$；
$a_i=1$ 对应需求超过总服务容量的那一段，收入被截断在 $p\big(v^{f}n_i+v^{m}\sum_{j\in\mathcal J}z_{ijl}\big)$，与 $d_i$ 无关。
这一点体现在 \eqref{eq:direction} 中：$a_i=1$ 时 $g_i(\bm a)=0$，$d_i$ 不进入 \eqref{eq:affine-piece}；$a_i=0$ 时 $g_i(\bm a)=-p$。
$\bm a$ 只是 $2^{|\mathcal I|}$ 个仿射段的枚举指标，不是决策变量。
$\bm g(\bm a)$ 只由 $(p,\bm a)$ 决定，不含任何决策变量，因此每个 $\phi_{\bm a,l}$ 关于 $(\bm n,\bm z_l,\bm d)$ 联合仿射。
这使得 $\bm d$ 与决策变量 $(\bm n,\bm z_l)$ 在 \eqref{eq:affine-piece} 中分离：决策变量只出现在与 $\bm d$ 无关的线性项里。

\subsubsection{局部最坏利润}

由 \eqref{eq:local-set-box}，记盒的上下界
\begin{equation}
\underline d_{lt,i}:=\max\{0,\hat d_i^t-\epsilon_l\},
\qquad
\overline d_{lt,i}:=\hat d_i^t+\epsilon_l,
\qquad i\in\mathcal I,
\label{eq:box-bounds}
\end{equation}
则 $\Lambda_l^t=\mathcal E\cap[\underline{\bm d}_{lt},\overline{\bm d}_{lt}]$。
对 $l\in\mathcal S$、$t\in\mathcal T_{l,\Omega}$ 与 $\bm a\in\mathcal K$，定义
\begin{equation}
h_{lt}(\bm a):=\max_{\bm d\in\Lambda_l^t}\ \bm g(\bm a)^\top\bm d.
\label{eq:support-value}
\end{equation}
它是线性函数 $\bm d\mapsto\bm g(\bm a)^\top\bm d$ 在局部需求集合 $\Lambda_l^t$ 上的最大值，即 $\Lambda_l^t$ 的支撑函数在 $\bm g(\bm a)$ 处的取值。

\begin{lemma}[局部最坏利润]\label{lem:local-worst}
设 $p\ge0$，$l\in\mathcal S$，$t\in\mathcal T_{l,\Omega}$。则对每个 $\bm a\in\mathcal K$，\eqref{eq:support-value} 中的最大值存在且有限；
并且对任意 $(\bm n,\bm z_l)$，
\begin{equation}
\min_{\bm d\in\Lambda_l^t}\pi^C(\bm n,\bm z_l,\bm d)
=\min_{\bm a\in\mathcal K}\Big\{
-\sum_{i\in\mathcal I}\sum_{j\in\mathcal J}t_{ij}z_{ijl}
+p\sum_{i\in\mathcal I}a_i\Big(v^{f}n_i+v^{m}\sum_{j\in\mathcal J}z_{ijl}\Big)
-h_{lt}(\bm a)\Big\}.
\label{eq:worst-profit-pieces}
\end{equation}
\end{lemma}
证明见附录~\ref{app:reformulation-C}。

式 \eqref{eq:worst-profit-pieces} 的右端是 $2^{|\mathcal I|}$ 个关于 $(\bm n,\bm z_l)$ 的仿射函数的最小值，其中 $h_{lt}(\bm a)$ 是常数：
它只依赖 $\bm g(\bm a)$ 与 $\Lambda_l^t$（即 $p,\bm a,\hat{\bm\mu},\tilde\Sigma,r,\hat{\bm d}^t,\epsilon_l$），不依赖 $(\bm x,\bm y,\bm m,\bm n,\bm z)$。
因此它可以在求解规划之前算出。
由 $g_i(\bm a)\in\{-p,0\}$，$h_{lt}(\bm a)=-p\min_{\bm d\in\Lambda_l^t}\sum_{i:\,a_i=0}d_i\le0$，
即 $-h_{lt}(\bm a)$ 是 $a_i=0$ 的那些 zone 在最坏需求下的最小总需求乘以 $p$。
对应地，\eqref{eq:worst-profit-pieces} 中 pattern $\bm a$ 的约束可以读作：
容量受限的 zone（$a_i=1$）的收入取其容量上限，其余 zone 的收入取该样本局部集合内的最小需求。
需求非负性在这里起实质作用：盒的下界 $\max\{0,\hat d_i^t-\epsilon_l\}$ 阻止最坏情形把 $d_i$ 压成负数。

\begin{remark}[$h_{lt}(\bm a)$ 的计算]\label{rem:h-socp}
令 $\tilde\Sigma=\bm L\bm L^\top$。由 \eqref{eq:support-value}，$h_{lt}(\bm a)$ 是如下问题的最优值：
\begin{equation}
h_{lt}(\bm a)=\max_{\bm d}\ \bm g(\bm a)^\top\bm d
\quad\mathrm{s.t.}\quad
\big\|\bm L^{-1}(\bm d-\hat{\bm\mu})\big\|_2\le r,\quad
\underline{\bm d}_{lt}\le\bm d\le\overline{\bm d}_{lt}.
\label{model:h-socp}
\end{equation}
这是一个只含一个二阶锥约束的 second-order cone program (SOCP)。可行集 $\Lambda_l^t$ 非空紧，故最优值存在，可由 SOCP 求解器直接得到。
二阶锥来自 Mahalanobis support，它刻画了 zone 之间需求的相关性，但只出现在这些与决策无关的子问题中，下面的主问题仍是 MILP。
在 Zhang et al.\ (2026) 中，内层目标含有 linear decision rule 的系数，需要借助 Fenchel 对偶把 $\sup$ 约束转化为关于决策变量的约束；
本文的 $\bm g(\bm a)$ 不含决策变量，不需要这一步。
\end{remark}

\subsubsection{有限混合整数线性规划}

对每个 $l\in\mathcal S$ 与 $t\in\mathcal T_{l,\Omega}$ 引入连续变量 $\eta_{lt}\in\mathbb R$，表示样本 $(l,t)$ 上的最坏运营利润，
记 $\bm\eta:=(\eta_{lt})_{l\in\mathcal S,\,t\in\mathcal T_{l,\Omega}}$。
用线性不等式刻画 \eqref{eq:worst-profit-pieces} 右端的最小值，得到如下混合整数线性规划：
\begin{equation}
\tag{MILP}
\label{model:finite-milp}
\begin{aligned}
\max_{\bm x,\bm y,\bm m,\bm n,\bm z,\bm\eta}\quad
&-\sum_{j\in\mathcal J}f_jx_j-c^m\sum_{j\in\mathcal J}m_j-c^f\sum_{i\in\mathcal I}n_i
+\sum_{l\in\mathcal S}\frac{q_l}{N_{l,\Omega}}\sum_{t\in\mathcal T_{l,\Omega}}\eta_{lt}\\[0.4em]
\mathrm{s.t.}\quad
&(\bm x,\bm y,\bm m,\bm n,\bm z)\ \text{满足 \eqref{model:sp} 的约束},\\
&\eta_{lt}\le -\sum_{i\in\mathcal I}\sum_{j\in\mathcal J}t_{ij}z_{ijl}
+p\sum_{i\in\mathcal I}a_i\Big(v^{f}n_i+v^{m}\sum_{j\in\mathcal J}z_{ijl}\Big)-h_{lt}(\bm a),\\
&\hspace{9em}\forall l\in\mathcal S,\ t\in\mathcal T_{l,\Omega},\ \bm a\in\mathcal K,\\
&\eta_{lt}\in\mathbb R,\qquad\forall l\in\mathcal S,\ t\in\mathcal T_{l,\Omega}.
\end{aligned}
\end{equation}
其中 $h_{lt}(\bm a)$ 与 $a_i\in\{0,1\}$ 都是常数，因此约束关于 $(\bm n,\bm z,\bm\eta)$ 是线性的。
称满足 \eqref{model:sp} 全部约束的 $(\bm x,\bm y,\bm m,\bm n,\bm z)$ 为\emph{可行决策}，其全体记为 $\mathcal X$。

\begin{theorem}[Charge-centrally 的有限重构]\label{thm:reformulation}
设 $p\ge0$，$q_l>0$，$N_{l,\Omega}\ge1$，$\epsilon_l\ge0$（$l\in\mathcal S$），$M_j^m,\bar n_i<\infty$。则：
\begin{enumerate}
\item $\mathcal X$ 非空有限。对每个 $(\bm x,\bm y,\bm m,\bm n,\bm z)\in\mathcal X$，\eqref{model:finite-milp} 的目标函数关于 $\bm\eta$ 的最大值等于 \eqref{model:ro} 的目标值，
      且最大值恰在 $\eta_{lt}=\min_{\bm d\in\Lambda_l^t}\pi^C(\bm n,\bm z_l,\bm d)$（对所有 $l,t$）时取到；
\item \eqref{model:dro}、\eqref{model:ro} 与 \eqref{model:finite-milp} 都存在最优解，且最优值相同；
\item $(\bm x,\bm y,\bm m,\bm n,\bm z)\in\mathcal X$ 是 \eqref{model:dro} 的最优决策，
      当且仅当存在 $\bm\eta$ 使 $(\bm x,\bm y,\bm m,\bm n,\bm z,\bm\eta)$ 是 \eqref{model:finite-milp} 的最优解；此时 $\bm\eta$ 由 (i) 中的取值唯一确定。
\end{enumerate}
\end{theorem}
证明见附录~\ref{app:reformulation-C}。

定理~\ref{thm:reformulation} 把 \eqref{model:dro} 化成了一个有限的 MILP。
\eqref{model:finite-milp} 的第一组约束保证原决策可行，第二组约束保证 $\eta_{lt}$ 不超过样本 $(l,t)$ 的局部最坏利润。
由于目标函数中 $\eta_{lt}$ 的系数 $q_l/N_{l,\Omega}$ 为正，最优解会把每个 $\eta_{lt}$ 推到其上界，因此这一 hypograph 重构是精确的，不是松弛。

\subsubsection{Charge-locally 的有限重构}
\label{sec:ro-milp-L}

Charge-locally 的重构思路与 charge-centrally 相同，只有两处区别：
第一，利润函数 $\pi^L$ 对每个 zone 是三段（而不是两段）线性函数；
第二，目标函数中多出一项与需求分布无关的 repositioning cost $R(\bm w)$。

由 \eqref{eq:local-profit-compact}，zone $i$ 的利润项关于 $d_i$ 是分段线性凹函数，在 $v^{f}n_i$ 与 $v^{f}n_i+v^{m}z_{il}$ 处各有一个拐点，三段的斜率依次为 $p$、$p-g$ 与 $0$。
需求不超过 fixed chargers 的容量 $v^{f}n_i$ 时，全部需求由 fixed chargers 服务，利润为 $p\,d_i$；
需求落在 $[\,v^{f}n_i,\ v^{f}n_i+v^{m}z_{il}\,]$ 时，超出 $v^{f}n_i$ 的部分由 mobile chargers 服务，每单位的净收入为 $p-g$；
需求超过总容量后，利润不再随 $d_i$ 变化。取三条直线中的最小者，有
\begin{equation}
\pi^L(\bm n,\bm z_l,\bm d)
=\sum_{i\in\mathcal I}\min\Big\{p\,d_i,\ \ (p-g)\,d_i+g\,v^{f}n_i,\ \ p\,v^{f}n_i+(p-g)\,v^{m}z_{il}\Big\}.
\label{eq:three-piece-zone-L}
\end{equation}
这里 $\pi^L$ 不含 repositioning cost。

令 $\mathcal K^L:=\{0,1,2\}^{|\mathcal I|}$。对 pattern $\bm\alpha=(\alpha_i)_{i\in\mathcal I}\in\mathcal K^L$，
$\alpha_i=0,1,2$ 依次表示 zone $i$ 取 \eqref{eq:three-piece-zone-L} 花括号中的第一、二、三项。
定义方向向量 $\bm u(\bm\alpha)\in\mathbb R^{|\mathcal I|}$ 与截距 $\beta_{\bm\alpha l}(\bm n,\bm z_l)$：
\begin{equation}
u_i(\bm\alpha):=
\begin{cases}
-p, & \alpha_i=0,\\
g-p, & \alpha_i=1,\\
0, & \alpha_i=2,
\end{cases}
\label{eq:direction-L}
\end{equation}
\begin{equation}
\beta_{\bm\alpha l}(\bm n,\bm z_l)
:=\sum_{i:\,\alpha_i=1}g\,v^{f}n_i
+\sum_{i:\,\alpha_i=2}\Big[p\,v^{f}n_i+(p-g)\,v^{m}z_{il}\Big].
\label{eq:intercept-L}
\end{equation}
并定义
\begin{equation}
\phi^L_{\bm\alpha,l}(\bm n,\bm z_l,\bm d)
:=\beta_{\bm\alpha l}(\bm n,\bm z_l)-\bm u(\bm\alpha)^\top\bm d.
\label{eq:affine-piece-L}
\end{equation}

\begin{lemma}[利润函数的 $3^{|\mathcal I|}$ 段仿射表示]\label{lem:profit-pieces-L}
设 $0\le g\le p$。则对任意 $l\in\mathcal S$、任意 $(\bm n,\bm z_l)$ 与任意 $\bm d\in\mathbb R^{|\mathcal I|}$，
\begin{equation}
\pi^L(\bm n,\bm z_l,\bm d)=\min_{\bm\alpha\in\mathcal K^L}\phi^L_{\bm\alpha,l}(\bm n,\bm z_l,\bm d).
\label{eq:profit-min-L}
\end{equation}
\end{lemma}
证明见附录~\ref{app:reformulation-D}。

与 \eqref{eq:direction} 类似，$\bm u(\bm\alpha)$ 只由 $(p,g,\bm\alpha)$ 决定，不含决策变量，$\beta_{\bm\alpha l}$ 关于 $(\bm n,\bm z_l)$ 线性，
所以每个 $\phi^L_{\bm\alpha,l}$ 关于 $(\bm n,\bm z_l,\bm d)$ 联合仿射，决策变量只出现在与 $\bm d$ 无关的截距里。
这里要求 $0\le g\le p$：$g\ge0$ 保证第一、二段的先后次序，$p-g\ge0$ 保证第二、三段的先后次序，这与 Model 部分对 $g$ 的设定一致。

对 $l\in\mathcal S$、$t\in\mathcal T_{l,\Omega}$ 与 $\bm\alpha\in\mathcal K^L$，局部需求集合 $\Lambda_l^t$ 与盒的上下界仍由 \eqref{eq:local-set} 与 \eqref{eq:box-bounds} 给出。定义
\begin{equation}
h^L_{lt}(\bm\alpha):=\max_{\bm d\in\Lambda_l^t}\ \bm u(\bm\alpha)^\top\bm d.
\label{eq:support-value-L}
\end{equation}

\begin{lemma}[局部最坏利润]\label{lem:local-worst-L}
设 $0\le g\le p$，$l\in\mathcal S$，$t\in\mathcal T_{l,\Omega}$。则对每个 $\bm\alpha\in\mathcal K^L$，\eqref{eq:support-value-L} 中的最大值存在且有限；
并且对任意 $(\bm n,\bm z_l)$，
\begin{equation}
\min_{\bm d\in\Lambda_l^t}\pi^L(\bm n,\bm z_l,\bm d)
=\min_{\bm\alpha\in\mathcal K^L}\Big\{\beta_{\bm\alpha l}(\bm n,\bm z_l)-h^L_{lt}(\bm\alpha)\Big\}.
\label{eq:worst-profit-pieces-L}
\end{equation}
\end{lemma}
证明见附录~\ref{app:reformulation-D}。

由 \eqref{eq:direction-L}，$\bm u(\bm\alpha)\le\bm 0$，又 $\Lambda_l^t\subseteq\mathbb R_+^{|\mathcal I|}$，所以
\begin{equation}
-h^L_{lt}(\bm\alpha)=\min_{\bm d\in\Lambda_l^t}\Big\{\sum_{i:\,\alpha_i=0}p\,d_i+\sum_{i:\,\alpha_i=1}(p-g)\,d_i\Big\}\ \ge 0.
\end{equation}
即处于第一、二段的 zone 在最坏需求下的最小加权需求，处于第三段的 zone 不贡献。
$h^L_{lt}(\bm\alpha)$ 与 $(\bm n,m,\bm z,\bm w)$ 无关，其计算与注~\ref{rem:h-socp} 相同：
把 \eqref{model:h-socp} 中的 $\bm g(\bm a)$ 换成 $\bm u(\bm\alpha)$，得到同样只含一个二阶锥约束的 SOCP。

引入 $\eta_{lt}\in\mathbb R$（$l\in\mathcal S$，$t\in\mathcal T_{l,\Omega}$），表示样本 $(l,t)$ 上的最坏运营利润（不含 repositioning cost），记 $\bm\eta:=(\eta_{lt})_{l,t}$。得到
\begin{equation}
\tag{MILP-L}
\label{model:finite-milp-L}
\begin{aligned}
\max_{\bm n,m,\bm z,\bm w,\bm\eta}\quad
&-c^f\sum_{i\in\mathcal I}n_i-c^m m-R(\bm w)
+\sum_{l\in\mathcal S}\frac{q_l}{N_{l,\Omega}}\sum_{t\in\mathcal T_{l,\Omega}}\eta_{lt}\\[0.4em]
\mathrm{s.t.}\quad
&(\bm n,m,\bm z,\bm w)\ \text{满足 \eqref{model:local-X} 的约束},\\
&\eta_{lt}\le\beta_{\bm\alpha l}(\bm n,\bm z_l)-h^L_{lt}(\bm\alpha),
\qquad\forall l\in\mathcal S,\ t\in\mathcal T_{l,\Omega},\ \bm\alpha\in\mathcal K^L,\\
&\eta_{lt}\in\mathbb R,\qquad\forall l\in\mathcal S,\ t\in\mathcal T_{l,\Omega}.
\end{aligned}
\end{equation}
$h^L_{lt}(\bm\alpha)$ 与 $\bm\alpha$ 都是常数，$R(\bm w)$ 关于 $\bm w$ 线性，故 \eqref{model:finite-milp-L} 是 MILP。
称满足 \eqref{model:local-X} 全部约束的 $(\bm n,m,\bm z,\bm w)$ 为\emph{可行决策}，其全体记为 $\mathcal X^L$。

\begin{theorem}[Charge-locally 的有限重构]\label{thm:reformulation-L}
设 $0\le g\le p$，$q_l>0$，$N_{l,\Omega}\ge1$，$\epsilon_l\ge0$（$l\in\mathcal S$），$\bar n_i,\bar m<\infty$。则：
\begin{enumerate}
\item $\mathcal X^L$ 非空有限。对每个 $(\bm n,m,\bm z,\bm w)\in\mathcal X^L$，\eqref{model:finite-milp-L} 的目标函数关于 $\bm\eta$ 的最大值等于 \eqref{model:ro-local} 的目标值，
      且最大值恰在 $\eta_{lt}=\min_{\bm d\in\Lambda_l^t}\pi^L(\bm n,\bm z_l,\bm d)$（对所有 $l,t$）时取到；
\item \eqref{model:dro-local}、\eqref{model:ro-local} 与 \eqref{model:finite-milp-L} 都存在最优解，且最优值相同；
\item $(\bm n,m,\bm z,\bm w)\in\mathcal X^L$ 是 \eqref{model:dro-local} 的最优决策，
      当且仅当存在 $\bm\eta$ 使 $(\bm n,m,\bm z,\bm w,\bm\eta)$ 是 \eqref{model:finite-milp-L} 的最优解；此时 $\bm\eta$ 由 (i) 中的取值唯一确定。
\end{enumerate}
\end{theorem}
证明见附录~\ref{app:reformulation-D}。

定理~\ref{thm:reformulation-L} 的含义与定理~\ref{thm:reformulation} 相同：第二组约束保证 $\eta_{lt}$ 不超过样本 $(l,t)$ 的局部最坏利润，
目标函数中 $\eta_{lt}$ 的系数为正，所以 hypograph 重构是精确的。

\begin{remark}\label{rem:local-theorem}
\begin{enumerate}
\item \textbf{$R(\bm w)$ 的处理。}$R(\bm w)$ 只依赖固定参数 $q_{kl}$ 与决策 $\bm w$，不含 $\eta_{lt}$，也不依赖需求分布，
      所以它不经过任何重构，原样保留在目标函数中。$\bm w$ 只出现在 \eqref{model:local-X} 的流平衡约束与目标函数里，不出现在 $\eta_{lt}$ 的约束中。
\item \textbf{与 charge-centrally 的关系。}pattern 个数从 $2^{|\mathcal I|}$ 增加到 $3^{|\mathcal I|}$，多出的一段来自增量补能成本 $g$。
      两个端点与 $0\le g\le p$ 的设定一致：$g=0$ 时第二段与第一段重合（斜率为 $p$、截距为 $0$）；$g=p$ 时第二段与第三段重合（斜率为 $0$、截距为 $p\,v^{f}n_i$）。
\end{enumerate}
\end{remark}

然而，\eqref{model:finite-milp} 与 \eqref{model:finite-milp-L} 仍然不能直接求解。
前者的约束个数是 $2^{|\mathcal I|}\sum_{l\in\mathcal S}N_{l,\Omega}$，后者是 $3^{|\mathcal I|}\sum_{l\in\mathcal S}N_{l,\Omega}$。
例如 $|\mathcal I|=30$ 时，每个样本分别对应约 $10^{9}$ 与 $2\times10^{14}$ 条约束，既无法逐条写出，也无法逐个预计算 $h_{lt}(\bm a)$ 与 $h^L_{lt}(\bm\alpha)$。
但这些约束中绝大多数不起作用：对给定的决策，$\eta_{lt}$ 的上界只由使右端最小的那个 pattern 决定，
即在样本 $(l,t)$ 的最坏需求下，每个 zone 处于利润函数的哪一段。
这提示我们只保留少量约束求解 MILP 的松弛问题，再检查被忽略的约束是否被违反，若有则补入，即 cutting plane method。
下一节将看到，检查被忽略的约束，恰好就是求解 RO model 中的内层最坏情形问题。
