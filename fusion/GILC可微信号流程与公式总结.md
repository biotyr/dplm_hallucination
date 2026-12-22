# GILC 可微信号引导流程与公式总结

> 论文：*Plug-and-Play Guidance for Discrete Diffusion Models via Gradient-Informed Logit Correction* (GILC)
> Dou et al., ICML 2026, arXiv:2606.06303
> 本文只整理**可微 oracle** 下的 GILC-DB 主线（黑箱 oracle 的 GILC-PG 见第 7 节），公式标注论文原编号。

---

## 1. 问题设定

预训练离散扩散模型 $p_\theta(\mathbf{x})$（mask 扩散 / 离散流均可），希望生成满足奖励 $r(\mathbf{x})$ 的序列，且不重训模型。引导目标是 KL 正则的奖励最大化（Eq. 5）：

$$
\tilde{p}_\beta^*(\mathbf{x}) = \arg\max_{p} \; \mathbb{E}_{\mathbf{x}\sim p}\big[r(\mathbf{x})\big] - \beta\, \mathcal{D}_{\mathrm{KL}}\big[p(\mathbf{x}) \,\|\, p_\theta^{\mathrm{pre}}(\mathbf{x})\big]
$$

最优引导反向过程（Eq. 6）与价值函数（Eq. 7）：

$$
\tilde{p}_\beta^*(\mathbf{z}_s|\mathbf{z}_t) = \frac{p_\theta(\mathbf{z}_s|\mathbf{z}_t)\exp(v(\mathbf{z}_t)/\beta)}{\sum_{\mathbf{z}_s} p_\theta(\mathbf{z}_s|\mathbf{z}_t)\exp(v(\mathbf{z}_t)/\beta)}, \qquad
v(\mathbf{z}_t) = \beta \log \mathbb{E}_{p_\theta(\mathbf{x}|\mathbf{z}_t)}\big[\exp(r(\mathbf{x})/\beta)\big] \approx \mathbb{E}[r(\mathbf{x})]
$$

**免训练的关键论证**：用平均场变分分布 $\tilde{p}(\mathbf{x}|\mathbf{z}_t)=\prod_\ell x_\theta^\ell$ 逼近真后验，KL 最小化目标（Eq. 10→11）**恰为预训练的 ELBO 损失（Eq. 4）**。因此预训练网络本身就是价值函数的代理，无需训 value network：

$$
v(\mathbf{z}_t) \approx \frac{1}{n}\sum_{i=1}^n r(\mathbf{x}^{(i)}), \quad \mathbf{x}^{(i)} \sim \tilde{p}(\mathbf{x}|\mathbf{z}_t) \qquad \text{(Eq. 12)}
$$

Taylor 展开使引导转移逐位点分解（Eq. 9, 附录 B.1），故引导可按 token 独立施加。

---

## 2. 符号表

| 符号 | 含义 |
|---|---|
| $\mathbf{z}_t$ | 当前（半掩码）序列状态 |
| $\boldsymbol{\eta} = \eta_\theta(\mathbf{z}_t, t)$ | 去噪网络输出的 clean-prediction logits，每位点 $K$ 维（$K$=词表+MASK） |
| $\mathbf{x}_\theta = \mathrm{Softmax}(\boldsymbol{\eta})$ | clean prediction（逐位点类别分布，即"概率矩阵"） |
| $\mathbf{g}$ | Gumbel(0,1) 噪声；$\tau$ 温度 |
| $\hat{\mathbf{x}}^{(i)}$ | GS+ST 第 $i$ 条采样序列（前向硬 one-hot） |
| $g_\eta$ | logit 修正向量（与 $\eta$ 同形） |
| $\beta$ | 引导强度（取倒数 $1/\beta$ 为 guidance scale） |
| $\alpha_t$ | 噪声调度，反向时 $\alpha_s > \alpha_t$，$m$ 为 [MASK] |

---

## 3. 每步反扩散的完整流程（Algorithm 1）

```
for t = T, ..., 1:
  ① η = η_θ(z_t, t)，  x_θ = Softmax(η)              # 模型信念
  ② GS+ST 采样 n 条硬序列 x̂⁽¹⁾...x̂⁽ⁿ⁾               # 变分代理采样
  ③ oracle 打分: r(x̂⁽ⁱ⁾)，取均值 ≈ v(z_t)            # 期望未来奖励
  ④ g_η = (1/n) Σ_i (∂r/∂x̂⁽ⁱ⁾)·(∂x̂⁽ⁱ⁾/∂η)           # 雅可比截断的梯度 (Eq.15)
  ⑤ η' = η + g_η/β，  x'_θ = Softmax(η')             # logit 修正
  ⑥ z_s ~ q(z_s | z_t, x'_θ)                          # 后验采样 (Eq.3)
输出 z_0 即生成序列
```

---

## 4. 核心公式逐条

### 4.1 GS+ST 采样（Eq. 13）

$$
\mathbf{x}_{\mathrm{soft}} = \mathrm{Softmax}\!\Big(\frac{\boldsymbol{\eta}+\mathbf{g}}{\tau}\Big), \quad
\mathbf{x}_{\mathrm{hard}} = \mathrm{onehot}\big(\arg\max \mathbf{x}_{\mathrm{soft}}\big), \quad
\hat{\mathbf{x}} = \mathbf{x}_{\mathrm{hard}} - \mathrm{sg}(\mathbf{x}_{\mathrm{soft}}) + \mathbf{x}_{\mathrm{soft}}
$$

前向给 oracle 硬 one-hot（与 oracle 训练分布一致），梯度走软通道（`sg()` 杀掉 $\mathbf{x}_{\mathrm{hard}}$ 的梯度，故 $\partial\hat{\mathbf{x}}/\partial\eta = \partial\mathbf{x}_{\mathrm{soft}}/\partial\eta$）。

### 4.2 雅可比截断（Eq. 14 → Eq. 15）

完整链式：

$$
\nabla_{\mathbf{z}_t} v(\mathbf{z}_t) \approx \frac{1}{n}\sum_{i=1}^n
\underbrace{\frac{\partial r(\hat{\mathbf{x}}^{(i)})}{\partial\hat{\mathbf{x}}^{(i)}}}_{\text{oracle 梯度}}
\underbrace{\frac{\partial \hat{\mathbf{x}}^{(i)}}{\partial \boldsymbol{\eta}}}_{\text{softmax Jacobian}}
\underbrace{\frac{\partial \boldsymbol{\eta}}{\partial \mathbf{z}_t}}_{\text{模型 Jacobian（丢弃）}}
$$

模型 Jacobian 条件数 ~$10^{4\text{–}5}$（Fig. 3，病态），借 SDS 思想截断：

$$
g_\eta \triangleq \frac{1}{n}\sum_{i=1}^n \frac{\partial r(\hat{\mathbf{x}}^{(i)})}{\partial\hat{\mathbf{x}}^{(i)}} \cdot \frac{\partial\hat{\mathbf{x}}^{(i)}}{\partial\boldsymbol{\eta}} \qquad \text{(Eq. 15)}
$$

### 4.3 逐位点、逐 token 闭式（softmax Jacobian 展开）

由 $\partial x_j/\partial \eta_k = x_j(\delta_{jk}-x_k)$，位点 $\ell$、token $k$ 上：

$$
g_{\eta,k} = \sum_j \frac{\partial r}{\partial\hat{x}_j}\, x_j(\delta_{jk}-x_k)
           = x_k\Big[\frac{\partial r}{\partial\hat{x}_k} - \sum_j \frac{\partial r}{\partial\hat{x}_j} x_j\Big]
$$

**性质**：每位点 $\sum_k g_{\eta,k} \equiv 0$。修正只做 token 间概率重分配，不整体改变模型置信度。

### 4.4 logit 修正与概率矩阵更新（Algorithm 1, B.2 定理）

$$
\boldsymbol{\eta}' = \boldsymbol{\eta} + \frac{g_\eta}{\beta}, \qquad
\mathbf{x}'_\theta = \mathrm{Softmax}(\boldsymbol{\eta}')
$$

指数倾斜形式（B.2 证明其严格等于 reward-tilted 最优后验，非启发式）：

$$
\tilde{p}_\beta^*(z_s{=}k \mid \mathbf{z}_t) \propto x_{\theta,k}\,\exp\!\big(g_{\eta,k}/\beta\big)
= \frac{\exp(\eta_k + g_{\eta,k}/\beta)}{\sum_j \exp(\eta_j + g_{\eta,j}/\beta)}
$$

### 4.5 后验采样落点（Eq. 3 / B.2）

- $z_t \neq m$（已揭示位）：恒等转移，**不受引导影响**；
- $z_t = m$（masked 位），目标 token $k \neq m$：

$$
q(z_s = k \mid \mathbf{z}_t, \mathbf{x}'_\theta) = \frac{(\alpha_s-\alpha_t)\,x'_{\theta,k} + (1-\alpha_t)\,\mathbb{1}[k=m]}{1-\alpha_t}
$$

噪声调度因子 $(\alpha_s-\alpha_t)/(1-\alpha_t)$ 与奖励无关；**全部引导效应集中于 $\mathbf{x}'_\theta = \mathrm{Softmax}(\eta + g_\eta/\beta)$ 一处**。

---

## 5. 数值小例子（3 token 代替 21）

```
模型 logits η = (1.0, 0.5, 0.0)          → 信念 x_θ = (0.506, 0.307, 0.186)   [A, G, W]
oracle 梯度 ∂r/∂x̂ = (−0.20, +0.10, +0.50)（W 提奖励，A 降奖励）
加权平均 ⟨∂r/∂x̂, x_θ⟩ = 0.0225

g_k = x_k·(∂r/∂x̂_k − 0.0225):
  g_A = 0.506·(−0.2225) = −0.113
  g_G = 0.307·(+0.0775) = +0.024
  g_W = 0.186·(+0.4775) = +0.089          （Σg = 0 ✓）

β = 1:  η' = (0.887, 0.524, 0.089)
修正后概率 x'_θ = (0.466, 0.324, 0.210)   → W: 0.186→0.210，A: 0.506→0.466
```

概率朝奖励方向移动，但受 softmax 归一化与 β 约束，先验未被一次性推翻。

---

## 6. 为什么采样而非 argmax 取信号

| 前向取信号方式 | 有梯度 | 无偏 | 论文对应 |
|---|---|---|---|
| 软 $x_\theta$ 直接评（$n{=}1$，无噪声）: $g_\eta = \nabla_\eta r(\mathrm{softmax}(\eta))$ | ✓ | ✗ 乐观偏差 → 平台期 | DE baseline（Li et al. 2024） |
| 硬 argmax，无软通道 | ✗ 无信号 | — | 数学上不可行 |
| 确定性 ST（去 Gumbel） | ✓ | ✗ 同上，$n{>}1$ 退化 | 等价于第一行 |
| **Gumbel-argmax × n（GILC-DB）** | ✓ | 随 $n$ 收敛 | 论文正主 |
| 硬采样 + 组内优势（GILC-PG） | 统计梯度 | 同上 | 黑箱版 |

机制：中后期 $x_\theta \approx$ one-hot，argmax 序列是信念众数，其奖励高于采样实现的真实期望 → 状态价值被系统性高估 → 引导信号衰减（Fig. 2a：DE 的 $L_1$ 误差恒 ~1.0；Fig. 2b：clean-prediction + 多采样 8.0 vs 确定性 6.4）。

---

## 7. 黑箱 oracle 兜底：GILC-PG（Eq. 16–17）

oracle 只对离散序列返回标量。log-derivative trick：

$$
\nabla_\eta\, \mathbb{E}_{\tilde{p}}[r] = \mathbb{E}_{\tilde{p}}\big[r(\mathbf{x})\, \nabla_\eta \log \tilde{p}(\mathbf{x}|\mathbf{z}_t)\big], \qquad \log\tilde{p} = \sum_\ell \log x_\theta^\ell \;(\text{逐位点交叉熵})
$$

GRPO 组内相对优势降方差：

$$
g'_\eta = \frac{1}{n}\sum_{i=1}^n A_i\, \frac{\partial \log\big(x_\theta(\mathbf{z}_t,t),\, \mathbf{x}^{(i)}\big)}{\partial \boldsymbol{\eta}}, \qquad
A_i = \frac{r^{(i)} - \mathrm{mean}(r^{(1:n)})}{\mathrm{std}(r^{(1:n)})}
$$

log-softmax 闭式 $\nabla_\eta \log p(k) = \mathrm{onehot}(k) - p$，因 $\sum_i A_i = 0$，位点更新严格等价于：**每个采样 token 的 logit 加上 $A_i/n$**。高分（相对组内）拉近、低分推远。

**DB vs PG**：DB pathwise 梯度、oracle 须可微、每步 5 次 oracle 调用；PG score-function 梯度、oracle 黑箱、每步 20 次（Tab. 2）。

---

## 8. 蛋白设计应用要点（binder 场景）

- **管线**：蛋白序列离散扩散先验（如 DPLM-2）+ AF-Multimer ipTM/pAE 可微 oracle → GILC-DB；docking/Rosetta 能量黑箱 → GILC-PG。
- **β 平衡的是**"AF 置信度 vs 序列自然性"，**不是**"结合 vs 自折叠"；后者需在奖励内部设计，如 $r = \mathrm{ipTM} - \lambda\cdot\text{链内pAE}$。
- **算力**：AF-Multimer 前向+反传昂贵，实践上蒸馏轻量代理 oracle 做引导，AF 只做末端独立重打分（guidance/evaluation oracle 分离，防泄漏）。
- **已知风险**：变分代理的逐位点独立（mean-field）假设低估界面 epistasis（论文自述局限）；强引导可穿透先验产生 AF 幻觉界面 → 保留离散序列末端过滤。

---

## 9. 一句话总结

**GILC-DB = 在每个反扩散步，从模型自身信念采 n 条硬序列、由可微 oracle 打分取期望，将 oracle 梯度经 softmax Jacobian 截断为 logit 修正 $g_\eta$，以 $\eta' = \eta + g_\eta/\beta$ 把采样分布指数倾斜向高奖励方向（$\tilde p^*_\beta \propto x_\theta \cdot e^{g_\eta/\beta}$），同时保留预训练先验的流形约束——零训练、单轨迹、严格等价于 reward-tilted 最优后验。**
