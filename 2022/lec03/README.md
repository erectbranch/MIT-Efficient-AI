# Lecture 03 - Pruning and Sparsity (Part 1)

> [Lecture 03 - Pruning and Sparsity (Part I) | MIT 6.S965](https://youtu.be/sZzc6tAtTrM)

> [EfficientML.ai Lecture 3 - Pruning and Sparsity (Part I) (MIT 6.5940, Fall 2023, Zoom recording)](https://youtu.be/95JFZPoHbgQ?si=rHYkeGoQoZZTnyVa)

> [A Survey on Deep Neural Network Pruning: Taxonomy, Comparison, Analysis, and Recommendations 논문(2023)](https://arxiv.org/abs/2308.06767)

레지스터 파일(register file) 접근 에너지를 1로 두면, SRAM cache 비용은 5배, DRAM access 비용은 약 640배이다.

![energy cost](images/energy_cost.png)

즉, 데이터 접근이 많이 필요하면 그만큼 에너지를 더 많이 필요로 한다. 이는 주로 다음 최적화를 통해 개선한다.

- model/activation size 줄이기

- workload 줄이기(data를 빠르게 compute resources에 공급)

- compiler/scheduler 개선하기

- locality 활용하기

- cache에 더 많은 data를 보관하기

이번 정리에서는 모델을 수정하는 방식의 최적화인 **pruning**(가지치기)을 살펴볼 것이다.

---

## 3.1 Iterative Pruning and Fine-tuning

> [Learning both Weights and Connections for Efficient Neural Networks 논문(2015)](https://arxiv.org/abs/1506.02626)

다음은 iterative pruning의 과정을 나타낸 도식이다.

| Stage | Description |
| :---: | --- |
| ![pruning](images/pruning.png) | (1) over-parameterized 모델 학습 <br> (2) 중요하지 않은 가중치 제거 <br> (3) 정확도 손실을 미세조정(finetuning)으로 보완<br><br>(2), (3) 과정을 반복 |

다음은 AlexNet에 세 가지 다른 pruning을 적용했을 때 정확도 손실을 보여준다.

- 단순 pruning: 80% 제거에서 4%가 넘는 손실이 발생한다.

- iterative pruning + fine-tuning: 90% 이상 제거 후에도, 1% 미만의 손실을 유지한다.

![pruning accuracy loss](images/pruning_fine_tuning.png)

> **Note**: pruning에 따른 가중치 분포 차이
> 
> - pruning 전에는 주로 정규 분포와 유사한 히스토그램을 가진다.
>
> - iterative 과정으로 분포가 smooth해진다.
>
> | Method | Distribution |
> | :---: | :---: |
> | Pruning | ![pruning parameters 1](images/pruning_parameters.png) |
> | Pruning + Fine-tuning | ![pruning parameters 2](images/pruning_parameters.png) |

---

### 3.1.2 CNN + Pruning Results

다음은 여러 network에 pruning을 적용한 이후 지표를 나타낸다.

![weight pruning results](images/weight_pruning_result.png)

- AlexNet, VGG-16: 9배, 12배 이상 파라미터 수 감소

반면, GoogleNet, ResNet, SqueezeNet과 같은 compressed model에서는 큰 효과를 보지 못했다. (이들은 주로 양자화를 활용해서 최적화)

---

## 3.2 Formulate Pruning

pruning을 위해선, 0이 아닌 가중치 수에 대한 threshold $N$ 으로 정규화하는 설계가 필요하다.

$$ \underset{W_p}{\mathrm{argmin} }{L(\mathbf{x}; W_p)} $$

$$ s.t. {||W_{p}||}_{0} \le N $$


- $W_{p}$ : pruned weights

- $N$ : threshold

> s.t.: subject to

> L0-norm: = \#nonzeros (단, L0는 미분 불가능)

---

## 3.3 What, How, When, How often to prune

> [The Lottery Ticket Hypothesis: A survey](https://roberttlange.com/posts/2020/06/lottery-ticket-hypothesis/)

다음은 방법론에 따라서 pruning을 여러 갈래로 분류한 그림이다.

![pruning overview](images/pruning_overview_2.png)

---

## 3.4 Pruning Granularity

추론 시스템 관점에서는 주로 granularity(structured vs unstructured)로 분류한다.

|| Unstructured<br/>(weight-wise) | Structured<br/>(Channel, Kernel, Layer, ...) |
| :---: | :---: | :---: |
| | ![unstructured](images/8_8_matrix_unstructured.png) | ![structured](images/8_8_matrix_structured.png) |
| compression ratio | 크다 | 작다 | 
| acceleration | **어렵다** | **비교적 쉽다** |

다음은 다양한 pruning granularity의 예시이다.

| Fine-grained | Pattern-based | Vector-level | Kernel-level | Channel-level |
| :---: | :---: | :---: | :---: | :---: |
| ![fine-grained](images/pruning_granularities_1.png) | ![pattern-based](images/pruning_granularities_2.png) | ![vector-level](images/pruning_granularities_3.png) | ![kernel-level](images/pruning_granularities_4.png) | ![channel-level](images/pruning_granularities_5.png) |

> 좌측일수록 fine-grained, 우측일수록 coarse-grained

---

### 3.4.1 Pattern-based Pruning: N:M sparsity

> [Accelerating Sparse Deep Neural Networks 논문(2021)](https://arxiv.org/abs/2104.08378)

대표적으로 NVIDIA GPU는 **2:4 sparsity**, 4개의 parameter로 이루어진 그룹에서 paramter 2개가 0일 때의 가속을 지원한다.

![hardware support for sparsity](images/a100_gpu_sparsity.png)

---

## 3.5 Pruning Criterion

pruning할 가중치를 선택하기 위한 중요도 설계도 다양하게 연구되어 왔다.

---

### 3.5.1 Magnitude-based Pruning

> [Learning Both Weights and Connections for Efficient Neural Networks 논문(2015)](https://arxiv.org/abs/1506.02626)

> [Learning Structured Sparsity in Deep Neural Networks 논문(2016)](https://arxiv.org/abs/1608.03665)

휴리스틱 기반의 접근법으로, 파라미터의 **magnitude**를 중요도로 활용한다. 다음 행렬을 바탕으로 여러 norm을 적용한 예제를 살펴보자.

```math
\begin{bmatrix} 3 & -2 \\ 1 & -5 \end{bmatrix}
```

- **L1-norm**

| Granularity | Example |
| :---: | :---: |
| **Element-wise** | ![magnitude-based example 1](images/magnitude-based_1.png) |
| **Row-wise** | ![magnitude-based example 2](images/magnitude-based_2.png) |

> **row-wise**: row 집합 $S$ 단위로 중요도 계산

- **L2-norm**

| Granularity | Example |
| :---: | :---: |
| **Row-wise** | ![magnitude-based example 3](images/magnitude-based_3.png) |

> **Note**: **Lp-norm** **criterion**
>
> $$ \|\mathbf{W} ^{(S)} \| _p = \left( \sum_{i \in S} \| w_i \| ^p \right) ^{1/p} $$

---

### 3.5.2 Gradient-based: First-Order Taylor Expansion

> [Gate Decorator: Global filter pruning method for accelerating deep convolutional neural networks 논문(2019)](https://arxiv.org/abs/1909.08174)

> **Note**: **Gradient-based pruning**
>
> magnitude-based pruning은 (대체로 잘 동작하지만) 다음 레이어나 최종 출력에 미치는 영향을 중요도에서 직접 고려하지 못한다.
>
> 대신 가중치를 제거하거나 작은 변화( **perturbation** $\triangle w$ )를 추가했을 때 손실 변화를 중요도로 활용할 수 있다.
>
> $$ \triangle \mathcal{L} = \mathcal{L} (w + \triangle w) - \mathcal{L}(w) = {\nabla}_w \mathcal{L} \triangle w $$

Gate Decorator 논문은 **Gate Batch Normalization**(GBN)을 활용한 channel pruning을 제안하였다.

![GBN filter pruning](images/GBN_channel_pruning.png)

<table>
<tr>
<td style="font-weight: bold;"> Batch Normalization </td> <td style="font-weight: bold;"> Gate Batch Normalization </td>
</tr>
<tr>
<td> 

$$\hat{z} = \frac{z_{in} - \mu _B}{\sqrt{\sigma _B^2 + \epsilon}}$$

$$z_{out} = \gamma \hat{z} + \beta$$

</td>
<td> 

$$z_{out} = \vec{\phi}(\gamma \hat{z} + \beta)$$

</td>
</tr>
</table>

> 학습 가능한 scaling factor $\phi$ 를 곱해준다. (L1-norm으로 0으로 유도) 
>
> $$\mathcal{L}_{tock} = \mathcal{L} + \lambda \sum_{\phi \in \Phi} |\phi|$$

이후 특정 필터의 gate가 0이 되었을 때 손실 함수의 변화(중요도)를, 테일러 전개로 근사하여 구한다.

$$ \triangle \mathcal{L_{\Omega}} (\phi) = | \mathcal{L_{\Omega}} (\phi) - \mathcal{L_{\Omega}} (0) | $$

$$\Theta(\phi_i) = \sum_{(X, Y) \in \mathcal{D}} \left| \frac{\partial \mathcal{L}}{\partial \phi_i} \phi_i \right|$$

> **Note**: residual에서 채널 차원이 불일치하지 않도록, 그룹 단위로 필터를 제거한다.
>
> ![GBN group](images/GBN_group.png)

---

### 3.5.3 Gradient-based: Connection Sensitivity

> [SNIP: Single-shot Network Pruning based on Connection Sensitivity 논문(2018)](https://arxiv.org/abs/1810.02340)

SNIP 논문은 가중치의 크기( $\mathrm{w}$ )와 연결의 유무( $\mathrm{c}$ )로 중요도를 모델링한 **connection sensitivity**를 제안하였다. 연결 상태 $\mathrm{c}$ 를 1(연결 존재), 0(연결 없음)으로 정의하면, 가중치를 $\mathrm{c} \odot \mathrm{w}$ 로 표현할 수 있다. 

다음은 중요도를 $j$ 번째 연결을 제거했을 때 손실 함수의 기울기 변화를 나타내는 수식이다.

- $\mathbf{e} _j$ : $j$ 번째 가중치 연결에서만 1이고, 나머지는 0인 단위 벡터

$$\Delta L_j(\mathbf{w}; \mathcal{D}) = L(\mathbf{1} \odot \mathbf{w}; \mathcal{D}) - L((\mathbf{1} - \mathbf{e} _j) \odot \mathbf{w}; \mathcal{D})$$

그러나 $c_j$ 가 0과 1의 이산적이므로, 이분을 위해 $c_j \in \{0, 1\}$ 의 연속 변수로 두고 기울기를 구한다.

$$g_j(\mathbf{w}; \mathcal{D}) = \left. \frac{\partial L(\mathbf{c} \odot \mathbf{w}; \mathcal{D})}{\partial c_j} \right|_{\mathbf{c}=\mathbf{1}} = \lim_{\delta \to 0} \left| \frac{L(\mathbf{c} \odot \mathbf{w}; \mathcal{D}) - L((\mathbf{c} - \delta \mathbf{e} _j) \odot \mathbf{w}; \mathcal{D})}{\delta} \right|_{\mathbf{c}=\mathbf{1}}$$

> $c_j$ 가 $1 \to 1-\delta$로 미세하게 변할 때 손실 기울기 계산으로 근사

다음은 $j$ 번째 가중치의 connection sensitivity $s_j$ 이다.

$$ s_j(w; \mathcal{D}) = { {|g_{j}(\mathrm{w};\mathcal{D})|} \over { { {\sum}^m_{k=1} } |g_k(\mathrm{w};\mathcal{D})|} } $$

---

### 3.5.4 Hessian-based: Second-Order Taylor Expansion

> [Optimal Brain Damage 논문(1989)](https://proceedings.neurips.cc/paper/1989/hash/6c9882bbac1c7093bd25041881277658-Abstract.html)

> [Second order derivatives for network pruning: Optimal Brain Surgeon 논문(1992)](https://proceedings.neurips.cc/paper/1992/hash/303ed4c69846ab36c2904d3ba8573050-Abstract.html)

> [Group Fisher Pruning for Practical Network Compression 논문(2021)](https://arxiv.org/abs/2108.00708)

> [SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot 논문(2023)](https://arxiv.org/abs/2301.00774)

오래 전(OBD, OBS)부터 활용된, 손실 함수의 2차 테일러 근사를 활용하는 방법이다.

$$ \mathcal{L} (w + \triangle w) - \mathcal{L}(w) = {\nabla}_w \mathcal{L} \triangle w + { {1} \over {2} } {\triangle}w^{T}H \triangle w $$

- $H  = {\triangle}_w^2 \mathcal{L}(w)$

- 신경망이 수렴한다고 가정하면, first-order 항은 0에 가까운 값으로 무시할 수 있다.

단점은 **Hessian matrix**의 계산 비용이 매우 크다는 점이다. Group Fisher Pruning 논문은 **fisher information**을 활용한 근사로 계산 비용을 줄였다.

---

## 3.6 Activation-based Pruning Criterion

가중치와 손실 변화만을 관찰하는 pruning 방법에서 벗어나, 입출력을 활용하는 pruning 방법이 제안되었다.

---

### 3.6.1 Average-Percentage-Of-Zero-based Pruning(APoZ)

> [Network Trimming: A Data-Driven Neuron Pruning Approach towards Efficient Deep Architectures 논문(2016)](https://arxiv.org/abs/1607.03250)

Network Trimming 논문은 output activation에서 0의 비율을 활용하였다.  (**Average Percentage of Zeros**(APoZ))

예를 들어 다음과 같은 output activations가 있다고 하자.

| Batch 1 | Batch 2 |
| :---: | :---: |
| ![channel pruning example](images/channel_pruning_ex_1.png) | ![channel pruning example](images/channel_pruning_ex_2.png)  |

이때 각 배치마다 0의 비율을 계산하면 다음과 같다. 0의 비율이 가장 많은 channel 2를 제거한다.

- channel 0

  - batch 1 \#zeros: 5

  - batch 2 channel 0 \#zeros: 6

$$ { {5+6} \over {2 \cdot 4 \cdot 4} } = {11 \over 32} $$

- channel 1

  - batch 1 \#zeros: 5

  - batch 2 \#zeros: 7

$$ { {5+7} \over {2 \cdot 4 \cdot 4} } = {12 \over 32} $$

- channel 2

  - batch 1 \#zeros: 6

  - batch 2 \#zeros: 8

$$ { {6+8} \over {2 \cdot 4 \cdot 4} } = {14 \over 32} $$

---

### 3.6.2 Regression-based Pruning: Reconstruction Error

> [Channel Pruning for Accelerating Very Deep Neural Networks 논문(2017)](https://arxiv.org/abs/1707.06168)

위 논문은 feature map이 갖는 redundancy에 주목하였다. 채널을 제거한 뒤 다음 레이어가 전달받는 입력(제거한 레이어의 출력)이 최대한 변화하지 않는 것을 목표로 한다.

- $\beta$ : 마스크 설정 (LASSO 회귀 = L1 정규화 활용)

```math
s.t. \quad {||\beta||}_{0} \le N_{c}
```

> $N_{c}$ : \#nonzero channels

- $\beta_i$ 가 0이 되면 채널을 제거한다.

```math
{\mathrm{arg} }\underset{W, {\beta} }{\mathrm{min} }{||Z-\hat{Z}||}^{2}_{F} = || Z - \sum_{c=0}^{c_{i}-1}{||{ {\beta}_{c}X_{c}{W_{c} }^{T} }||}^{2}_{F}
```

| Before Pruning ( 출력 $Z$ ) | After Pruning ( 출력 $\hat{Z}$ ) |
| :---: | :---: |
| ![original output](images/original_output.png) | ![pruned output](images/pruned_output.png) |

---

### 3.6.3 Entropy-based Pruning

> [An entropy-based pruning method for cnn compression 논문(2017)](https://arxiv.org/abs/1706.05791)

위 논문에서는 필터가 만약 0 혹은 이와 유사한 값만 출력할 경우, 해당 채널은 entropy가 낮다고 가정하고 entropy가 높은 top $k$ 필터만 보존하는 방법을 제안하였다.

![entropy-based pruning](images/entropy-based.png)

각 필터에 대한 entropy 계산은 다음 절차로 이루어진다.

**(1)** output activation에 GAP(Global Average Pooling)를 적용해 1차원 벡터 획득

**(2)** 여러 학습 데이터에서 (1)을 수집하여 행렬 구성

**(3)** 각 채널별 값의 분포를 $m$ 개의 구간(bin)으로 나누고, 값이 각 구간에 속할 확률 $p_i$ 계산

**(4)** 각 채널의 entropy를 계산한다.

$$ H_j = -\sum_{i=1}^{m} p_i \log p_i $$

> APoZ 대비 '0에 매우 가깝지만 0이 아닌 값을 주로 갖는 필터'를 제거하는 데 효율적이다.

---