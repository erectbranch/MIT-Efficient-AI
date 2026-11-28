# Lecture 04 - Pruning and Sparsity (Part II)

> [Lecture 04 - Pruning and Sparsity (Part II) | MIT 6.S965](https://youtu.be/1njtOcYNAmg)

> [EfficientML.ai Lecture 4 - Pruning and Sparsity (Part II) (MIT 6.5940, Fall 2023, Zoom recording)](https://youtu.be/sDJymyfAOKY?si=uXQDRHl50SIk-37Y)

---

## 4.1 Pruning Ratio

> [AMC: AutoML for Model Compression and Acceleration on Mobile Devices 논문(2018)](https://arxiv.org/abs/1802.03494)

다음은 CIFAR-10으로 학습한 VGG-11 모델의 6개 레이어(L0\~L5)를 대상으로, pruning 시 정확도 변화(민감도)를 조사한 실험이다.(sensitivity analysis)

![VGG-11 pruning](images/VGG11_pruning.png)

- pruning ratio $r \in \lbrace 0, 0.1, 0.2, ..., 0.9  \rbrace$ 

- 정확도 감소( ${\triangle} {Acc}_{r}^{i}$ )가 제일 큰 레이어는 L0이다. 즉, L0 레이어가 제일 pruning에 민감하다.

단, 이러한 분석으로 얻은 pruning ratio는 최적이 아닌 한계를 갖는데, 이유는 레이어의 특징과 레이어 사이의 interaction이 고려되지 않기 때문이다.

> 예를 들어 레이어 크기가 작을 경우, pruning ratio가 커도 정확도 감소가 비교적 작다.

---

## 4.2 Finding Pruning Ratio: Learn to Prune

이후, 최적의 pruning ratio를 찾고자 하는 다양한 연구가 시도되었다.

---

### 4.2.1 Reinforcement Learning based Pruning: AMC

> [AMC: AutoML for Model Compression and Acceleration on Mobile Devices 논문(2018)](https://arxiv.org/abs/1802.03494)

> **Agent**(에이전트): **Environment**(환경)을 관찰하여 얻은 **state**(상태) 값 및 **policy**(정책)를 토대로 **action**(행동)을 결정한다. 
>
> - 때때로 행동에 대한 **reward**(보상)을 받는다.
>
> - policy: state를 입력으로 받아서, 출력으로 agent가 수행해야 하는 행동을 반환하는 함수

**AMC**(AutoML for Model Compression) 논문에서는, 최적의 pruning ratio를 **Reinforcement Learning**(강화 학습) 기반으로 탐색한다.

![AMC](images/AMC.png)

- Agent: 레이어 $t$ 의 embedding state $s_t$ 를 입력으로, action인 sparsity ratio $a_t$ 를 출력한다.

  - embedding state $s_t = [N, C, H, W, i, ...]$

  > DDPG = Deep Deterministic Policy Gradient

- Reward: $-Error$ (error rate)로 정의된다.

  이때, 제약조건(latency, FLOPs, model size 등)을 고려하는 패널티를 부여할 수 있다.

  > e.g., $R_{FLOPs} = -Error \cdot log(FLOPs)$

  > 제약조건을 만족하지 않는 경우, Reward 값으로 $-\infty$ 를 준다.

```math
R = \begin{cases} -Error, & if \ \mathrm{satisfies} \ \mathrm{constraints} \\ -\infty , & if \ \mathrm{not} \end{cases}
```

---

#### 4.2.1.1 Sparsity Pattern Across Layers

다음은 ImageNet-1으로 학습한 ResNet-50에서 레이어별 획득한 density이다. 

> density = \#non-zero_weights / \#weights

이때, iterative pruning을 4 stage 동안 수행했다. (stage마다 전체 density를 각각 $[50\%,35\%,25\%,20\%]$ 으로 설정)

![AMC sparsity ratio](images/AMC_sparsity_ratio.png)

> x축: layer index, y축: density. **density 값이 클수록 sparsity ratio가 작다 = 더 민감하다.**

| | | |
| :---: | --- | --- |
| **Peaks** | 대부분 1x1 convolution(**pointwise**) | **pruning에 민감**하다. |
| **Crests** | 대부분 3x3 convolution(**depthwise**) | **pruning에 덜 민감**하며, 공격적인 가지치기가 가능하다. |

즉, 강화학습의 결과를 통해, 3x3 convolution을 더 가지치기하는 것이 효율적임을 알 수 있다.
 
---

#### 4.2.1.2 Speedup Mobile Inference

ImageNet으로 학습한 MobileNet 대상으로 획득한 모델을 실제 추론하여 얻는 speedup 성능이다.

- Galaxy S7 Edge 추론에서, 25%의 pruning ratio로 1.7x speedup 획득

![AMC result](images/AMC_result.png)

> 입력과 출력 모두 3/4씩 줄어드는 효과이므로, quadratic한 speedup을 획득하게 된다.

---

### 4.2.2 Rule based Pruning: NetAdapt

> [NetAdapt: Platform-Aware Neural Network Adaptation for Mobile Applications 논문(2018)](https://arxiv.org/abs/1804.03230)

**NetAdapt**에서는 feedback loop 기반으로 최적의 pruning ratio를 탐색한다.

- 목표: 제약 조건(e.g., latency, energy, ...)을 만족하며 최고 정확도를 갖는 레이어별 pruning ratio

먼저 1 iteration마다 단일 레이어를 대상으로 pruning하며, 모델의 latency(제약조건)가 $\triangle R$ 만큼 줄어들 때까지 수행한다. (latency는 LUT를 통해 측정)

> \#pruned_models = \#iterations

| original model | NetAdapt Iterative Pruning |
| :---: | :---: |
| ![NetAdapt layers filters](images/netadapt_layer_filter.png) | ![NetAdapt](images/NetAdapt.png) |

- pruning 후, 짧게 10k iteration 동안만 fine-tuning하여 성능을 측정한다.

- 가장 높은 정확도를 갖는 모델은 다음 iteration의 초기 모델이 된다.

모든 iteration이 끝나면, 가장 높은 성능의 모델을 대상으로 long-term fine-tuning 후 성능을 측정한다.

---

### 4.2.3 Regularization based Pruning

> [Learning both Weights and Connections for Efficient Neural Networks 논문(2015)](https://arxiv.org/abs/1506.02626)

> [Learning Efficient Convolutional Networks through Network Slimming 논문(2017)](https://arxiv.org/abs/1708.06519)

> [A Systematic DNN Weight Pruning Framework using Alternating Direction Method of Multipliers(2018)](https://arxiv.org/abs/1804.03294)

fine-tuning 및 training 과정에서, loss function에 **regularization** 항을 추가하여 sparsity를 향상시킬 수 있다.

- 가장 대표적으로 **L1**, **L2 Regularization**를 사용하는 weight pruning은, 다음과 같이 정의할 수 있다.

  | Regularization | Loss Function |
  | :---: | --- |
  | L1-Regularization | $L' = L(x; W) + \lambda \|W\|$ |
  | L2-Regularization | $L' = L(x; W) + \lambda \|\|W\|\|{}^2$ |

---

### 4.2.4 Meta-Learning based Pruning: MetaPruning

> [MetaPruning: Meta Learning for Automatic Neural Network Channel Pruning 논문(2019)](https://arxiv.org/abs/1903.10258)

MetaPruning 논문에서는 최고 성능의 모델을 획득하기 위해, 가지치기된 구조를 입력으로 대응되는 가중치를 생성하는 **meta network**를 학습한다. 

> 논문에서는 channel pruning 문제를, 제약조건을 만족하면서 loss가 최소화되는 channel width의 집합으로 정의한다.
>
>  $$ (c_1, c_2, \cdots, c_l)^{*} = \underset{c_1, c_2, \cdots, c_l}{\arg\min} \mathcal{L}(\mathcal{A}(c_1, c_2, \cdots, c_l ; w)) $$
>
>  $$ s.t. \quad C < \mathrm{constraint} $$
>
>  > $c_l$ : $l$ 번째 레이어의 channel width, $C$ : cost(FLOPs, latency 등)

MetaPruning은 meta network인 **PruningNet**을 학습하는 단계와, PruningNet을 사용해 제약조건을 만족하며 최고 정확도를 갖는 모델의 탐색 단계로 구성된다.

| (Step 1) Training | (Step 2) Searching |
| :---: | :---: |
| ![MetaPruning training](images/MetaPruning_1.png) | ![MetaPruning Search](images/MetaPruning_2.png)

> 최적 모델의 탐색 알고리즘으로는 evolutionary search를 사용한다. 

---

#### 4.2.4.1 Meta Network: PruningNet

두 개의 fully-connected layer를 갖는 모델로 구성된 **PruningNet**은, 입력으로 encoding vector $(c_1, c_2, \cdots, c_l)$ 를 받아서, 출력으로는 생성한 pruned network의 가중치 $W$ 를 반환한다.

> training iteration마다 무작위로 channel width 조합을 생성한다.

$$ W = \mathrm{PruningNet}(c_1, c_2, \cdots, c_l) $$

![PruningNet connected](images/PruningNet_connected_with_pruned_network.png)

이후 pruned model은 Reshape 연산을 통해, PruningNet에서 입력으로 받은 $(c_1, c_2, \cdots, c_l)$ 와 동일한 출력 채널 수를 갖도록 구성된다. 

- 해당 모델에 입력 이미지 배치를 통과시켜 loss를 계산하고, 연결된 PruningNet의 가중치를 업데이트한다.

---

## 4.3 Lottery Ticket Hypothesis

> [The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks 논문(2019)](https://arxiv.org/abs/1803.03635)

> [THE LOTTERY TICKET HYPOTHESIS: FINDING SPARSE, TRAINABLE NEURAL NETWORKS](https://ndey96.github.io/deep-learning-paper-club/slides/Lottery%20Ticket%20Hypothesis%20slides.pdf)

**Lottery Ticket Hypothesis**(LTH)는, 희소화된 네트워크를 from scratch( $W_{t=0}$ )부터 다시 학습했을 경우 갖는 성능에 의문을 제기한다.

- original pruned model: 90% accuracy 가정

| Pruned Model+From Scratch | Winning Ticket |
| :---: | :---: |
| ![pruned model](images/lottery_ex_2.png) | ![winning ticket](images/lottery_ex_3.png) |
| 60% 정확도로, 전보다 낮은 성능 획득 | 90% 정확도로, 전보다 적은 학습만으로도 기존 이상의 성능 획득 |

즉, 기존 dense model보다 희소하면서, 적은 학습만으로도 기존 이상의 성능을 갖는 sub-network가 존재할 수 있다는 것이 LTH의 주장이다.

---

### 4.3.1 Iterative Magnitude Pruning

winning ticket을 찾는 가장 대표적인 방법으로, **Iterative Magnitude Pruning**이 존재한다.

> 성능 면에서 one-shot pruning 방법보다는, 여러 차례 과정을 반복하는 **Iterative Pruning**이 효과적이다.
>
> ![iterative pruning](images/iterative_pruning.png)

다음은 iterative magnitude pruning 방법을 통해 winning ticket을 찾는 과정이다.

| | | |
| --- | --- | --- |
| Step 1 | dense model training<br/> $\rightarrow$ pruning<br/> $\rightarrow$ random initialization<br/>(**same sparsity mask**) | ![iterative magnitude pruning 1](https://github.com/erectbranch/MIT-Efficient-AI/blob/master/2022/lec04/summary01/images/iterative_magnitude_pruning_1.png) |
| Step 2 | training $\rightarrow$ pruning | ![iterative magnitude pruning 2](https://github.com/erectbranch/MIT-Efficient-AI/blob/master/2022/lec04/summary01/images/iterative_magnitude_pruning_2.png) |
| Step 3 | random initialization<br/>(**same sparsity mask**) | ![iterative magnitude pruning 3](https://github.com/erectbranch/MIT-Efficient-AI/blob/master/2022/lec04/summary01/images/iterative_magnitude_pruning_3.png) |
| Step 4 | Repeat Step 2-3 | |

> 이러한 Iterative Magnitude Pruning 방법에서는, 수렴까지 학습을 위한 비용이 소모된다는 단점에 주의해야 한다.

---

### 4.3.4 Limitation

> [Stabilizing the Lottery Ticket Hypothesis 논문(2019)](https://arxiv.org/abs/1903.01611)

> [One ticket to win them all: generalizing lottery ticket initializations across datasets and optimizers 논문(2019)](https://arxiv.org/abs/1906.02773)

하지만 한계점으로, (MNIST, CIFAR-10과 같은) 작은 데이터셋이 아니라 ImageNet과 같이 거대한 데이터셋에서는 정확도를 복구하지 못했다. 

![scaling limitation](https://github.com/erectbranch/MIT-Efficient-AI/blob/master/2022/lec04/summary01/images/lottery_imagenet.png)

대안으로 특정 iteration까지 학습한 가중치( $W_{t=k}$ )를 활용하여, fine-tuning으로 정확도를 회복할 수 있다.

---

## 4.4 Pruning at Initialization(PaI)

보다 훈련 비용을 낮추기 위해, 훈련 전에 먼저 winning ticket을 찾는 **Pruning at Initialization**(PaI, a.k.a. Foresight Pruning) 방법이 제안되었다.

| Method | Description |
| --- | --- |
| Pruning after Training(PaT) | ![Traditional](https://github.com/erectbranch/MIT-Efficient-AI/blob/master/2022/lec04/summary01/images/SNIP_vs_traditional_1.png) |
| Pruning at Initialization(PaI) | ![PaI](https://github.com/erectbranch/MIT-Efficient-AI/blob/master/2022/lec04/summary01/images/SNIP_vs_traditional_2.png) |

---

### 4.4.1 SynFlow: Preserving Gradient Flow

> [Picking Winning Tickets Before Training by Preserving Gradient Flow 논문(2020)](https://arxiv.org/abs/2002.07376)

SynFlow는 기존 PaI 연구(SNIP, GraSP)에서 특정 레이어의 가중치가 조기에 모두 제거되는 **layer-collapse** 문제에 주목한다. 

> **Note**: **Layer Collapse**
>
> 한 레이어의 연결이 모두 제거되면, 해당 레이어에서 기울기 역전파가 차단되므로 학습이 불가능하다. (PaI 중 갑작스러운 정확도 저하 발생)
>
> ![layer collapse acc drop](images/layer_collapse_acc_drop.png)
>
> 이는 주로 파라미터 수가 제거 기준일 때, 파라미터 수가 많은 레이어가 (적은 레이어에 비해) 과도한 패널티로 제거되며 발생한다.

SynFlow는 손실 함수에서, $\mathbf{1}$ 벡터를 대입하여 얻는 **path-norm**을 연결 강도로 활용한다.

$$R_{SF} = \mathbf{1} ^T \prod _{l=1}^L |\theta^{[l]}| \mathbf{1}$$

> 입력에서 출력까지 이어지는 각 경로에서 가중치 절댓값을 곱하고, 해당 곱을 합산하면 **path-norm**이 된다.

이어서 개별 가중치 단위로 **Synaptic Saliency** 점수(gradient-based)를 계산하고, 특정 threshold 미만이면 제거한다. (path-norm 손실 기울기와 파라미터의 Hadamard 곱)

$$S \leftarrow \frac{\partial R}{\partial \theta_\mu} \odot \theta_\mu$$

---

### 4.4.2 Limitation

> [Pruning Neural Networks at Initialization: Why are We Missing the Mark? 논문(2020)](https://arxiv.org/abs/2009.08576): Lottery Ticket Hypothesis 논문 저자

위 논문에서는 PaT와 비교 및 여러 Ablation 실험을 통해, PaI가 가진 한계를 지적한다. 

**(1)** PaI는 동일 희소도 기준에서, PaT보다 정확도가 낮다.

**(2)** <U>개별 가중치의 유의미한 연결을 찾는 것이 아닌, 레이어별 pruning ratio 탐색에 불과</U>하다.

> **Note**: SNIP, GraSP, SynFlow 모두 가중치 단위의 중요도 점수를 제안하였다. (**어떤 가중치에서 입출력 연결이 중요한가**) 
>
> 즉, PaI 논리에서 남은 개별 가중치는, 제거된 가중치에 비해 중요한 연결이다. 

다음은 세 가지 PaI 방법을 비교하여 정리한 도표이다. 특히 세 논문 모두 기존의 주요 pruning 기법과의 비교나 Ablation이 부족함을 지적한다.

![SNIP, GraSP, SynFlow](images/snip_vs_grasp_vs_synflow.png)

> LTR: Lottery Ticket Rewinding

| Ablation | Description | 
| --- | --- |
| **Reinit** | pruning mask는 유지하고 가중치만 새롭게 초기화 |
| **Shuffle** | 레이어별로 (pruning ratio는 유지한 채) mask를 무작위로 섞는다 |
| **Invert** | 반대로 점수가 낮은 가중치를 남긴다 |

특히 **layerwise random shuffling**(레이어의 pruning ratio만 유지)을 적용한 실험에서, 이전과 동일하거나 오히려 향상된 정확도를 획득하였다.

즉, 개별 가중치 단위로 보존/제거하는 결정이 실제 성능에는 어떠한 영향도 미치지 못했다.

> **Note**: 이외에도 Reinitialization 후에도 정확도 변화가 없었고(winning ticket과 대조적), inversion은 SynFlow에서만 정확도 손실이 발생했다.

---