# Lecture 06 - Quantization (Part II)

> [Lecture 06 - Quantization (Part II) | MIT 6.S965](https://youtu.be/3nqUFSSJYKQ)

> [EfficientML.ai Lecture 6 - Quantization (Part II) (MIT 6.5940, Fall 2023, Zoom recording)](https://youtu.be/n72ndSimkB8)

---

## 6.7 Binary Quantization

**Binary Quantization**은 1 bit만을 사용하는 양자화 방식이다. 

- storage: binary weights

- computation: bit operation

real number weight 연산과, binary quantized weight 연산을 비교해 보자.

| baseline | Real Number Weights | Binary Quantized Weights |
| :---: | :---: | :---: |
| ![binary quantization ex 1](images/binary_ex_1.png) | ![binary quantization ex 2](images/binary_ex_2.png) | ![binary quantization ex 3](images/binary_ex_3.png) |
| $y_i = \sum_{j}{W_{ij} \cdot x_{j} }$ | $8 \times 5 + (-3) \times 2 + 5 \times 0 + (-1) \times 1$ | $5 - 2 + 0 - 1$ |
| operation | + x | + - |
| memory | 1x | ~32x less |
| computation | 1x | ~2x less |

**Binarization**은 크게 deterministic binarization, stochastic binarization 방법으로 나뉜다.

- **Deterministic Binarization**

    정해둔 threshold 이상인 값은 1, 미만인 값은 -1로 양자화한다.(sign function)

```math
q = sign(r) = \begin{cases} +1, & r \ge 0 \\ -1, & r < 0 \end{cases}
```

- **Stochastic Binarization**

    global statistics 혹은 input data를 바탕으로, 양자화 시 -1, +1 probability를 결정한다.

---

### 6.7.1 Binarize the weights

> [BinaryConnect: Training Deep Neural Networks with binary weights during propagations 논문(2015)](https://arxiv.org/abs/1511.00363)

대표적으로 BinaryConnect 논문은 다음과 같이 양자화한다.
 
- **hard sigmoid**로 계산한 확률을 이진화한다.( $\sigma (r)$ ) 

  ![hard sigmoid](images/hard_sigmoid.png)

```math
q = \begin{cases} +1, & \text{with probability } p = \sigma(r) \\ -1, & \text{with probability } 1 - p \end{cases}
```

$$ \sigma (r) = \min (0, \max ({ {r+1} \over {2} }), 1) $$

- (-) 하지만 정확도 손실이 크다. (ImageNet 대상 AlexNet Top-1 accuracy: -21.2%p)

- (-) 하드웨어에서 probability 계산을 위한 함수를 지원하지 않을 수 있다.

> soft sigmoid 대신 **hard sigmoid**를 사용하는 이유는, 계산 비용 이득과 실험 결과가 우수했기 때문이다.

---

### 6.7.2 Binarize the weights with scaling factor

> [XNOR-Net: ImageNet Classification Using Binary Convolutional Neural Networks 논문(2016)](https://arxiv.org/abs/1603.05279)

XNOR-Net 논문에서는 weight binarization에 따른 정확도를 회복하기 위해, binarized weight tensor에 FP32 scaling factor를 추가한다.

$$ W \approx \alpha W^{\mathbb{B} } $$

| weights<br/>(32bit float) | BinaryConnect | XNOR-Net |
| :---: | :---: | :---: |
| ![fp32 weight ex](images/binarize_ex_1.png) | ![binary weight ex](images/binarize_ex_2.png) | ![XNOR-Net weight ex](images/binarize_ex_3.png) |

이러한 scaling factor $\alpha$ 는, 양자화 전 가중치 행렬 원소(FP32)의 절대값 평균을 사용한다.

$$ \alpha = {1 \over n}||W||_1 $$

---

### 6.7.3 Binarize the weights and activations

혹은 weight과 activation에 모두 binary quantization을 적용할 수 있다. 이 경우 모든 연산을 XNOR 연산으로 대체할 수 있다. 가령 다음과 같은 연산을 생각해 보자.

$$ y_i = \sum_{j}{W_{ij} \cdot x_{j} } $$

- 연산의 가능한 경우의 수는 다음과 같다.

    | W | X | Y=WX |
    | :---: | :---: | :---: |
    | 1 | 1 | 1 |
    | 1 | -1 | -1 |
    | -1 | -1 | 1 |
    | -1 | 1 | -1 |

- -1 대신 0으로 바꾸면, XNOR 진리표와 완전히 일치한다.

    | $b_w$ | $b_x$ | XNOR( $b_w, b_x$ ) |
    | :---: | :---: | :---: |
    | 1 | 1 | 1 |
    | 1 | 0 | 0 |
    | 0 | 0 | 1 |
    | 0 | 1 | 0 |

앞선 예시와 비교 시, 메모리는 약 32배 이상, 연산은 약 58배 이상 줄어든다.

| input | weight | operations | memory | computation |
| :---: | :---: | :---: | :---: | :---: |
| $\mathbb{R}$ | $\mathbb{R}$ | + x | 1x | 1x |
| $\mathbb{R}$ | $\mathbb{B}$ | + - | ~32x less | ~2x less |
| $\mathbb{B}$ | $\mathbb{B}$ | xnor, popcount | ~32x less | ~58x less |

### <span style='background-color: #393E46; color: #F7F7F7'>&nbsp;&nbsp;&nbsp;📝 예제 1: Binary Quantization &nbsp;&nbsp;&nbsp;</span>

다음 행렬 연산을 xnor 연산으로 계산하라.

![binary quantization ex 4](images/binary_ex_4.png)

### <span style='background-color: #C2B2B2; color: #F7F7F7'>&nbsp;&nbsp;&nbsp;🔍 풀이&nbsp;&nbsp;&nbsp;</span>

$$ = 1 \times 1 + (-1) \times 1 + 1 \times (-1) + (-1) \times 1 = -2 $$

$$ = 1 \, \mathrm{xnor} \, 1 + 0 \, \mathrm{xnor} \, 1 + 1  \, \mathrm{xnor} \, 0 + 0 \, \mathrm{xnor} \, 1 = 1 $$

하지만 단순히 -1을 0으로 치환해서는 다른 결과가 나오게 된다. 따라서 다음과 같은 보정을 거쳐야 한다.

- 모든 곱이 -1이라고 가정하면 합은 $-n$ 이다.

- xnor 결과가 1인 원소는 실제로 +1이므로, 가정한 -1과의 차이인 2를 더해준다.

$$ -4 + 2 \times (1 + 0 + 0 + 0) = -2 $$

위 식을 다음과 같이 일반화할 수 있다.

$$ y_i = -n + 2 \cdot \sum_{j} W_{ij} \text{ xnor } x_j $$

이는 원소 중 1의 개수가 얼마나 있는지를 파악하는, **popcount** 연산으로 대신할 수 있다.

$$ y_i = -n + (\mathrm{popcount}(W_i \text{ xnor } x) \ll 1)$$

---

### 6.7.4 Accuracy Degradation of Binarization

다음은 다양한 binary quantization에 따른 정확도 변화를 보여준다.

- BWN: scaling factor를 사용하는 **Binary Weight Network**

- BNN: scale factors를 사용하지 않는 **Binarized Neural Network** (activation도 양자화)

![binary accuracy degradation](images/binary_network_acc.png)

---

## 6.8 Ternary Quantization

> [Ternary Weight Networks 논문(2016)](https://arxiv.org/abs/1605.04711)

1bit만을 사용하는 binary quantization보다 정확도를 보존하기 위해, 2bit(-1, 0, 1)를 사용한 quantization **Ternary Weight Networks**(TWN)가 등장했다.

```math
q = \begin{cases} r_t, & r > \triangle \\ 0, & |r| \le \triangle \\ -r_t, & r < - \triangle \end{cases}
```

- $\triangle = 0.7 \times \mathbb{E}(|r|)$

- $r_t = \mathbb{E_{|r| > \triangle} }(|r|)$

앞선 예시에 ternary quantization을 적용해 보자.

- threshold $\triangle$

$$\triangle = 0.7 \times { {1}\over{16} }||W||_1 = 0.73$$

- scaling factor $r_t$

  non-zero 값을 바탕으로 l1 norm을 계산한다.

$$ { {1} \over {11} }||W_{W^T \neq 0} ||_1 = 1.5 $$

| weights $W$ <br/>(32bit float) | ternary weights $W^T$ <br/>(2bit) |
| :---: | :---: |
| ![fp32 weight ex](images/binarize_ex_1.png) | ![ternary weight ex](images/ternary_ex_2.png) |

---

### 6.8.1 Trained Ternary Quantization(TTQ)

> [Trained Ternary Quantization 논문(2016)](https://arxiv.org/abs/1612.01064)

Trained Ternary Quantization(TTQ) 논문에서는, 기존의 -1, 0, 1 대신 훈련 가능한 $w_{p}$ , $w_{n}$ 파라미터를 도입한 ternary quantization을 적용한다.

![TTQ](images/TTQ.png)

1. full precision 가중치를 [-1, 1] 사이로 normalize한다.

2. threshold에 따라 -1, 0, 1로 ternary quantization을 수행한다.

3. scale parameter $w_n$ , $w_p$ 를 훈련한다.

```math
q = \begin{cases} w_p, & r > \triangle \\ 0, & |r| \le \triangle \\ -w_n, & r < - \triangle \end{cases}
```

다음은 ImageNet 대상 ResNet-18 모델에서, full precision, BWN, TWN 각각의 Top-1 accuracy를 비교한 도표다.

| ImageNet Top-1</br>Accuracy | Full Precision | BWN(1 bit) | TWN(2 bit) | TTQ |
| :---: | :---: | :---: | :---: | :---: |
| ResNet-18 | 69.6 | 60.8 | 65.3 | 66.7 |

---

## 6.9 Hardware-Aware Automated Quantization(HAQ)

> [HAQ: Hardware-Aware Automated Quantization with Mixed Precision 논문(2018)](https://arxiv.org/abs/1811.08886)

하드웨어 제약 조건을 고려해, 연산별로 최적의 양자화 정책을 찾으면 추론 효율을 극대화할 수 있다.

HAQ 논문에서는 **Reinforcement Learning**(강화학습)을 이용해, 최적의 mixed quantization 구조를 찾는다.

![HAQ](images/HAQ.png)

다음은 HAQ에서 찾은 MobileNetV2의 장치 제약별 최적 mixed quantization 정책이다.

| Device | Mixed Precision Policy |
| :---: | :---: |
| Edge | ![quantization edge](images/quant_policy_edge.png) |
| Cloud | ![quantization cloud](images/quant_policy_cloud.png) |

---