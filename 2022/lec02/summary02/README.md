# Lecture 02 - Basics of Neural Networks

> [Lecture 02 - Basics of Neural Networks | MIT 6.S965](https://youtu.be/5HpLyZd1h0Q)

다음 세 가지는 신경망 추론 시스템에서 주로 최적화하는 자원 지표이다.

![metrics](images/metrics.png)

> **storage**: 가중치 저장 메모리, **memory**: 실제 추론에서 load한 가중치 및 중간 activation까지 포함하는 메모리

| Metrics | Related |
| :---: | --- |
| **Memory** | 파라미터 수, 모델 크기(모델 정밀도=bit width 반영), 전체 혹은 최대 activation 메모리 크기 |
| **Computation** | MACs, FLOP |

---

## 2.8 Latency

지연시간은 신경망의 설계와 하드웨어(추론 시스템 포함) 양쪽 특성에 모두 영향을 받는다.

- 특히, 연산(computation)과 메모리(memory) 병목이 지연의 주된 원인이다.

$$Latency \approx \max(T_{\text{computation}}, T_{\text{memory}})$$

> **Note**: **Pipelining**
>
> 다음은 파이프라이닝(pipelining) 기법을 이용해, 연산 중 메모리 접근을 숨긴(hiding) 대표적인 설계 예시다.
>
> ![latency](images/latency.png)

| Element | Description |
| --- | --- |
| $T_{\text{computation}}$ | $\approx { {\text{Number of Operations of NN}} \over {\text{Number of Operations that Processor can Process Per Second}} }$ |
| $T_{\text{memory}}$ | $\approx T_{\text{data movement of activations}} + T_{\text{data movement of weights}}$ |
| $T_{\text{data movement of weights}}$ | $\approx { {\text{Model size}} \over {\text{Memory Bandwidth of Processor}} }$ |
| $T_{\text{data movement of activations}}$ | $\approx { {\text{Input activation size} + \text{Output activation size}} \over {\text{Memory Bandwidth of Processor}} }$ |

---

## 2.9 Energy Consumption

> [Computing's energy problem (and what we can do about it) (2014)](https://ieeexplore.ieee.org/document/6757323)

접근하는 메모리 계층에 따라서 에너지 소모가 크게 다르다.

![Energy Consumption](images/energy_consumption.png)

따라서, 자주 쓰이는 데이터를 에너지 효율이 좋은 계층에 두어야 하며, 메모리 접근의 횟수를 줄이는 것이 필요하다.

---

## 2.10 Memory-Related Metrics

---

### 2.10.1 Number of Parameters (\#Parameters)

> [DIVE INTO DEEP LEARNING: Attention Scoring and Masking](https://d2l.ai/chapter_attention/attention-scoring.html)

파라미터 수란 주로 '모델의 가중치 수'를 의미한다. 다양한 레이어에서 가중치 행렬의 shape를 보고 파라미터 수를 계산해 보자. 

> bias: 단순 예시이므로 계산에서 무시

| Type | Shape | \#Parameters |
| --- | :---: | --- |
| **Linear** | ![linear layer](https://github.com/erectbranch/MIT-Efficient-AI/blob/master/2022/lec02/summary02/images/linear.png) | $c_o \cdot c_i$ |
| **Convolution** | ![filters](images/filters.png) | $c_o \cdot c_i \cdot k_h \cdot k_w$ |
| **Grouped Conv** | ![grouped convolution](images/grouped_conv.png) | $c_o/g \cdot c_i/g \cdot k_h \cdot k_w \cdot g$ <br> $=c_o \cdot c_i \cdot k_h \cdot k_w / g$ |
| **Depthwise Conv** | ![depthwise convolution](images/depthwise_conv.png) | $c_o \cdot k_h \cdot k_w$ |

---

#### 2.10.1.1 AlexNet Example

AlexNet의 파라미터 수를 구해 보자.

<table>
<tr>
<td>

![AlexNet example](images/AlexNet_ex.png)

</td>
<td>

- Conv Layer 1

$$96 \times 3 \times 11 \times 11 = 34,848$$

- Conv Layer 2(grouped convolution 1)

$${ {256 \times 96 \times 5 \times 5} \over {2} } = 307,200$$

- Conv Layer 3

$$384 \times 256 \times 3 \times 3 = 884,736$$

- Conv Layer 4(grouped convolution 2)

$$384 \times 384 \times 3 \times 3 / 2 = 663,552$$

- Conv Layer 5(grouped convolution 3)

$$256 \times 384 \times 3 \times 3 / 2 = 442,368$$

- Linear Layer 1

$$4096 \times (256 \times 6 \times 6) = 37,748,736$$

- Linear Layer 2

$$4096 \times 4096 = 16,777,216$$

- Linear Layer 3

$$1000 \times 4096 = 4,096,000$$

</td>
</tr>
</table>

> 모두 합하면 약 61M이다.

---

#### 2.10.2 Model Size

가중치가 모두 동일한 정밀도(bit width)를 가지면 계산은 매우 쉽다. 하지만, 연산별로 다른 mixed precison일 경우는 주의해야 한다.

$$\text{Model Size} = \text{Parameters} \cdot \text{Bit Width}$$

다음은 AlexNet에서 가중치가 FP32(4 byte)일 때와 INT8(1 byte)일 때 모델 크기를 계산한 예시다.

| Bit Width | Model Size |
| --- | --- |
| FP32 | $61M \times 4 \text{ Byte} = 244MB$ |
| INT8 | $61M \times 1 \text{ Byte} = 61MB$ |

---

### 2.10.3 Number of Activations (\#Activations)

> [MCUNetV2: Memory-Efficient Patch-based Inference for Tiny Deep Learning 논문](https://arxiv.org/abs/2110.15352)

다음은 ResNet18과 MobileNetV2-0.75의 파라미터 수(storage)와 최대 activation 크기(memory) 사용량을 비교한 도표다.

![ResNet vs MobileNet](images/ResNet_vs_MBV2.png)

MobileNetV2는 파라미터 수(가중치 수)가 적지만, 아키텍처 설계의 특징(inverted bottleneck) 때문에 ResNet18보다 더 큰 peak activation 메모리 사용량을 갖는다.

> **Note**: MobileNetV2의 블록별 activation memory 사용량
>
> - 입력에 가까운 얕은 레이어일수록 activation 메모리 사용량이 크다. (해상도가 크기 때문)
>
> - 출력에 가까운 깊은 레이어는 activation 메모리 사용량은 적지만, 필터 크기가 커져 storage memory 사용량이 증가한다.
>
> ![MBV2 activation](images/MBV2_activation.png)

> **Note**: training에 있어서 병목 또한 activation 메모리 사용량이다.
>
> 다음은 FP32 가중치, activation 기준에서 두 모델의 학습 시 메모리 사용량을 보여준다.
>
> ![memory bottleneck in training](images/memory_bottleneck.png)

---

#### 2.10.3.1 AlexNet Example

AlexNet의 (1) Total \#Activations, (2) Peak \#Activations를 계산해 보자.

<table>
<tr>
<td>

![AlexNet example](images/AlexNet_ex.png)

</td>
<td>

$$3 \times 224 \times 224 = 150,528$$

$$96 \times 55 \times 55 = 290,400$$

$$96 \times 27 \times 27 = 69,984$$

...

$$256 \times 6 \times 6 = 9,216$$

$$4096 = 4096$$

$$4096 = 4096$$

$$1000 = 1000$$

</td>
</tr>
</table>

- 총 activation 메모리 사용량은 932,264이다. 

- Peak \#Activations은 다음과 같다.

$$\approx \text{input activations} + \text{output activations}$$

$$= 150,528 + 290,400 = 440,928$$

---

## 2.11 Computation-Related Metrics

---

### 2.11.1 MACs

computation efficiency의 대표적인 지표 **MACs**는 Multiply-Accumulate operations(MAC)의 개수이다.

$$a \leftarrow a + b \cdot c$$

다음은 행렬-벡터 곱과 GEMM에서의 MACs 계산 방법이다.

| Multiplication | Description | MACs |
| --- | :---: | :---: |
| **Matrix-Vector**(MV) | ![Matrix-Vector](images/Matrix-Vector.png) | $m \cdot n$ |
| **General Matrix-Matrix Multiplication**(GEMM) | ![General Matrix-Matrix](images/General_Matrix-Matrix.png) | $m \cdot n \cdot k$ |

다음은 여러 연산에서 구한 MACs 예시다.

| Type | Shape | MACs |
| --- | :---: | --- |
| **Linear** | ![linear layer](images/linear.png) | $c_o \cdot c_i$ |
| **Convolution** | ![2D convolution](images/2D_conv.png) | $c_i \cdot k_h \cdot k_w \cdot c_o \cdot w_o \cdot c_o$ |
| **Grouped Convolution** | ![grouped convolution](images/grouped_conv.png) | $c_i/g \cdot k_h \cdot k_w \cdot c_o \cdot w_o \cdot c_o$ |
| **Depthwise Convolution** | ![depthwise convolution](images/depthwise_conv.png) | $k_h \cdot k_w \cdot c_o \cdot w_o \cdot c_o$ |

---

#### 2.11.1.1 AlexNet Example

AlexNet에서 MACs를 구해보자.

<table>
<tr>
<td>

![AlexNet example](images/AlexNet_ex.png)

</td>
<td>

- Conv Layer 1

$$96 \times 3 \times 11 \times 11 \times 55 \times 55 = 105,415,200$$

- Conv Layer 2

$$256 \times 96 \times 5 \times 5 \times 27 \times 27 / 2 = 223,948,800$$

...

- Linear Layer 1

$$4096 \times (256 \times 6 \times 6) = 37,748,736$$

- Linear Layer 2

$$4096 \times 4096 = 16,777,216$$

- Linear Layer 3

$$1000 \times 4096 = 4,096,000$$

</td>
</tr>
</table>

총 MACs는 724M이다.

---

### 2.11.2 FLOPs

다른 대표적인 지표인 **FLOPs**(Floating Point Operations)도 종종 활용된다.

만약 모든 연산을 FP32로 수행한다고 가정하면, 1회 multiply-accumulate 연산은 2회 FLOP을 갖는다.( $a + b \cdot c$ : 곱셈과 누산 각각 1 FLOP)

예를 들어 AlexNet의 MACs가 724M이고 모든 연산이 FP32라면, 총 FLOP은 다음과 같이 계산할 수 있다.

$$724M \times 2 = 1.4G$$

> **Note**: 's'의 대문자/소문자에 주의
>
> FLOPS(Floating Point Operation Per Second)와 착각하지 않도록 주의해야 한다.
>
>$$FLOPS = \frac{FLOP}{second}$$

> FMA(Fused Multiply-Add)는 1회 연산으로 곱셈과 덧셈을 동시에 수행하는 하드웨어이지만, 이때도 2 FLOPs로 계산한다. (수학적 관점으로 계산해야 함)

---