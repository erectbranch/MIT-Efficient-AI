# Lecture 06 - Quantization (Part II)

> [Lecture 06 - Quantization (Part II) | MIT 6.S965](https://youtu.be/3nqUFSSJYKQ)

> [EfficientML.ai Lecture 6 - Quantization (Part II) (MIT 6.5940, Fall 2023, Zoom recording)](https://youtu.be/n72ndSimkB8?si=xU98arzumiap6buV)

> [A Survey of Quantization Methods for Efficient Neural Network Inference 논문(2021)](https://arxiv.org/abs/2103.13630)

> [A Comprehensive Survey on Model Quantization for Deep Neural Networks 논문(2022)](https://arxiv.org/abs/2205.07877)

다음은 양자화의 세 가지 대표적인 granularity를 보여준다.

| Per-Tensor<br/>(Layer-wise) | Per-Channel<br/>(Channel-wise) | Per-Vector<br/>(Group-wise) |
| :---: | :---: | :---: |
| ![Per-Tensor](images/granularity_per-tensor.png) | ![Per-Channel](images/granularity_per-channel.png) | ![Group](images/granularity_group.png) |  

오른쪽 방법(fine-grained)일수록 다음과 같은 특징을 갖는다.

- (+) 보다 fine-grained하므로, 양자화 오차를 줄일(더 높은 정확도를 달성할) 수 있다.

  > 특히 작은 모델, 혹은 low bit-width quantization에서 정확도 보존에 유리하다.

- (-) computational overhead가 커진다.

  > 예를 들어 per-tensor는 각 레이어의 모든 가중치 텐서가 단일 scaling factor $S$ 를 갖지만, per-vector는 모든 vector가 각자 scaling factor를 갖는다.

- (-) 하드웨어에서 지원하지 않거나, 최적화가 어렵다.

---

## 6.1 Cross-Layer Equalization (CLE)

> [Data-Free Quantization through Weight Equalization and Bias Correction 논문(2019)](https://arxiv.org/abs/1906.04721)

> **Note**: per-tensor vs. per-channel
>
> 다음은 symmetric linear quantization에서 비교한 weight distribution vs. quantization resolution이다.
>
> | | Per-Tensor | Per-Channel |
> | :---: | :---: | :---: |
> | ![model ex](images/per-tensor_vs_per-channel_1.png) | ![per-tensor](images/per-tensor_vs_per-channel_2.png) | ![per-channel](images/per-tensor_vs_per-channel_3.png) |
> | Filter scaling factor | single scale $S$ | $S_1, \cdots S_C$  |
> | quantization resolution | bad | **good** |
> | outlier | sensitive | robust |

**Cross-Layer Equalization**는 이웃하는 두 레이어 단위로 채널 간 가중치 값의 범위를 균등하게 scale하여 per-tensor에서도 우수한 성능을 달성하였다.

![CLE neighbor layers](images/cle_neighbor_layer.png)

> 어떤 레이어에서 가중치를 임의로 scaling하면, 이어지는 다음 레이어에서 입력의 스케일이 변화한다. 
>
> **idea**: 이전 레이어를 $s_i$ 로 나누어 축소했다면, 다음 레이어에서 입력 가중치에 $s_i$ 를 곱해서 상쇄할 수 있다. (ReLU: scale-equivariance)
>
> $$\mathrm{ReLU}(sx) = s \cdot \mathrm{ReLU}(x)$$

다음은 MobileNetV2의 첫 번째 depthwise-separable 레이어에서, 채널별 가중치가 갖는 값의 범위를 나타낸다. (채널별 편차가 큰 것을 확인할 수 있다.)

![weight range per output channel](images/weight_range_per_output_channel_resize.png)

다음은 CLE를 적용한 후 레이어 1, 2에서의 가중치 값의 scale 변화이다.

| CLE example |
| :---: |
| ![CLE range e.g. 1](images/cle_eg_1.png) |
| $\downarrow$ |
| ![CLE range e.g. 2](images/cle_eg_2.png) |

> **Note**: **bias scaling**
>
> 참고로 선형 연산의 등가성을 만족하기 위해 bias도 동일하게 scaling한다.
>
> $$ \hat{\mathbf{b}} ^{(1)} = \mathbf{S} ^{-1} \mathbf{b} ^{(1)} $$
>
> 단, 가중치를 스케일링하면서 $s_i < 1$ 인 스케일에 의해 bias $b_{i} ^{(1)}$ 가 지나치게 커질 수 있다.
>
> 이때는 해당 레이어에서 상수 $\mathbf{c}$ 를 빼고, 다음 레이어에서 뺀 만큼 보정하는 방식으로 보완한다.
>
> $$ \hat{\mathbf{b}} ^{(1)} = \mathbf{b} ^{(1)} - \mathbf{c} $$
>
> $$ \hat{\mathbf{b}} ^{(2)} = \mathbf{W} ^{(2)} \mathbf{c} + \mathbf{b} ^{(2)} $$

---

### 6.1.1 Finding the Scaling Factor for CLE

각 channel $i$ 에서 최적의 scaling factor를 다음 수식으로 찾는다.

- $r_{i}^{(1)}$ : 첫 번째 레이어의 $i$ 번째 출력 채널에서 weight range

- ${\hat{R} }$ : 가중치 행렬의 total range

$$ s_i = { {1} \over {r_{i}^{(2)} } }\sqrt{r_{i}^{(1)}r_{i}^{(2)} } $$

다음은 MobileNetV2 대상으로 CLE의 적용 전, 후 채널별 가중치 값의 범위를 비교한 그림이다.

| Before CLE | | After CLE |
| :---: | :---: | :---: |
| ![before cross layer equalization](images/before_cross-layer_equalization.png) | $\rightarrow$ | ![after cross layer equalization](images/after_cross-layer_equalization.png) |

> 참고로 데이터셋이나 추가 미세조정은 불필요하다. 또한, 획득한 scaling factor는 기존 가중치 행렬과 결합도 가능하다.

---

### 6.1.2 Quantization Bias Correction

가중치 양자화로 생기는 오차 ( $\boldsymbol{\epsilon} = Q(\mathbf{W}) - \mathbf{W}$ ) 는 레이어를 거치며, 출력 분포에서 연달아 shifting을 유발하여 성능 저하로 이어진다. (**biased error**)

따라서, 오차 기댓값 $\boldsymbol{\epsilon} \mathbb{E}[\mathbf{x}]$ 을 예측하고 bias에 반영하는 방식으로 보정한다.

$$\mathbf{b} _{\text{corrected}} = \mathbf{b} - \boldsymbol{\epsilon}\mathbb{E}[\mathbf{x}]$$

> 별도의 데이터셋 없이 오차를 예측하기 위해서 BN(BatchNorm) 레이어의 파라미터를 활용한다. (입력은 Gaussian 분포로 가정) 
>
> $$ \mathbb{E}[\mathrm{x}] = \mathbb{E}[ReLU({\mathrm{x} }^{pre})] $$
>
> $$ = \gamma \mathcal{N} \left( { {- \beta} \over {\gamma} } \right) + \beta \left[ 1 - \Phi \left( { {- \beta} \over {\gamma} } \right) \right] $$

아래 그림은 MobileNetV2 모델에서, bias correction 전/후 biased output error의 분포를 비교한 그림이다.

![after bias correction](images/after_bias_correction.png)

---

## 6.2 Hierarchical Group Quantization

LLM을 대상으로 한 양자화는, 여러 단계로 구성한 (보다 세분화된) 양자화를 보편적으로 활용한다.

다음은 `INT4` 가중치 양자화에서 활용하는 hierarchical group quantization의 예시다. (vs. Per-channel)

| INT4<br/>Quantization | Data Types |
| :---: | :---: |
| **Per-Channel**<br/>(single-level) | ![single level](images/group_quantization_1.png) |
| **VS-Quant**<br/>(Two-level) | ![vs-quant](images/group_quantization_2.png) |
| **Shared MX**<br/>(Multi-level) | ![shared MX](images/group_quantization_3.png) |

하지만, scaling factor를 세분화할수록 저장해야 하는 모델의 크기도 증가한다. 메모리 효율화를 위해서는, 적절한 수준의 세분화를 선택해야 한다.

---

### 6.2.1 VS-Quant: Two-level Quantization

> [VS-Quant: Per-Vector Scaled Quantization for Accurate Low-Precision Neural Network Inference 논문(2021)](https://arxiv.org/abs/2102.04503)

VS-Quant 논문은 레이어, 벡터 단위에서 각각의 scale factor를 두는 양자화를 제안하였다.

- $\gamma$ : per-tensor scaling factor (**coarse-grained**)

- $S_q$ : per-vector scaling factor (**fine-grained**)

$$ r \approx \underset{\text{per-layer}}{\gamma} \cdot \underset{\text{per-vector}}{S_q}(q-Z) $$

![per-vector quantization](images/per-vector.png)

> vector size: 16~64개 원소 묶음

scaling factor의 저장 크기를 줄이기 위해 $S_q$ 는 `UINT4`를 사용하였다.

> effective bit width: 4 + 4/16(scaling factor) = 4.25 bits

---

### 6.2.2 Shared Micro-exponents (MX)

> [With Shared Microexponents, A Little Shifting Goes a Long Way 논문(2023)](https://arxiv.org/abs/2302.08007)

**MX**는 '블록 단위 양자화+2단계 스케일링'에서 사용하는 scale factor를 효율적으로 연산하기 위한 정밀도 설계이다.

- 1단계 `s`(scaling): 16개 element 묶음마다 8bit scaling

- 2단계 `ss`(sub-scaling): 1단계 블록 내부에서, 2개 element마다 1bit 지수 scaling

> HW 효율성을 고려해 2의 거듭제곱으로 스케일링 제한

다음은 `FP8`와 `Shared MX`를 활용한 양자화를 비교한 표다.

| Data Types | Description |
| :---: | :---: |
| `FP8` | ![FP8](images/shared_mx_vs_fp8_1.png) |
| `Shared MX` | ![shared mx 1](images/shared_mx_vs_fp8_2.png) |

> `k1`(block granularity), `k2`(sub-block granularity)

논문에서는 세 가지 MX 포맷 패밀리(`MX4`, `MX6`, `MX9`)를 제안하였다.

![MX family](images/mx_family.png)

---

### 6.2.3 NVFP4: Adaptive Block Scaling with 4/6

> [Microscaling Data Formats for Deep Learning 논문(2023)](https://arxiv.org/abs/2310.10537): OCP(Open Compute Project) 규격화한 `MX`로, <U>이전 With Shared Microexponents 논문과 달리 sub-scale은 사용하지 않는다</U>.

> [Four Over Six: More Accurate NVFP4 Quantization with Adaptive Block Scaling 논문(2025)](https://arxiv.org/abs/2512.02010)

> `NVFP4`는 NVIDIA Blackwell GPU(B200 등)의 Tensor Core에서 지원한다.

`FP4`는 정수 타입인 `INT4`에 비해 양자화 정확도에 유리하다. 예를 들어, 모델 출력에서 데이터가 몰려 있는 0 근처는 0.5 단위로 세밀히 표현하고, 드문 큰 값을 넓은 간격(1, 2)으로 표현할 수 있다.

- `FP4`: `0, 0.5, 1, 1.5, 2, 3, 4, 6` 등 (최댓값: 6)

Four Over Six 논문에서는 주로 값의 간격이 넓은 `4`~`6`에서 심각한 양자화 오차(**rounding error**)가 발생함을 관찰하였다. (e.g., 값이 5라면, 최대 1의 오차 발생)

| `NXFP4` (largest: 6) |
| :---: |
| ![fp4 quant error 1](images/fp4_6_largest.png) |

따라서, 해당 논문에서는 큰 값에서 정밀한 표현이 필요한 block에선 최댓값을 `4`로 두는 방법을 제안하였다. (`6`과 함께 활용)

- 큰 값: `4`, `6` $\rightarrow$ `2`, `3`, `4`로 표현 가능

| `NVFP4` (largest: 4) |
| :---: |
| ![fp4 quant error 2](images/fp4_4_largest.png) |

> 최댓값을 4, 6으로 각각 양자화해본 뒤, 양자화 오차 기준으로 $E^{(4)} < E^{(6)}$ 인 경우는 최댓값을 4로 양자화한다.

다음은 대표적인 FP4 블록 포맷을 비교한 표다. effective bit width는 `NXFP4`보다 불리한 대신, 양자화 오차는 `MXFP4`보다 작다.

| | `MXFP4` | `NVFP4` |
| :---: | :---: | :---: |
| block size | 32 | 16 |
| block scale | `E8M0` (2의 거듭제곱) | `E4M3` |
| tensor scale | 없음(OCP 규격화에서 사라짐) | `FP32` |
| effective bit width | 4.25 bits | 4.5 bits |

---

#### 6.2.3.1 NVFP4 Computational Flow

다음은 NVIDIA Blackwell GPU 등에서 지원하는, 모델 학습에서 NVFP4 MatMul을 활용한 computational flow를 나타낸다. (모델 가중치: `FP32`, activations, 기울기: `BF16`)

- Q(4/6), Q(2D Block): MatMul 직전 가중치, activation을 `NVFP4`로 양자화

- accumulation에서는 `FP32`로 저장

- 연산 결과는 `BF16`으로 반환

![NVFP4 computational flow](images/NVFP4_computational_flow.png)


---