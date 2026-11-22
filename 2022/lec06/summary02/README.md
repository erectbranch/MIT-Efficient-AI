# Lecture 06 - Quantization (Part II)

> [Lecture 06 - Quantization (Part II) | MIT 6.S965](https://youtu.be/3nqUFSSJYKQ)

> [EfficientML.ai Lecture 6 - Quantization (Part II) (MIT 6.5940, Fall 2023, Zoom recording)](https://youtu.be/n72ndSimkB8)

> [Neural Network Quantization Technique - Post Training Quantization](https://medium.com/mbeddedwithai/neural-network-quantization-technique-post-training-quantization-ff747ed9aa95)

다음은 대표적인 **Post-Training Quantization**(PTQ) 파이프라인을 나타낸 그림이다.

![PTQ pipeline](images/ptq_pipeline.png)

---

## 6.3 Calibration: Finding Clipping Range

양자화 대상의 clipping range를 정하는 과정을 **calibration**이라고 한다. 이때, 양자화 정책에 따라 clipping range $[\alpha , \beta]$ 의 성질이 다르다.

| Symmetric | Asymmetric |
| :---: | :---: |
| ![symmetric](images/symmetric_asymmetric_quant_ex_1.png) | ![asymmetric](images/symmetric_asymmetric_quant_ex_2.png) | 
| $\alpha = -\beta$ | $\alpha \neq -\beta$ |

가중치는 추론 시 값이 고정되어 있으므로 min/max로 clipping range를 바로 정할 수 있다. 반면 <U>activation은 입력 샘플마다 값이 다르므로 clipping range를 결정할 방법이 필요</U>하다.

---

### 6.3.1 Exponential Moving Averages (MinMax)

> [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference 논문(2018)](https://arxiv.org/abs/1712.05877)

activation에서 **max**, **min** 값의 exponential moving average(EMA)로 range를 정할 수 있다. (학습 중 수집)

```math
{\hat{r} }^{(t)}_{max, min} = \alpha \cdot {r}^{(t)}_{max, min} + (1-\alpha) \cdot {\hat{r} }^{(t-1)}_{max, min}
```

![EMA quant](images/quant_ema.png)

> 훈련 초기(5만 ~ 200만 step): activation의 값의 급격한 변화를 고려해, activation 양자화를 비활성화한다. (EMA 갱신이 뒤쳐지므로)

하지만 minmax 방법은 **outlier**에 의해, 조밀한 표현이 필요한 작은 activation 값 구간에서 양자화 resolution의 저하로 이어질 수 있다.

![EMA quant outlier](images/quant_outlier.png)

> 반대로, outlier를 clipping하면 잘려나간 만큼 오차가 발생한다. (clipping error)

---

### 6.3.2 Minimize Loss of Information (KL Divergence)

> [NVIDIA: 8-bit Inference with TensorRT](https://on-demand.gputechconf.com/gtc/2017/presentation/s7310-8-bit-inference-with-tensorrt.pdf)

원본(`FP32`)과 양자화 후(`INT8`)의 activation의 **KL divergence** 오차를 줄이는 calibration이 가능하다.

- P: FP32에서 얻은 activation 히스토그램 (Q: INT8에서 획득)

```math
D_{KL}(P||Q) = {\sum}_{i}^{N}P(x_{i})\log{ {P(x_{i})} \over {Q(x_{i})} }
```

> **Note**: 히스토그램의 '밀도' 오차를 최소화
>
> - 빈도: activation value가 calibration 과정에서 얼마나 자주 관찰되는지
>
> 양자화 전후 출력을 빈도 기반의 히스토그램으로 정규화하면, 이산 확률 분포(discrete probability distribution)가 되어 KL divergence로 비교할 수 있다.

---

### 6.3.3 Minimize the Mean Square Error (MSE)

clipping을 사용하는 uniform quantization에서, 양자화 오차는 크게 두 종류로 분류할 수 있다.

- clipping 내부: 양자화 간격에 따른 rounding error

- clipping 외부: 경계 밖의 값이 경계 값으로 잘리는 clipping error

| Max-scaled | Clipped |
| :---: | :---: |
| ![max-scaled](images/max_vs_clipped_1.png) | ![clipped](images/max_vs_clipped_2.png) |

> **Note**: MSE(Mean Square Error) 기반 양자화 오차 최소화
>
> rounding과 clipping error 항을 모두 최소화해야 한다. (절댓값: 양음 outlier 반영)
>
> - $s$ : clipping 경계
>
> - $B$ : 양자화 비트 수
>
> $$J(s) = \underset{\text{rounding error}}{\int_0^s \frac{4^{-B}}{3} s^2 f_{|X|}(x) dx} + \underset{\text{clipping error}}{\int_s^\infty (s - x)^2 f_{|X|}(x) dx}$$

---

#### 6.3.3.1 OCTAV: MSE using Newton-Raphson

> [Optimal Clipping and Magnitude-aware Differentiation for Improved Quantization-aware Training 논문(2022)](https://arxiv.org/abs/2206.06501)

위 논문에서는 OCTAV(Optimally Clipped Tensors And Vectors)라는 양자화 기법을 제안하였다. (**Note**의 MSE 손실항 참고)

**(1)** clipping 범위 내부, 외부를 indicator function으로 정의할 수 있다. (잘리면 0)

$$\mathbf{1} _{\{|X| \le s\}} = \begin{cases} 1 & \text{if } |X| \le s \\ 0 & \text{if } |X| > s \end{cases}$$

> 0과 1의 이산 함수라고 하더라도, 기댓값( $\mathbb{E}$ )을 취하는 순간 가중 적분으로 연속 함수(CDF)로 변환된다.

**(2)** 각 error 항을 기댓값으로 표현할 수 있다.

> **Note**: **LOTUS**(Law of the unconscious statistician)를 활용한 기댓값 계산
>
> - 발생할 수 있는 모든 결과값 $g(x)$ , 그 값이 발생할 확률 밀도 $f_X(x)$
>
> $$\int_R g(x) f_X(x) \, dx = \mathbb{E}\left[g(X)\right]$$

- **rounding error** (참고: ${4^{-B}}/{3} s^2$ 는 상수임)

$${\int_0^s \underbrace{\frac{4^{-B}}{3} s^2}_{\text{g(x)}} f_{|X|}(x) dx} =  \mathbb{E}\left[g(X) \mathbf{1} _{\{X \in R\}}\right]$$

$$ = \frac{4^{-B}}{3} s^2 \, \mathbb{E}\left[\mathbf{1} _{\{|X| \le s\}}\right] $$

- **clipping error**

$$\int_s^\infty (s - x)^2 f_{|X|}(x) dx = \mathbb{E}\left[(s - X)^2 \mathbf{1} _{\{X > s\}}\right]$$

**(3)** 계단 함수로 미분이 불가능한 $\mathbf{1} _{\{|X| > s\}}$ , $\mathbf{1} _{\{|X| \le s\}}$ 를 근사

$$\frac{\partial \mathbf{1}_{\{|X| \le s\}}}{\partial s} \approx 0, \quad \frac{\partial \mathbf{1}_{\{|X| > s\}}}{\partial s} \approx 0$$

**(4)** $s$ 로 2차 미분 시 strictly convex하다.

$$J''(s) = \frac{2 \cdot 4^{-B}}{3} \mathbb{E}\left[\mathbf{1}_{\{|X| \le s\}}\right] + 2 \, \mathbb{E}\left[\mathbf{1}_{\{|X| > s\}}\right] $$

> **Note**: 확률 변수의 기댓값은 항상 0 이상이다.

즉, Newton-Raphson 방법으로 전역 최솟값에 도달할 수 있다. ( $J'(s)=0$ 이면서 $J''(s) > 0$ )

> QAT 시, 매 iteration마다 10회 Newton-Raphson을 반복하여 최적 클리핑 값을 찾는다.

---

## 6.4 Rounding

---

### 6.4.1 AdaRound: Learning to Round

> [Up or Down? Adaptive Rounding for Post-Training Quantization 논문(2020)](https://arxiv.org/abs/2004.10568)

**Adaptive Rounding**(AdaRound)는 올림, 내림을 결정하는 반올림 파라미터 $\mathbf{V}$ 를 직접 학습하여 rounding error를 개선하였다.

- MSE 손실 + 반올림 파라미터를 학습하기 위한 정규화 손실

$$\min_{\mathbf{V}} \|\ f_a(\mathbf{Wx}) - f_a(\mathbf{\widetilde{W}}\mathbf{\hat{x}})\ \|_F^2 + \lambda f_{\text{reg}}(\mathbf{V})$$

| AdaRound | rounding-to-nearest vs AdaRound |
| :---: | :---: |
| ![AdaRound e.g.](images/adaround_ex.png) | ![AdaRound](images/adaround_vs_rounding_near.png) | 

> **Note**: 반올림 파라미터의 학습 방법
>
> - 반올림은 0(내림) 또는 1(올림)의 이진값이 되어야 하지만, 처음에는 0\~1 사이의 연속 값을 갖도록 허용한다.
>
> - rectified sigmoid 함수에 대입하여 학습한다. ( $\sigma$ : 시그모이드 함수 )
>
> $$h(V_{i,j}) = \text{clip}(\sigma(V_{i,j})(\zeta - \gamma) + \gamma,\ 0,\ 1)$$

> gradient 소실을 방지하는 하이퍼파라미터: $\zeta=1.1, \gamma=-0.1$

- 학습 중 0\~1 사이의 값에서 weight는 다음과 같이 반올림을 적용한다. ( $\tilde{W}$  : soft-quantized weight )

$$ \tilde{W} = s \cdot \text{clip} \left( \lfloor {W \over s} \rfloor + h(v) \ , n \ , p \right) $$

- 정규화를 통해, $h(V_{i,j})$ 가 0 혹은 1의 양극단 값을 갖도록 유도한다.

$$ f_{reg}(V) = \sum_{i,j} 1 - |2h (V_{i,j}) - 1|^{\beta} $$

---

### 6.4.2 GPTQ: Adaptive Rounding for Transformers

> [Optimal Brain Compression: A Framework for Accurate Post-Training Quantization and Pruning 논문(2022)](https://arxiv.org/abs/2208.11580)

> [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers 논문(2022)](https://arxiv.org/abs/2210.17323)

GPTQ는 transformer 모델의 PTQ에서, 2차 정보(inverse Hessian)를 활용한 rounding 알고리즘을 제안하였다.

- ${w_q - \mathrm{quant}(w_q)}$ : 양자화 오차

- 모든 가중치가 출력 activation에 미치는 영향이 다르므로, inverse Hessian $H^{-1}$ 을 수식에 반영

$$\delta = -\frac{w_q - \mathrm{quant}(w_q)}{[H^{-1}]_{qq}} \cdot (H^{-1})_{:,q}$$

> $\mathbf{H} + \lambda \mathbf{I}$ : 작은 상수를 대각성분에 추가하는 dampening도 적용한다. (indefinite 방지)

아이디어의 핵심은, 가중치 $q$ 를 양자화할 때 inverse Hessian에서 $q$ 번째 대각 성분부터 그 row 성분 정보만 있으면 충분하다는 관찰에서 비롯되었다.

> **Cholesky Decomposition**: 대칭행렬을 하삼각, 상삼각 행렬로 분해하는 풀이법

![GPTQ cholesky](images/gptq_cholesky.png)

양자화 전에 미리 inverse Hessian를 얻고 Cholesky 분해를 1회 진행해 둔다. (양자화 중에는 미리 구해둔 row 데이터만 가져온다.)

> E2E latency: 175B 모델(OPT-175B) 기준으로, NVIDIA A100에서 약 4 GPU hours

---

## 6.5 ZeroQ: Data Free Quantization

> [ZeroQ: A Novel Zero Shot Quantization Framework 논문(2020)](https://arxiv.org/abs/2001.00281)

calibration을 위한 데이터셋이 없을 경우, batch normalization 파라미터를 기반으로 distilled data를 생성하여 양자화를 수행할 수 있다. (**Zero-Shot Quantization**)

> (naive approach) $N(0, 1)$ 를 따르는 무작위 입력을 사용할 경우, 양자화 성능을 높이기 어렵다.

> 8-V100 시스템에서 32개 distilled data를 만드는 시간은 3초 수준으로, computational overhead도 적다.

| Gaussian data | Distilled data |
| :---: | :---: |
| ![Gaussian data](images/gaussian_data.png) | ![Distilled data](images/distilled_data.png)  |

이러한 distilled data는 다음과 같은 최적화 문제를 통해 생성할 수 있다.

```math
\min_{x^r} \sum_{i=0}^{L} ||\tilde{\mu}_i^r - {\mu}_{i}||_{2}^{2} + || {\sigma}_{i}^{r} - \tilde{\sigma}_{i} ||_{2}^{2}
```

- $x^{r}$ : distilled input data

- $i$ : layer(0~L)

- ${\mu}_i, {\sigma}_i$ : BN 레이어에 저장된 평균, 표준편차

- ${\tilde{\mu_i^r} }, {\tilde{ {\sigma}_{i}^{r} } }$ : distilled input data의 평균, 표준편차

---

## 6.6 Quantization-Aware Training(QAT)

다음은 **Post-Training Quantization**(PTQ)와 **Quantization-Aware Training**(QAT)의 특징을 비교한 도표다.

| | PTQ | QAT |
| :---: | :---: | :---: |
| | ![PTQ](images/ptq_vs_qat_1.png) | ![QAT](images/ptq_vs_qat_2.png) |
| Speed | 빠르다 | 느리다 |
| Re-training | X | O |
| Plug and Play | O | X |
| Accuracy Drop | 비교적 크다 | 비교적 보존된다 |

> Plug and Play(PnP): 별다른 설정없이 적용 가능

> 데이터셋이 갖춰져 있으며 훈련 비용에 대한 제약이 없다면, QAT를 사용하는 것이 좋다. 하지만 모델의 수명이 짧거나 정확도를 크게 신경쓸 필요가 없다면 PTQ가 효율적이다.

---

### 6.6.1 Fake Quantization

양자화 이전 값을 가지면서, 동시에 양자화된 값을 시뮬레이션하는 방식으로 QAT를 수행할 수 있다. (**simulated quantization** = **fake quantization**)

| Forward, Backward | STE |
| :---: | :---: |
| ![linear quantization forward, backward](images/linear_forward_backward.png) | ![STE backpropagate](images/STE_backpropagate.png) |

- 이때, 후술할 트릭을 위해, 양자화 전 full precision copy를 유지한다.

하지만, 양자화된 값은 discrete하므로 대부분 0에 해당되는 미분 값을 갖게 된다. 이를 해결하기 위한 트릭으로 **Straight-Through Estimator**(STE)를 도입하여 gradient를 계산한다.

- before

  대부분의 경우, ${{\partial Q(W)}/{\partial W}} = 0$ 이므로 update가 불가능하다.

$$ g_{W} = {{\partial L} \over {\partial W}} = {{\partial L} \over {\partial Q(W)}} \cdot {{\partial Q(W)} \over {\partial W}} = 0 $$

- after(STE)

  ${{\partial Q(W)}/{\partial W}}$ 를 identity function처럼 취급한다.

$$ g_{W} = {{\partial L} \over {\partial W}} = {{\partial L} \over {\partial Q(W)}} \cdot {{\partial Q(W)} \over {\partial W}} = {{\partial L} \over {\partial Q(W)}} $$

다음은 STE에 기반한 QAT의 forward, backward 수행을 시각화한 그림이다.

![QAT with STE](images/qat_ste.png)

> coarse gradient approximation임에도 불구하고, binary quantization 수준의 low bit-width를 제외하면 대체로 잘 작동한다.

---