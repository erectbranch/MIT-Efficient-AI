# 7 Neural Architecture Search (Part I)

> [Lecture 07 - Neural Architecture Search (Part I) | MIT 6.S965](https://www.youtube.com/watch?v=NQj5TkqX48Q)

**Neural Architecture Search**(NAS)는 최적 모델 구조를 자동으로 탐색하는 방법론이다.

---

## 7.1 Basic Concepts

NAS는 모델을 주로 input stem, stage, head 세 가지 구조로 나누어 설계한다. 다음은 CNN을 해당 구조로 나눈 예시다.

- **input stem**: 주로 큰 해상도 커널(7x7) 사용

- **stage**: 동일 출력 해상도 blocks를 묶어서 지칭 (첫 블록에서 downsampling)

- **head**: task별(classification, detection, segmentation 등)

![input stem, head, stages](images/stage.png)

> **Note**: CNN은 해상도(H x W) 및 채널 수가 깊이에 따라 달라지므로, 주요 메모리 병목도 다르다.
>
> - early stage: activation 메모리 병목 (SRAM)
>
> - late stage: 파라미터 수 병목 (Flash)

---

## 7.2 Manually-designed CNN

다음은 사람이 설계한 여러 CNN 모델을, 연산량-ImageNet 정확도로 비교한 그래프다.

![accuracy-efficiency tradeoff on ImageNet](images/accuracy-efficiency_tradeoff.png)

---

### 7.2.1 AlexNet, VGGNet

> [ImageNet Classification with Deep Convolutional Neural Networks 논문(2012)](https://proceedings.neurips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf): AlexNet

> [Very Deep Convolutional Networks for Large-Scale Image Recognition 논문(2014)](https://arxiv.org/abs/1409.1556): VGGNet

다음은 CNN의 초기 모델인 AlexNet과 VGGNet의 아키텍처 구조를 나타낸다. VGGNet은 큰 커널을 $3 \times 3$ 여러 개로 대체하고 더 깊게 레이어를 쌓아, 보다 우수한 정확도를 획득하였다.

|| AlexNet | VGGNet |
| :---: | :---: | :---: |
| 구조 | ![AlexNet](images/AlexNet_arch.png) | ![VGGNet](images/VGGNet_arch.png) |
| 특징 | early stage에서 큰 kernel size를 사용 ( $11 \times 11$ ) | early stage에서 작은 kernel을 여러 개 사용 ( $3 \times 3$ ) |

---

### 7.2.2 SqueezeNet: Fire Module

> [SqueezeNet: AlexNet-level accuracy with 50x fewer parameters and <0.5MB model size 논문(2016)](https://arxiv.org/pdf/1602.07360)

**SqueezeNet**은 $3 \times 3$ convolution을 **fire module**로 대체하여, 파라미터 수를 줄이면서 정확도를 유지하였다.

| Architecture | Fire Module |
| :---: | :---: | 
| ![SqueezeNet](images/SqueezeNet.png) | ![Fire Module](images/fire_module_2.png) |

---

### 7.2.3 ResNet50: Bottleneck Block

> [Deep Residual Learning for Image Recognition 논문(2015)](https://arxiv.org/abs/1512.03385)

ResNet 논문에서는 **residual connection**을 갖는 **bottleneck block**을 제시하여, gradient vanishing 문제를 해결하면서 더 깊은 CNN 구조를 구현할 수 있었다.

![ResNet bottleneck block](images/ResNet_bottleneck.png)

다음은 입력 및 출력 채널 크기를 2048로 가정했을 때 두 연산의 MACs를 비교한 표이다. 총 **8.5배** 연산량이 줄어들었다.

| Single 3x3 Convolution | Bottleneck Block |
| :---: | :---: |
| $2048 \times 2048 \times H \times W \times 9$ | $2048 \times 512 \times H \times W \times 1$ <br> $+ 512 \times 512 \times H \times W \times 9$ <br> $+ 2048 \times 512 \times H \times W \times 1$ <br> $= 512 \times 512 \times H \times W \times 17$ |

---

### 7.2.4 ResNeXt: Grouped Convolution

> [Aggregated Residual Transformations for Deep Neural Networks 논문(2017)](https://arxiv.org/abs/1611.05431)

**ResNeXt**(2017) 논문에서는 여러 병렬 경로를 사용한 구조로, 파라미터 수는 줄이며 정확도를 향상시켰다.

- 채널을 128 차원으로 늘려도 파라미터 수 및 FLOPs는 ResNet과 거의 동일하다.

| ResNet(2015) | ResNeXt(2017) |
| :---: | :---: |
| ![ResNet](images/ResNet_block.png) | ![ResNeXt](images/ResNeXt_block.png) |
| `256 → 1×1(64) → 3×3(64) → 1×1(256)` | (`256 → 1×1(4) → 3×3(4) → 1×1(256)`) 32개 |

> 표기: 입력 채널 수, 필터 크기, 출력 채널 수

> grouped convolution(`256 → 1×1(128) → 3×3(128, group=32) → 1×1(256)`)과 수학적으로 동일

---

### 7.2.5 ShuffleNet: 1x1 group convolution & channel shuffle

> [ShuffleNet: An Extremely Efficient Convolutional Neural Network for Mobile Devices 논문(2018)](https://arxiv.org/abs/1707.01083)
 
ShuffleNet은 group convolution에서 채널 간 정보 교환을 보완하기 위한 **channel shuffle**을 제안했다.

| ShuffleNet block | Channel Shuffle |
| :---: | :---: |
| ![ShuffleNet](images/ShuffleNet.png) | ![channel shuffle](images/channel_shuffle.png) |

---

### 7.2.6 SENet: Squeeze-and-Excitation Block

> [Squeeze-and-Excitation Networks 논문(2017)](https://arxiv.org/pdf/1709.01507.pdf)

SENet은 채널 간 중요도를 동적으로 조절하는 **Squeeze-and-Excitation**(**SE**) block을 제안하였다.

- 여러 CNN에 쉽게 부착할 수 있다. (필요한 파라미터 수도 매우 적다.)

![SE block](images/SE_block.png)

**(1)** **Squeeze**: `(H, W, C)`에서 GAP(Global Average Pooling)로 `(H, W)` 정보 압축 

> (`1, 1, C`) 벡터를 만든다.

**(2)** **Excitation**: FC1 - ReLU - FC2 - Sigmoid를 거쳐 채널별 중요도 산출

> 0과 1 사이의 값을 갖는 채널별 가중치가 된다.

**(3)** **Scale**: 원래 feature map에 채널별 중요도(가중치)를 곱한다.

---

## 7.3 MobileNet Family

---

### 7.3.1 MobileNet: Depthwise-Separable Block

> [MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications 논문(2017)](https://arxiv.org/abs/1704.04861)

**MobileNetV1** 논문은 depthwise, pointwise convolution으로 구성된 **depthwise-separable block**을 제안했다.

- **depthwise**: 단일 채널마다 공간(spatial) 정보 캡처

- **pointwise**: 채널 간 정보를 mixing

![depthwise-separable convolution](images/depthwise-separable_3.png)

일반 convolution을 사용하는 버전의 MobileNet 대비, 파라미터 수를 약 8배 감소시킬 수 있다.

![depthwise-separable vs full convolution](images/depthwise-separable_vs_conv.png)

> **Note**: 참고로 여러 채널 너비와 입력 해상도를 고려한 MobileNet 패밀리를 제공한다.
>
> - e.g., 0.75 MobileNet-224: 채널 수 0.75배, 입력 해상도 224x224

---

### 7.3.2 MobileNetV2: inverted bottleneck block

> [MobileNetV2: Inverted Residuals and Linear Bottlenecks 논문(2018)](https://arxiv.org/pdf/1801.04381.pdf)

**MobileNetV2**(2018)은 중간 레이어에서 출력 채널 수가 더 큰 **inverted bottleneck block** 구조를 제안했다.

| Inverted Bottleneck Block | stride=1 | stride=2<br>(**downsampling**) | 
| :---: | :---: | :---: |
| ![inverted residual block](images/inverted_residual_block.png) | ![mbv2 block stride](images/Mb_vs_MbV2_block_2.png) | ![mbv2 block stride](images/Mb_vs_MbV2_block_3.png) |

MobileNetV1 대비 더 적은 파라미터 수로 보다 우수한 성능을 달성하였다.

![MbV2 vs MbV1](images/mobilenetv1_vs_shufflenet_vs_mobilenetv2.png)

> **Note**: ReLU6를 사용한다.
>
> ![ReLU6](images/ReLU6.png)

---

### 7.3.3 MobileNetV3

> [Searching for MobileNetV3 논문(2019)](https://arxiv.org/pdf/1905.02244.pdf)

**MobileNetV3**는 MobileNetV2의 후속 논문으로, NetAdapt 알고리즘 및 hardware-aware NAS로 탐색하여 개선한 아키텍처이다.

- 일부 레이어에서 활성화 함수로 h-swish를 사용한다.

- 지연시간 병목인 last stage를 개선하기 위해, 1x1 해상도로 빠르게 축소한다. (avgpool을 앞당김)

| MobileNetV3-Large | MobileNetV3-Small |
| :---: | :---: |
| ![MbV3-Large](images/MbV3-Large.png) | ![MbV3-Small](images/MbV3-Small.png) |

> `SE`: Squeeze-and-Excitation block, `NL`: non-linearity, `HS`: h-swish, `RE`: ReLU, `NBN`: no batch normalization

> **Note**: **swish** vs **h-swish**
> 
> sigmoid 연산으로 하드웨어 비효율적(혹은 미지원)인 **swish**를 대체하기 위해, **h-swish**를 사용한다.
>
> | ReLU vs swish | swish vs h-swish |
> | :---: | :---: |
> | ![swish vs ReLU](images/swish_vs_ReLU.png) | ![swish vs h-swish](images/swish_vs_h-swish.png) |
>
>
> $$ \mathrm{swish} \ x = x \cdot {\sigma}(x) $$
>
> $$ \text{h-swish} = x \ { {\mathrm{ReLU}6(x+3)} \over {6} } $$

---