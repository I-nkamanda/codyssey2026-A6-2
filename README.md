# A6-2 적은 이미지로 전이학습하고 전력 시계열 예측하기

두 독립 실험에서 모델이 어떤 조건에서 틀리는지 확인한다. 이미지는 ResNet-18 전이학습을, 시계열은 GRU 하루 앞 예측을 사용했다. 모델의 개선 여부는 실제 비교 결과를 그대로 기록했다.

## 실행

검증 환경은 Python 3.12, PyTorch 2.15.0 CPU, TorchVision 0.29.2다. 최초 실행 시 공개 자료와 가중치를 내려받으므로 인터넷이 필요하다. API 키나 `.env`는 필요하지 않다. [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), [ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html), [UCI 가정 전력](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)을 사용했다.

```bash
python -m pip install -r requirements.txt
mkdir -p data
curl -fL 'https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip' -o data/household.zip
python series_forecast.py data/household.zip
python image_transfer.py --download
```

이미지 원본과 모델은 Git에 포함하지 않았다. 이미 받아둔 CIFAR-10은 `data/cifar-10-batches-py/`에 두고, 로컬 ResNet-18의 ImageNet V1 가중치는 `--weights-file`로 전달할 수 있다. `--device mps`와 `--device cuda`도 지원하지만 기록된 성능은 CPU 실행 기준이다.

## 이미지 5개 범주의 few-shot 비교

클래스마다 CIFAR-10 학습 분할에서 40장으로 훈련하고 중복 없는 25장으로 검증했다. 공식 테스트 분할에서 클래스당 150장을 고정해 평가했다. 시작점과 평가 데이터를 공유하고, 전략마다 검증 손실이 가장 낮은 epoch를 선택했다.

| 방식 | 선택 epoch | 선택 시점 검증 정확도 | 테스트 정확도 |
|---|---:|---:|---:|
| 분류기만 학습 | 6 | 70.4% | **69.20%** |
| 전체 미세조정 | 5 | 60.0% | 66.93% |
| 전체 미세조정과 증강 | 5 | 60.0% | 64.00% |

전체 미세조정은 훈련 정확도 99.5%와 검증 60.0%의 차이를 보였다. 이 설정에서는 증강이 테스트 정확도를 회복시키지 못했다. [학습 곡선](reports/image_learning_curves.png) · [이미지 측정값](reports/image_metrics.json)

검증 손실로 가장 먼저 선택된 분류기만 학습한 설정에서, 테스트 오분류 중 확신도가 높은 30장을 골라 **실제 이미지를 한 장씩 시각 검토**했다. [오분류 갤러리](reports/image_error_gallery.png)와 [30장 검토표](reports/image_error_review.csv)에는 이미지마다 관찰 가능한 단서를 적었다. 사람이 별도로 판정한 독립 주석은 없으며, 표의 태그는 실패 원인에 대한 관찰 가설이다.

## 전력 하루 앞 예측

UCI 한 가정의 분 단위 유효전력을 하루 평균 kW로 집계했다. 2006-12-17~2010-11-26의 1,441일을 시간순 70/10/20%로 나눴다. 관측 720분 미만인 날은 정답에서 제외하고, 모델 입력에서만 과거 관측값으로 채웠다. 테스트 평가는 실제 관측이 있는 278일이다. 온전히 28일 이전부터 전날까지의 값만 입력으로 사용했다.

| 방식 | MAE (kW) | RMSE (kW) | MAPE |
|---|---:|---:|---:|
| 전날 값 | 0.19855 | 0.27688 | 20.01% |
| 7일 이동평균 | 0.17638 | 0.24151 | 19.29% |
| EMA α=0.3 | **0.16874** | 0.23491 | **18.13%** |
| GRU | 0.16888 | **0.22924** | 18.46% |

GRU는 EMA보다 RMSE를 2.42% 낮췄지만, MAE는 0.08%, MAPE는 약 0.33%p 높았다. 특히 큰 오차에 더 민감한 RMSE에서 개선될 수 있으나 전체 지표에서 우월하다고 볼 수 없다. 베이스라인 점수는 GRU 학습 전에 같은 테스트 날짜에서 계산했다. 모델 선택에는 검증 손실만 사용했다.

[GRU 학습 곡선](reports/series_learning_curves.png) · [예측과 실제](reports/series_forecast.png) · [베이스라인 그래프](reports/series_baselines.png) · [진단과 누수 방지](reports/diagnosis.md) · [학습 문서](study/learning-guide.md) · [동료평가 PDF](study/peer-review-slides.pdf)
