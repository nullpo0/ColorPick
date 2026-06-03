# ColorPush

ColorPush는 `panda-gym` 기반의 강화학습 로봇 제어 프로젝트이다. Panda robot이 빨강, 파랑, 초록 중 하나의 색을 가진 물체를 같은 색의 target zone으로 밀어 넣는 color-conditioned push task를 학습한다.

최종 task는 다음 조건을 가진다.

- 물체 색상은 episode마다 red, blue, green 중 하나로 정해진다.
- target zone은 색상별로 고정된 위치에 배치된다.
- 최종 환경에는 고정 장애물이 포함된다.
- robot은 `panda-gym`의 기본 Panda robot을 사용한다.
- custom 대상은 environment와 task이다.
- push 학습 안정성을 위해 end-effector 높이를 `push_height` 근처로 보조 제어한다.

## Project Structure

```
ColorPush/
├── config/                 # 학습/평가 실험 설정 파일
├── models/                 # 학습된 모델 저장 경로
├── runs/                   # TensorBoard 로그 저장 경로
├── scripts/                # 학습, 평가, 렌더링, 재생 CLI
├── src/
│   └── colorpush/
│       ├── config/         # JSON config loader 및 schema
│       ├── env/            # Gymnasium environment 구성 및 등록
│       ├── task/           # scene, observation, reward, success, collision 로직
│       ├── training/       # SB3 model/env factory, train/evaluate 루프
│       └── util/           # path, seed, camera 유틸
├── setup.sh
├── pyproject.toml
├── uv.lock
├── main.py                 # web GUI 실행
└── README.md
```

## Installation

Python 3.10과 `uv`를 사용한다. 새 환경에서는 아래 명령으로 의존성 설치와 기본 디렉터리 생성을 진행한다.

```bash
git clone https://github.com/nullpo0/ColorPush.git
./setup.sh
```

실행 권한이 없으면:

```bash
chmod +x setup.sh
./setup.sh
```

sac_shaped, sac_shaped_obstacle에 대해 학습한 모델을 제공한다.

[모델 다운로드](https://drive.google.com/drive/folders/1qKcqgPfotxNEujtoH5oGmYjDMjS3B8FR?usp=sharing)

`models/`에 저장

## Environment

등록되는 Gymnasium 환경 id는 다음과 같다.

```
ColorPush-v0
```

주요 환경 설정은 config의 `env`와 `env.task_kwargs`에서 조절한다.

```json
{
  "reward_type": "shaped",
  "control_type": "ee",
  "block_gripper": true,
  "lock_push_height": true,
  "push_height": 0.045,
  "task_kwargs": {
    "object_xy_range": 0.08,
    "object_start_position": [-0.1, 0.0, 0.02],
    "target_xy_threshold": 0.055,
    "use_obstacle": true,
    "obstacle_penalty": 0.2
  }
}
```

`lock_push_height`가 켜져 있으면 end-effector의 z축 action을 `push_height` 기준으로 보조 제어한다. 이 설정 덕분에 policy는 주로 xy 평면에서 물체를 미는 전략을 학습한다.

## Reward

현재 task는 세 가지 reward type을 지원한다.

```
sparse: 성공하면 0, 실패하면 -1
dense: object-target xy distance의 음수
shaped: object-target 거리 + ee-object 접근 보상 + success bonus
```

현재 실험에서는 `shaped` reward가 가장 안정적으로 학습되었다. `sparse + HER` 계열은 비교 실험용으로 유지한다.

## Configs

최종 실험 config:

| Config | Algorithm | Reward | Steps | Notes |
|---|---:|---:|---:|---|
| `config/colorpush_sac_shaped_obstacle.json` | SAC | shaped | 500k | 최종 obstacle task |

알고리즘 및 reward 비교 config:

| Config | Algorithm | Reward | Steps | Notes |
|---|---:|---:|---:|---|
| `config/colorpush_sac_shaped.json` | SAC | shaped | 200k | best baseline |
| `config/colorpush_ppo_shaped.json` | PPO | shaped | 200k | on-policy baseline |
| `config/colorpush_td3_shaped.json` | TD3 | shaped | 200k | deterministic off-policy 비교 |
| `config/colorpush_sac_her.json` | SAC + HER | sparse | 200k | sparse reward + HER |
| `config/colorpush_td3_her.json` | TD3 + HER | sparse | 200k | sparse reward + HER |
| `config/colorpush_ppo_sparse.json` | PPO | sparse | 200k | HER 없는 sparse 비교 |

관찰된 경향:

```
shaped 계열: SAC > PPO > TD3 순으로 success_rate 상승
sparse/HER 계열: 현재 step budget에서는 유의미한 성공률을 보이지 않음
obstacle 포함 최종 SAC shaped: 높은 성공률과 낮은 collision rate 달성
```

## Train
```
uv run scripts/train.py --config config/{config_name}.json
```

`checkpoint_freq`가 켜진 config는 `models/checkpoints/`에 중간 모델도 저장한다.

## Evaluation

학습된 모델의 success rate와 collision rate를 확인한다.

```
uv run scripts/evaluate.py models/{model_name}.zip \
  --config config/{config_name}.json \
  --episodes 100
```

출력 예시:

```
{'episodes': 100.0, 'success_rate': 1.0, 'collision_rate': 0.05, 'mean_reward': -1.6428}
```

## Playback

학습된 모델을 GUI로 재생한다.

```
uv run python scripts/play_model.py models/{model_name}.zip \
  --config config/{config_name}.json \
  --episodes 10 \
  --view {camera_preset}
```

사용 가능한 camera preset:

```
default, topdown, front, side
```

## Render

모델 없이 random action으로 환경만 확인한다.

```
uv run python scripts/render_env.py \
  --config config/{config_name}.json \
  --view {camera_preset} \
```

## TensorBoard

학습 중 또는 학습 후 TensorBoard를 실행한다.

```
uv run tensorboard --host 127.0.0.1 --port 6007
```

브라우저에서 접속:

```
http://127.0.0.1:6007
```

주로 확인할 지표:

```
rollout/success_rate
rollout/ep_rew_mean
rollout/ep_len_mean
train/actor_loss
train/critic_loss
```

## Web GUI

웹을 통해 GUI환경에서 조작할 수 있다.

```
uv run main.py
```
