# ColorPush Develop Instruction for Codex
이 문서는 codex가 잘못된 방향으로 개발하지 않도록 하는 지침서이다.

## Introduction
이 프로젝트는 강화학습 기반 로봇 제어 프로젝트이다. 좀 더 상세하게 설명하자면 panda-gym을 활용하여 환경을 커스텀하고 특정 task에서 여러 강화학습 알고리즘을 비교/분석하는 프로젝트이다.

## Tech Stack
- language : python 3.10
- package management : uv
- library :
    - panda-gym
    - gymnasium
    - stable-baselines3
    - tensorboard
    - etc..

## detail
- Goal : Train a Panda robot to perform a color-conditioned push task. A single object is spawned with one of three colors: red, blue, or green. The robot must push the object into the target zone with the same color.

장애물이 있고 color zone이 있는 커스텀된 환경에서 물체를 색에 알맞은 zone에 옮겨놓는 push task를 수행하도록 학습한다.

custom하는 부분은 env와 task이고 robot은 panda gym의 default robot을 사용한다.

## Code Style
```python
import module

GLOBAL_VARIABLE=

class Class:

def func():

def main():

if __name__=="__main__":
    main()
```
- 모든 python 파일은 용도에 따라 구성은 다를 순 있으나 위와 같은 순서로 작성한다.


## Rules
- 패키지 관리는 uv를 사용한다.
- 개발자의 요청이 있지 않는 한 md파일들을 변경하지 않는다.
- 모든 작업은 모듈화 및 캡슐화를 기본으로 하여 유지보수성과 가독성을 높인다.
- 불필요한 검증 실행이나 문법 확인을 하지 않는다.(하지 않으면 치명적인 경우엔 허용)


## Project Structure
```python
/config
/models
/runs
/scripts
/src
    /colorpick
        /env
        /task
        /training
        /config
        /analysis
        /util
/tmp
.gitignore
pyproject.toml
AGENTS.md
README.md
uv.lock
```