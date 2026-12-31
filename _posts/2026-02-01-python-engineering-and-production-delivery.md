---
layout: post
series: python-for-ai-infra
title: Python 在 AI-Infra（18）：项目工程化与生产交付
subtitle: Python Project Engineering and Production Delivery
tags: [Python]
catalog: true
updated: 2026-12-31
date: 2026-02-01
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 CPython 3.12.16、Ruff 0.17.8 发布于本文日期之后。

一个推理服务上线后一直正常。隔了很久，有人给它加了一行日志，重新构建镜像，服务启动就报错。报错的地方不是那行日志，而是一个没有人动过的依赖。

项目的依赖声明里写着 `fastapi>=0.115`，两次构建时一个字都没有改。但第一次构建装进来的 Pydantic 是 2.10.5，第二次是 2.14.4。

> **代码和依赖声明都没变，装出来的环境为什么会变？[^q0] 怎样让每一台机器、每一次构建都得到同一个服务？[^q1]**

## 一、总览

从源码到线上运行的服务，中间要经过六步：声明依赖、隔离环境、锁定版本、检查代码、打包、构建镜像。每一步留下一个文件或目录，下一步只读这个结果，不读开发者电脑上装好的环境。

全文用同一个项目 `inference-service`，每章给它加几行，第九章给出完整的文件。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：一个项目从声明依赖到构建镜像，每一步解决上一步留下的问题
flowchart TB
    subgraph A["得到同一个环境（第二至五章）"]
        direction TB
        C2["<b>声明（第二章）</b><br/>• 项目需要哪些包<br/>• 哪些包不进生产"]
        C3["<b>隔离（第三章）</b><br/>• 每个项目一个 .venv<br/>• 隔离不了 CUDA 驱动"]
        C4["<b>锁定（第四章）</b><br/>• 版本为什么会变<br/>• uv.lock<br/>• --locked 与 --frozen"]
        C5["<b>torch 与 CUDA（第五章）</b><br/>• 从哪个索引装<br/>• 驱动够不够新<br/>• 锁在项目里，还是由镜像提供"]
        C2 -->|"包装到哪里"| C3
        C3 -->|"环境分开了，版本仍会变"| C4
        C4 -->|"torch 有很多种构建"| C5
    end
    subgraph B["得到同一个服务（第六至八章）"]
        direction TB
        C6["<b>检查（第六章）</b><br/>• Ruff 与 mypy<br/>• 提交前与 CI"]
        C7["<b>打包（第七章）</b><br/>• wheel 里有什么<br/>• 在干净环境里装一次"]
        C8["<b>镜像（第八章）</b><br/>• 分层<br/>• 体积<br/>• 多阶段构建"]
        C6 -->|"检查通过，做成安装包"| C7
        C7 -->|"和解释器一起交付"| C8
    end
    C9["<b>完整骨架（第九章）</b><br/>• pyproject.toml<br/>• Dockerfile<br/>• CI"]
    C5 -->|"环境固定了，再看代码"| C6
    C8 -->|"放到一个项目里"| C9
    classDef a fill:#e3f2fd,stroke:#1565c0,color:#222
    classDef b fill:#fff3e0,stroke:#ef6c00,color:#222
    classDef c fill:#e8f5e9,stroke:#2e7d32,color:#222
    class C2,C3,C4,C5 a
    class C6,C7,C8 b
    class C9 c
```

**说明**：

- **声明**：`pyproject.toml` 写明项目需要什么，只写版本范围（[第二章](#二声明pyprojecttoml)）。
- **隔离**：同一个环境里一个包只能有一个版本，所以每个项目用自己的 `.venv`（[第三章](#三隔离虚拟环境)）。
- **锁定**：`uv.lock` 记下解析出的每个版本和文件哈希，开头的问题在这里解决（[第四章](#四锁定uvlock)）。
- **torch 与 CUDA**：同一个 torch 版本有多种构建，装错了 GPU 就用不了（[第五章](#五torch-与-cuda)）。
- **检查**：Python 没有编译器把关，要自己把 Ruff、mypy 和测试放进 CI（[第六章](#六检查ruff-与-mypy)）。
- **打包**：wheel 可能漏文件，要在干净环境里装一次才知道（[第七章](#七打包wheel)）。
- **镜像**：依赖和代码分层，torch 与 CUDA 库决定体积（[第八章](#八镜像分层体积与多阶段构建)）。
- **完整骨架**：把前面加过的内容放到一起（[第九章](#九完整骨架)）。

### 1. 一个依赖在五个文件里的样子

以 Pydantic 为例，看它从声明到进入镜像，每一步变成了什么：

![Pydantic 在 pyproject.toml、uv.lock、.venv、wheel 和镜像里分别记成什么](/img/in-post/python-engineering-and-production-delivery-five-files.svg)

第四行最容易弄错：**wheel 里记的又是版本范围，锁文件没有跟着它走**。别人用 `pip install` 安装这个 wheel 时，会按当天的索引重新解析一遍。所以服务的交付物是镜像，不能只是一个 wheel：镜像里的环境已经按锁装好了。

### 2. 本文的章节安排

| 章 | 主题 | 小节 |
|---|---|---|
| 二 | 声明：pyproject.toml | 1 项目信息与运行依赖<br/>2 哪些依赖不进生产<br/>3 命令行入口<br/>4 构建后端 |
| 三 | 隔离：虚拟环境 | 1 两个项目共用一个环境会怎样<br/>2 .venv 怎样生效<br/>3 .venv 隔离不了什么<br/>4 什么时候需要 conda |
| 四 | 锁定：uv.lock | 1 版本范围会漂移<br/>2 锁文件记了什么<br/>3 用哪个工具<br/>4 声明改了、锁没改<br/>5 要不要写版本上界<br/>6 包从哪个索引来 |
| 五 | torch 与 CUDA | 1 +cu126 是什么<br/>2 装错构建的一条命令<br/>3 只让 torch 走 PyTorch 索引<br/>4 驱动够不够新<br/>5 一份锁覆盖两个平台<br/>6 torch 由谁提供 |
| 六 | 检查：Ruff 与 mypy | 1 Ruff 查什么<br/>2 Ruff 查不出什么<br/>3 已有项目怎么开始用<br/>4 提交前检查与 CI |
| 七 | 打包：wheel | 1 wheel 里有什么<br/>2 从文件名看能不能装<br/>3 在干净环境里装一次 |
| 八 | 镜像：分层、体积与多阶段构建 | 1 依赖和代码分开装<br/>2 体积花在哪里<br/>3 运行镜像里只留 .venv<br/>4 启动几个 worker |
| 九 | 完整骨架 | 1 目录<br/>2 pyproject.toml<br/>3 Dockerfile<br/>4 CI |
| 十 | 本文小结 | |
| 十一 | 自测 | 5 道题 |

Table: 本文的章节安排

### 3. 与 Java 工具链的主要差别

| 关注点 | Java | Python |
|---|---|---|
| 依赖解析 | Maven / Gradle 内建 | `pyproject.toml` 只是声明，由 pip、uv、Poetry 等工具解析 |
| 版本锁定 | 版本通常写死；Gradle 有依赖锁定 | 声明里通常写范围，另用锁文件记录结果 |
| 多版本共存 | 按坐标存放，各进程有自己的 classpath | 一个环境里一个包只有一个版本，靠虚拟环境分开 |
| 包名 | `groupId:artifactId` | 只有一个名字，先注册先得 |
| 类型检查 | 编译时强制 | mypy / pyright 单独运行，不运行就没有检查 |
| 安装包 | jar，多数与平台无关 | wheel，AI 库多数按 Python 版本和平台分别构建 |
| 应用框架 | 常用 Spring 统一约定 | 没有对应的统一框架，规范由项目自己定 |

Table: Java 与 Python 工程化工具链的主要差别

## 二、声明：pyproject.toml

本文以 **Python 3.12** 为准，用到的工具是 uv 0.14.0、Ruff 0.17.8、mypy 2.5.0。

### 1. 项目信息与运行依赖

`pyproject.toml` 是 Python 项目的统一配置文件，位置相当于 Maven 的 `pom.xml`。先写最基本的一段：

```toml title="pyproject.toml：项目信息与运行依赖"
[project]
name = "inference-service"
version = "0.1.0"
description = "Model inference service"
readme = "README.md"
requires-python = ">=3.12,<3.13"
license = "Apache-2.0"
dependencies = [
    "fastapi>=0.170",
    "pydantic>=2.14",
    "pydantic-settings>=2.10",
    "torch==2.14.0",
    "uvicorn[standard]>=0.35",
]
```

- **`requires-python`**：项目支持哪些 Python 版本。它只用来判断能不能装，不会替你安装解释器。
- **`dependencies`**：代码运行时直接用到的包。FastAPI 自己依赖的 Starlette 不用写，解析时会带进来。
- **版本范围**：多数包只写下界。torch 写死，因为它的构建要和 CUDA 对应（第五章）。

### 2. 哪些依赖不进生产

pytest 和 mypy 只在开发时用；从 S3 读模型的 `boto3` 只有一部分部署需要。这两种情况写在不同的地方：

```toml title="pyproject.toml：给使用者的选项与给开发者的工具"
[project.optional-dependencies]
s3 = ["boto3>=1.40"]                 # 使用者可以选：pip install inference-service[s3]

[dependency-groups]
dev = ["pytest>=9.2", "ruff>=0.17"]  # 只给开发者用，不写进安装包
```

区别是**安装这个包的人能不能看到它**。`optional-dependencies`（也叫 extra）会写进 wheel 的元数据，`dependency-groups` 不会。

用一个只依赖 FastAPI 的小项目，加上面两段，`uv sync` 装的包是：

| 命令 | fastapi 与它的依赖 | dev 组 | s3 | 包的总数 |
|---|---|---|---|---|
| `uv sync` | 装 | **装** | 不装 | 17 |
| `uv sync --no-dev` | 装 | 不装 | 不装 | 11 |
| `uv sync --no-dev --extra s3` | 装 | 不装 | **装** | 18 |

Table: uv sync 的三种写法各装哪些包

第一行要注意：`uv sync` **默认会装 `dev` 组**，构建生产镜像时必须加 `--no-dev`。

### 3. 命令行入口

```toml title="pyproject.toml：声明一个命令"
[project.scripts]
inference-server = "inference_service.cli:main"
```

等号右边是「模块:函数」。安装后，`.venv/bin/` 下会多一个 `inference-server` 脚本，运行它就是调用 `main()`：

```python title="src/inference_service/cli.py：命令的实现"
import argparse

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run("inference_service.main:app", host=args.host, port=args.port)
```

同一套入口点机制也用来发现插件，见[《动态机制（下）》的「入口点」一节](/python-dynamic-mechanisms-building-a-plugin-system.html#3-入口点)。

### 4. 构建后端

把源码做成 wheel 的程序叫**构建后端**。`pip` 和 `uv` 自己不会构建，它们按这一段去找后端：

```toml title="pyproject.toml：用 setuptools 构建，包在 src/ 下"
[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["src"]
```

写 `>=77`，是因为 `license = "Apache-2.0"` 这种写法从 setuptools 77 起才支持。包放在 `src/` 下的原因，见[《模块与导入系统》](/python-modules-and-the-import-system.html)讲项目布局的一章。

| 后端 | 适合 |
|---|---|
| `setuptools` | 用得最多，纯 Python 和简单的 C 扩展 |
| `hatchling`、`uv_build` | 纯 Python，配置更少 |
| `scikit-build-core` | 用 CMake 编译 C++ / CUDA 扩展 |
| `maturin` | Rust 扩展，例如 `pydantic-core` |

Table: 常见的构建后端

## 三、隔离：虚拟环境

### 1. 两个项目共用一个环境会怎样

`import pydantic` 会到 `sys.path` 列出的目录里找。第三方包都装在其中的 `site-packages` 目录，一个包占一个子目录，目录名里没有版本号。所以**一个环境里，一个包只能有一个版本**。

![共用 site-packages 时，后装的版本覆盖先装的；各用一个 .venv 时两个版本并存，但解释器、系统库和 CUDA 驱动仍是同一份](/img/in-post/python-engineering-and-production-delivery-shared-vs-venv.svg)

左边是共用环境：项目 A 要 Pydantic 1.10，项目 B 装 2.14 时把它覆盖了，A 就坏了。右边给每个项目建一个**虚拟环境**，也就是一份独立的 `site-packages`，两个版本互不影响。

> [!NOTE] 与 Java 对照：classpath
> Maven 按坐标把每个版本存成单独的目录，运行时由 classpath 选一个，所以两个项目可以共用一个本地仓库。Python 的 `site-packages` 里没有版本这一层，只能给每个项目一个目录。uv 有全局缓存，`.venv` 里的文件会尽量链接到缓存，不会每个项目都占一份完整的空间。

### 2. .venv 怎样生效

```bash title="创建虚拟环境，用两种方式运行里面的 Python"
uv venv --python 3.12              # 生成 .venv/

source .venv/bin/activate          # 方式一：激活，把 .venv/bin 放到 PATH 最前面
python -m pytest

.venv/bin/python -m pytest         # 方式二：不激活，直接写路径
```

两种方式效果相同，因为决定环境的是**运行了哪个 `python`**，不是有没有激活。`.venv/bin/python` 启动时会读旁边的 `pyvenv.cfg`：

```ini title=".venv/pyvenv.cfg：这个环境用哪个解释器、看不看得到全局的包"
home = /Users/argan/.local/share/uv/python/cpython-3.12-macos-x86_64-none/bin
version_info = 3.12
include-system-site-packages = false
```

- **`home`**：真正的解释器在这里。`.venv` 里没有完整的 Python，不能单独拷到别的机器上用。
- **`include-system-site-packages = false`**：看不到解释器全局安装的包。第五章用基础镜像里的 torch 时，要把它改成 `true`。

脚本和 Dockerfile 里用第二种方式，或者用 `uv run pytest`，不依赖 shell 有没有激活过。

### 3. .venv 隔离不了什么

上图右边的下半部分，两个项目仍然共用三样东西：

- **解释器**：`.venv` 绑定创建时的那个 Python。要换版本，就用 `uv python install 3.12` 装好，再重建 `.venv`。
- **系统库**：glibc、libstdc++ 来自操作系统。
- **CUDA 驱动**：整台机器只有一份。驱动太旧，换多少个 `.venv` 都没有用。

前两样可以靠容器固定下来（第八章），驱动连容器也固定不了，要单独核对（第五章第 4 节）。

### 4. 什么时候需要 conda

conda 除了 Python 包，还能把 CUDA toolkit、MKL、GDAL、ffmpeg 和编译器装进环境。所以只看一条：**需要这些非 Python 的库，又没有别的办法提供它们时，用 conda**。

- **用得上**：共享的 HPC 集群，没有 root 权限，也不能用容器。
- **用不上**：用容器交付的服务，系统库由镜像提供。本文是这一种，后面都用 uv。

> [!NOTE] 在 conda 环境里用 pip
> conda 不会管理 pip 装进来的包，之后再执行 `conda install` 可能覆盖它们的文件。必须混用时，先用 conda 装完能装的，最后再用 pip，之后要改动就重建环境。

## 四、锁定：uv.lock

### 1. 版本范围会漂移

回到开头的问题。依赖声明里只有一行 `fastapi>=0.115`，用 uv 的 `--exclude-newer` 选项模拟在三个日期解析：

![同一行 fastapi>=0.115 在三个日期解析出三组版本；只把 FastAPI 写死，Pydantic 仍然变化](/img/in-post/python-engineering-and-production-delivery-drift.svg)

上半部分三次的结果都不同，**因为「满足 `>=0.115` 的最新版本」每天都可能变**。

下半部分把 FastAPI 写死成 `==0.115.6`。Starlette 不再变，因为这个版本的 FastAPI 给它写了上界。**Pydantic 仍从 2.10.5 变成 2.14.4**，因为 FastAPI 对它没有限制得那么紧。开头那次事故就是这样来的：变的是没有写进声明的**传递依赖**。

所以只写死直接依赖不够，要把解析出来的每一个包都记下来。

### 2. 锁文件记了什么

`uv lock` 解析一次，把结果写进 `uv.lock`。其中 Pydantic 的一段是：

```toml title="uv.lock：Pydantic 的一段（省略 url 与上传时间）"
[[package]]
name = "pydantic"
version = "2.14.4"
source = { registry = "https://pypi.org/simple" }
dependencies = [
    { name = "annotated-types" },
    { name = "pydantic-core" },
    { name = "typing-extensions" },
    { name = "typing-inspection" },
]
wheels = [
    { url = "…/pydantic-2.14.4-py3-none-any.whl",
      hash = "sha256:653a2ad9f6d8…", size = 494865 },
]
```

它记了四件事：

- **确切的版本**，包括传递依赖。
- **从哪个索引来**。
- **依赖哪些包**，所以能查出一个包是谁带进来的（`uv tree`）。
- **每个文件的哈希**。安装时文件内容对不上，就会失败。

`inference-service` 声明了 5 个运行依赖，锁里有 81 个包。

| | `pyproject.toml` | `uv.lock` |
|---|---|---|
| 内容 | 能接受的范围 | 这次选中的版本和文件 |
| 谁来改 | 人 | 工具，不手改 |
| 进 git | 是 | 服务必须提交 |
| 随 wheel 发布 | 是 | **否** |

Table: 声明与锁文件的分工

库也可以提交锁文件，用来固定自己的开发环境，但使用这个库的人不会用到它。

### 3. 用哪个工具

| 工具 | 锁文件 | 管理虚拟环境 | 安装 Python | 适合 |
|---|---|---|---|---|
| pip | 自己不维护项目锁；常配合 pip-tools 生成 `requirements.txt` | 否 | 否 | 只需要安装 |
| Poetry | `poetry.lock` | 是 | 实验性支持 | 已经在用它的项目 |
| **uv** | `uv.lock` | 是 | 是 | **新项目** |
| conda | 需要 conda-lock 等工具 | 是 | 是 | 要管理系统库 |

Table: 依赖管理工具的选择

选 uv，是因为解析、锁定、建环境和安装 Python 用一个工具就够，而且一份锁能覆盖多个平台（第五章第 5 节）。日常用到的命令：

```bash title="uv 的常用命令"
uv add httpx                 # 加依赖，同时改 pyproject.toml 和 uv.lock
uv add --dev pytest          # 加到 dev 组
uv lock --upgrade            # 主动升级，重新解析全部包
uv sync                      # 让 .venv 与锁一致
uv run pytest                # 在 .venv 里运行
uv tree                      # 查看谁依赖谁
```

> [!NOTE] requirements.txt 能不能当锁文件
> 要看内容。手写的 `fastapi>=0.115` 只是声明。`pip-compile --generate-hashes` 生成的文件列出全部版本和哈希，再用 `pip install --require-hashes` 安装，就能起到锁的作用。
>
> Python 也有了标准的锁文件格式 `pylock.toml`（PEP 751）。uv 平时用自己的 `uv.lock`，需要交给别的工具时用 `uv export --format pylock.toml` 导出。

### 4. 声明改了、锁没改

有人把声明从 `pydantic>=2.11` 改成 `pydantic>=2.14`，忘了更新锁，锁里还是 2.11.7。两个只差一个参数的命令，结果相反：

```console title="--locked：发现锁过期，报错退出"
$ uv sync --locked
error: The lockfile at `uv.lock` needs to be updated, but `--locked` was provided.
  cause: Requirements for `stale==0.1.0` changed from `pydantic>=2.11` to `pydantic>=2.14`

hint: To update the lockfile, run `uv lock`.
```

```console title="--frozen：不检查，照旧锁安装 2.11.7，并且成功退出"
$ uv sync --frozen
Installed 5 packages in 36ms
 + annotated-types==0.7.0
 + pydantic==2.11.7
 + pydantic-core==2.33.2
 + typing-extensions==4.14.1
 + typing-inspection==0.4.1
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 380}}}%%
%% 图：同一份过期的锁，三个命令各走到哪里
flowchart TB
    E["<b>声明与锁不一致</b><br/>• 声明：pydantic>=2.14<br/>• 锁：2.11.7"]
    E -->|"uv sync"| D["<b>更新锁，再安装</b><br/>• 装上 2.14.4<br/>• 用在开发机"]
    E -->|"uv sync --locked"| L["<b>报错</b><br/>• 什么都不装<br/>• 用在 CI"]
    E -->|"uv sync --frozen"| F["<b>不检查</b><br/>• 装上 2.11.7<br/>• 用在 CI 之后的镜像构建"]
    classDef ok fill:#e8f5e9,stroke:#2e7d32,color:#222
    classDef bad fill:#fdecea,stroke:#c0392b,color:#222
    classDef warn fill:#fff3e0,stroke:#ef6c00,color:#222
    class D ok
    class L bad
    class F warn
```

- **开发机用 `uv sync`**：改完声明，锁会一起更新，两个文件一起提交。
- **CI 用 `uv sync --locked`**：锁过期就失败，不替开发者改。
- **镜像构建用 `uv sync --frozen`**：CI 已经查过，这里只管照着锁装。如果镜像不经过 CI 就构建，这里也要用 `--locked`。

### 5. 要不要写版本上界

先看几种写法各接受哪些版本：

| 写法 | 2.9 | 2.10.0 | 2.10.4 | 2.11 | 3.0 |
|---|---|---|---|---|---|
| `>=2.10` | | ✓ | ✓ | ✓ | ✓ |
| `>=2.10,<3` | | ✓ | ✓ | ✓ | |
| `~=2.10` | | ✓ | ✓ | ✓ | |
| `~=2.10.0` | | ✓ | ✓ | | |
| `==2.10.4` | | | ✓ | | |
| `!=2.10.0` | ✓ | | ✓ | ✓ | ✓ |

Table: 六种版本写法各接受哪些版本

`~=` 只允许最后一位往上变，所以 `~=2.10` 和 `~=2.10.0` 差别很大。

- **服务**：只写下界。版本由锁固定，写上界只会让升级多一道手续。
- **库**：默认也不写。你的库写了 `<3`，别人的项目里另一个库要求 `>=3`，两个库就装不到一起，哪怕你的代码其实能用。
- **已知某个版本有问题**：用 `!=` 排除那一个。

### 6. 包从哪个索引来

PyPI 的包名没有 groupId，谁先注册就是谁的。公司内部有个包叫 `acme-utils`，只放在私有索引上，这时有人在 PyPI 上注册了同名的 `acme-utils 99.0`：

- **`pip install --extra-index-url <私有索引>`**：pip 把两个索引的候选放在一起，选版本最高的，装到 99.0，也就是别人的包。这种攻击叫 dependency confusion。
- **uv 的默认行为**：按顺序找，在第一个有这个包的索引停下。私有索引写在前面，就不会再去看 PyPI。

更明确的做法是写清楚每个包从哪里来，第五章第 3 节给 torch 这样配置。

> [!NOTE] 检查已知漏洞
> 锁文件固定了版本，也会把有漏洞的版本一直固定下去。用 `uv tool run pip-audit` 定期检查，发现问题后用 `uv lock --upgrade-package <包名>` 只升级那一个。

## 五、torch 与 CUDA

前面的方法对所有 Python 项目都适用，torch 要多考虑一层：**同一个版本号有好几种构建**，每一种针对一个 CUDA 版本，自带几个 GB 的 CUDA 库。版本锁对了，构建选错了，GPU 仍然用不了。

### 1. +cu126 是什么

```text title="同一个 torch 2.14.0 的几种构建"
2.14.0+cu126      针对 CUDA 12.6 编译
2.14.0+cu130      针对 CUDA 13.0 编译
2.14.0+cpu        不带 CUDA
2.14.0            PyPI 上的默认构建，Linux 上针对 CUDA 13.0
```

`+` 后面叫**本地版本标识**（local version）。关于它有三条规则：

- **PyPI 不收带 `+` 的版本**，所以 `+cu126` 只能从 PyTorch 自己的索引装。
- **`==2.14.0` 能匹配 `2.14.0+cu126`**：没有写 `+` 时，比较会忽略它。
- **排序时，只有前面的版本号相同才看 `+`**：`2.14.0 < 2.14.0+cu126 < 2.15.0`。下一节的错误就来自这一条。

### 2. 装错构建的一条命令

想装 CUDA 12.6 的构建，两种写法只差几个字母：

```bash title="追加索引与替换索引"
# 追加一个索引：装到 2.16.0
pip install torch --extra-index-url https://download.pytorch.org/whl/cu126

# 替换默认索引：装到 2.14.1+cu126
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

第一种写法不会报错，但装到的不是 cu126 的构建：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：追加索引时，pip 把两个索引的候选合在一起，选版本最高的
flowchart TB
    R["<b>pip install torch</b><br/>--extra-index-url …/whl/cu126"]
    R --> P["<b>PyPI</b><br/>• 最高 2.16.0<br/>• CUDA 13 的构建"]
    R --> T["<b>PyTorch cu126 索引</b><br/>• 最高 2.14.1+cu126<br/>• 后面的版本不再提供 cu126"]
    P --> V{"比较版本号"}
    T --> V
    V -->|"2.16.0 > 2.14.1"| W["<b>装上 2.16.0</b><br/>CUDA 13 的构建"]
    classDef bad fill:#fdecea,stroke:#c0392b,color:#222
    class W bad
```

当两边的最高版本都是 2.14.1 时，`2.14.1+cu126` 排在前面，这条命令是对的。后来 PyPI 有了更高的版本，**同一条命令就换了结果**。

### 3. 只让 torch 走 PyTorch 索引

替换索引也有问题：`fastapi` 不在 PyTorch 的索引上。所以要按包指定，只让 torch 从那里装：

```toml title="pyproject.toml：Linux 上的 torch 从 cu126 索引装"
[[tool.uv.index]]
name = "pytorch-cu126"
url = "https://download.pytorch.org/whl/cu126"
explicit = true          # 只有下面点名的包才用这个索引

[tool.uv.sources]
torch = [
    { index = "pytorch-cu126", marker = "sys_platform == 'linux'" },
]
```

`marker` 限定只在 Linux 上这样做。macOS 没有 CUDA，torch 仍从 PyPI 安装。

### 4. 驱动够不够新

说到「CUDA 版本」时，可能指三样不同的东西：

![CUDA 的三层：驱动在宿主机上，CUDA 库和 torch 在 .venv 里；驱动 550 能用 cu126 的构建，用不了 CUDA 13 的构建](/img/in-post/python-engineering-and-production-delivery-cuda-layers.svg)

上面两层都随 `pip install torch` 装进 `.venv`，它们之间已经配好。**需要自己核对的只有一条线：宿主机的驱动，够不够这套 CUDA 库的最低要求**。

图里的机器装的是 550 驱动：

- **`2.14.0+cu126`**：CUDA 12.x 要求驱动不低于 525，550 够用。
- **PyPI 上的默认构建**：CUDA 13.x 要求不低于 580，550 不够。

所以上一节那条命令装错之后，会在这台机器上出问题。用两条命令核对：

```bash title="查看驱动版本，以及 torch 用的 CUDA 版本"
nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda)"
python -c "import torch; print(torch.cuda.is_available())"
```

`nvidia-smi` 里要看的是 Driver Version。旁边的 CUDA Version 是这个驱动支持的最高版本，不是已经安装的版本。

| 现象 | 多半是哪一层 |
|---|---|
| `CUDA driver version is insufficient for CUDA runtime version` | 驱动太旧，升级驱动，或者换用更低 CUDA 版本的构建 |
| `torch.cuda.is_available()` 是 `False` | 装成了 CPU 构建、容器没有挂上 GPU，或者驱动不可用 |
| `undefined symbol: …` | 某个扩展是按另一个 torch 版本编译的 |
| `no kernel image is available for execution` | 显卡的架构不在这个 wheel 的编译目标里 |

Table: 常见报错对应哪一层

### 5. 一份锁覆盖两个平台

开发用 Mac，部署用 Linux，不需要两份锁。`uv.lock` 会按平台分别记录。告诉它项目支持哪几种就行：

```toml title="pyproject.toml：项目支持的平台"
[tool.uv]
environments = [
    "sys_platform == 'linux' and platform_machine == 'x86_64'",
    "sys_platform == 'darwin' and platform_machine == 'arm64'",
]
```

重新执行 `uv lock`，锁里就有两个 torch：

| 平台 | 锁里的 torch | 来源 |
|---|---|---|
| Linux x86_64 | `2.14.0+cu126`，以及它依赖的 CUDA 库 | PyTorch cu126 索引 |
| macOS arm64 | `2.14.0` | PyPI |

Table: 同一份 uv.lock 里两个平台各装哪个 torch

不在列表里的平台不能安装。在 Intel 芯片的 Mac 上执行 `uv sync`，会得到：

```text title="平台不在 environments 里时的报错"
error: The current Python platform is not compatible with the lockfile's supported environments
```

### 6. torch 由谁提供

torch 可以锁在项目里，也可以用镜像里已经装好的。NVIDIA 的 NGC 镜像（`nvcr.io/nvidia/pytorch`）就自带 torch 和一整套 CUDA 库。

| | 锁在项目里 | 由基础镜像提供 |
|---|---|---|
| 版本记在哪 | `uv.lock` | 镜像的 digest |
| 开发机与线上是否相同 | 同一份锁 | 要另外核对 |
| 适合 | **多数服务，本文的默认做法** | 平台团队统一维护镜像；或者需要 NVIDIA 优化过的构建 |

Table: 提供 torch 的两种做法

用镜像里的 torch，要同时满足三个条件：

- **镜像里的 Python 版本符合 `requires-python`**。
- **`.venv` 能看到镜像里的包**：创建时加 `--system-site-packages`。
- **镜像用 digest 固定**，不只写 tag。

第一条不满足时没有明显的提示。项目要求 Python 3.12 以上，而镜像里是 3.10，结果是这样：

```console title="解释器不符合要求时，uv 会重建 .venv（用本机的 Python 3.10 模拟）"
$ uv venv --python 3.10 --system-site-packages .venv
warning: The requested interpreter resolved to Python 3.10.22, which is
  incompatible with the project's Python requirement: `>=3.12` …
$ grep system .venv/pyvenv.cfg
include-system-site-packages = true

$ uv sync --frozen
Using CPython 3.12.16
Removed virtual environment at: .venv
Creating virtual environment at: .venv
$ grep system .venv/pyvenv.cfg
include-system-site-packages = false
```

`uv sync` 删掉了 3.10 的环境，换成自己找到的 3.12，`true` 也变回了 `false`。命令本身是成功的，要到运行时 `import torch` 才会失败。所以在 Dockerfile 里装完依赖后，要立刻导入一次：

```dockerfile title="Dockerfile 片段：使用 NGC 镜像里的 torch（未实际构建）"
# 26.11 自带 Python 3.12；生产中再加上 @sha256:<digest>
FROM nvcr.io/nvidia/pytorch:26.11-py3
ENV UV_PYTHON_DOWNLOADS=never
RUN uv venv --python "$(command -v python)" --system-site-packages /app/.venv
RUN uv sync --frozen --no-dev --no-install-project
RUN /app/.venv/bin/python -c "import torch; print(torch.__version__, torch.version.cuda)"
```

用这种做法时，要把 `torch` 从 `dependencies` 里去掉，否则 `uv sync` 会在 `.venv` 里再装一份，挡住镜像里的那一份。

## 六、检查：Ruff 与 mypy

Java 代码有类型错误，编译就过不了。Python 只检查语法，类型写错的代码照样能启动，执行到那一行才报错。所以检查要自己加，放在代码合并之前。

### 1. Ruff 查什么

Ruff 做两件事：`ruff format` 统一格式，`ruff check` 按规则找问题。以前这些由 flake8、isort、Black 等几个工具分别完成。

下面的接口能通过测试，但 `time.sleep` 会停住整个事件循环，这期间别的请求都得不到处理：

```python title="retry.py：协程里用了同步的 sleep"
import time


async def wait_and_retry() -> None:
    time.sleep(1)
```

```text title="ruff check 的结果"
ASYNC251 Async functions should not call `time.sleep`
```

`ASYNC251` 属于 `ASYNC` 这组规则。要用哪些组，写在 `pyproject.toml` 里：

```toml title="pyproject.toml：启用的 Ruff 规则"
[tool.ruff]
line-length = 100
src = ["src", "tests"]          # 哪些是自己的包，排序 import 时用

[tool.ruff.lint]
select = [
    "E", "W", "F",   # 基本的语法和风格问题，未使用或未定义的名称
    "I", "UP",       # import 排序，换成新语法
    "B", "SIM",      # 常见的 bug 写法，可以简化的写法
    "ASYNC",         # 协程里的阻塞调用等
    "RUF", "PGH",    # Ruff 自带的规则，禁止不写规则码的忽略注释
]
ignore = ["E501"]    # 行长由 ruff format 处理

[tool.ruff.lint.per-file-ignores]
"__init__.py" = ["F401"]        # 这里的 import 是为了重新导出，不算未使用
```

不用再写 Python 版本，Ruff 会读 `requires-python`。

### 2. Ruff 查不出什么

Ruff 一次看一个文件，不推导类型。下面的代码 Ruff 不会报类型问题，但用户不存在时会在最后一行抛 `AttributeError`：

```python title="users.py：没有处理 None"
from dataclasses import dataclass


@dataclass
class User:
    name: str


def get_user(uid: int) -> User | None:
    return User("Alice") if uid == 1 else None


print(get_user(2).name)
```

```text title="mypy 的结果"
error: Item "None" of "User | None" has no attribute "name"  [union-attr]
```

mypy 知道 `get_user` 可能返回 `None`，因为它会跟着函数签名推导。反过来，它不管 import 有没有排序、协程里有没有 `time.sleep`。所以**两个都要跑**：Ruff 看写法，mypy 看类型。mypy 怎么逐步变严格，见[《类型系统（中）——类型信息的分发与消费》](/python-type-information-distribution-and-consumption.html)。

### 3. 已有项目怎么开始用

一次打开全部规则，老项目可能报出几千条。分三步：

| 步骤 | 命令 | 代码会怎样 |
|---|---|---|
| 1 自动修复 | `ruff check --select I,UP --fix .`<br/>`ruff format .` | 只改 import 顺序、语法和格式，单独提交 |
| 2 给存量问题加标记 | `ruff check --add-noqa .` | 每条现有问题的行尾加上 `# noqa: F401` 这样的注释 |
| 3 放进 CI | `ruff check .` | 老问题被忽略，新写的代码有问题就失败 |

Table: 在已有项目里启用 Ruff 的三步

只想知道每种问题有多少，用 `ruff check --statistics .`，它不改代码。

以后手写 `# noqa` 时，要写规则码和原因：

```python title="忽略一条规则：写明是哪条、为什么"
import myops._C  # noqa: F401  导入时注册算子，去掉会找不到算子
```

只写 `# noqa` 会把这一行所有的规则都关掉，包括以后新增的。前面启用的 `PGH` 会拦住这种写法。

### 4. 提交前检查与 CI

同样的检查放在两个地方，作用不同：

| | pre-commit | CI |
|---|---|---|
| 什么时候 | 本机 `git commit` 时 | 推送之后 |
| 作用 | 几秒内发现格式问题 | 不通过就不能合并 |
| 能不能跳过 | 能，`git commit --no-verify` | 不能 |

Table: pre-commit 与 CI 的分工

```yaml title=".pre-commit-config.yaml：提交前运行 Ruff，并拦住大文件"
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.17.8
    hooks:
      - id: ruff-check
        args: [--fix]
      - id: ruff-format

  - repo: https://github.com/pre-commit/pre-commit-hooks
    rev: v5.0.0
    hooks:
      - id: check-added-large-files
        args: [--maxkb=1000]
```

- **`check-added-large-files`**：防止把模型权重提交进 git。文件一旦进了历史，就很难彻底删掉。
- **mypy 没有放在这里**：pre-commit 给每个工具单独建环境，里面没有项目的依赖，mypy 看不到 Pydantic 和 torch 的类型。放在 CI 里，用项目自己的 `.venv` 运行。

第一次使用时执行 `uv run pre-commit install`，把它装成 git 的钩子。

## 七、打包：wheel

### 1. wheel 里有什么

`uv build` 会生成两个文件：**sdist** 是源码包（`.tar.gz`），**wheel** 是构建好的安装包（`.whl`）。安装 wheel 就是解压到 `site-packages`，不执行任何构建步骤。

wheel 是一个 zip 文件，可以直接看里面有什么：

```console title="构建并查看 wheel 的内容"
$ uv build --wheel
$ unzip -l dist/inference_service-0.1.0-py3-none-any.whl
   Length  Name
       31  inference_service/__init__.py
      313  inference_service/cli.py
      427  inference_service/main.py
        0  inference_service/py.typed
      ...  inference_service-0.1.0.dist-info/METADATA
       91  inference_service-0.1.0.dist-info/WHEEL
       64  inference_service-0.1.0.dist-info/entry_points.txt
       18  inference_service-0.1.0.dist-info/top_level.txt
      ...  inference_service-0.1.0.dist-info/RECORD
```

- **没有**：Python 解释器、FastAPI 等依赖、`uv.lock`、测试。
- **`METADATA`**：记着依赖的版本范围，`pip` 按它去解析。
- **`entry_points.txt`**：安装时按它生成 `inference-server` 命令。
- **`py.typed`**：一个空文件，告诉 mypy 这个包带有类型注解。

### 2. 从文件名看能不能装

![两个 wheel 文件名逐段对齐：torch 只能装在 CPython 3.12、glibc 2.28 以上的 Linux x86_64；fastapi 不限平台](/img/in-post/python-engineering-and-production-delivery-wheel-name.svg)

安装时，`pip` 和 `uv` 用后三段判断这个文件适不适合当前环境。找不到合适的 wheel，就下载 sdist 在本机编译，这时才需要编译器和 CUDA toolkit。安装 `flash-attn` 会卡很久，就是因为它在 PyPI 上只有源码包。

> [!NOTE] 带 CUDA 扩展的包还要对上 torch
> 用 PyTorch 普通 C++ 接口编译的扩展，和编译时用的 torch 版本绑在一起，而 wheel 的文件名里没有这项信息。装得上、导入时报 `undefined symbol`，多半是 torch 版本换了，要重新编译这个扩展。

### 3. 在干净环境里装一次

给 `inference-service` 加一个提示词模板文件，在代码里读取：

```python title="src/inference_service/prompt.py：读取包里的模板文件"
from importlib.resources import files

TEMPLATE = files("inference_service").joinpath("templates/chat.jinja").read_text()
```

开发机上一切正常，测试也通过。装 wheel 的机器上却启动失败：

```text title="同一份代码，在两种安装方式下导入"
开发机（editable 安装）   读到模板内容
干净环境（安装 wheel）    FileNotFoundError: No such file or directory:
                        '…/inference_service/templates/chat.jinja'
```

开发机用的是 **editable 安装**：`site-packages` 里只放一个指向 `src/` 的链接，读到的是源码目录里的文件。而 setuptools 默认只把 `.py`、`.pyi` 和 `py.typed`（69.0 起）打进 wheel，模板文件漏掉了。要在配置里写明：

```toml title="pyproject.toml：把模板打进 wheel"
[tool.setuptools.package-data]
inference_service = ["templates/*.jinja"]
```

这类问题在开发机上看不出来，所以 CI 里要加一步：**构建 wheel，装进一个新环境，导入一次**。

```bash title="在新环境里安装 wheel 并导入"
uv build --wheel
uv run --isolated --no-project --with dist/*.whl \
    python -c "import inference_service.main"
```

> [!NOTE] 把包发布给别人
> - **两种文件都上传**：没有合适 wheel 的平台还能用 sdist 编译。
> - **版本号按 PEP 440 写**：预发布版是 `1.0.0rc1`，不是 `1.0.0-rc.1`。
> - **PyPI 不允许重传同名文件**：删掉也不行，改了内容就要升版本号，所以先发到 TestPyPI 试一次。
> - **用 Trusted Publishing**：GitHub Actions 直接向 PyPI 证明身份，仓库里不用存密钥。

## 八、镜像：分层、体积与多阶段构建

wheel 不带解释器和系统库，容器镜像把它们和 `.venv` 放在一起。镜像内容固定后，每个节点拿到的都是同一份。

### 1. 依赖和代码分开装

Dockerfile 的每条指令生成一层。某一层的输入变了，**这一层和它后面的所有层都要重做**。改一行业务代码后，两种写法的差别是：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 330}}}%%
%% 图：改一行业务代码后，两种 Dockerfile 各有哪些层要重做（绿色复用，红色重做）
flowchart TB
    subgraph BAD["先拷全部代码，再装依赖"]
        direction TB
        B1["FROM python:3.12-slim"] --> B2["COPY . ."] --> B3["RUN uv sync<br/>重装全部依赖，包括 torch"]
    end
    subgraph GOOD["先装依赖，再拷代码"]
        direction TB
        G1["FROM python:3.12-slim"] --> G2["COPY pyproject.toml uv.lock"] --> G3["RUN uv sync --no-install-project<br/>依赖层，直接复用"] --> G4["COPY src/"] --> G5["RUN uv sync<br/>只装项目自己"]
    end
    classDef hit fill:#e6f4ea,stroke:#4d9a5c,color:#1b4d2a
    classDef miss fill:#fdecea,stroke:#c0392b,color:#7a1f16
    class B1,G1,G2,G3 hit
    class B2,B3,G4,G5 miss
```

右边把 `uv sync` 分成两次。第一次加 `--no-install-project`，只装依赖，这时还没有源码也能执行。第二次再装项目自己，只需要很短的时间：

```dockerfile title="Dockerfile 片段：先装依赖，再拷代码"
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY README.md ./
COPY src/ ./src/
RUN uv sync --frozen --no-dev --no-editable
```

`--no-editable` 把项目真正装进 `site-packages`，`.venv` 不再指向 `src/`。第 3 节只拷走 `.venv`，就靠它。

### 2. 体积花在哪里

按 `uv.lock` 里 Linux 的 49 个运行依赖计算：

![Linux 运行依赖的体积：torch、CUDA 库和 triton 占 99%](/img/in-post/python-engineering-and-production-delivery-sizes.svg)

triton 也是 torch 带进来的，它用来在运行时生成 GPU 代码。这三部分占了 99%，解压后 FastAPI 等 29 个包加起来只有 77 MB，业务代码只有几 KB。所以精简业务依赖作用不大，应该做的是：

- **让依赖层能复用**：上一节的分层，让这 6.6 GB 在改代码时不用重装，也不用重新推送。
- **不把模型权重放进镜像**：启动时从挂载的卷或对象存储读取。换模型不用重新构建，一个镜像也能服务几个模型。
- **写 `.dockerignore`**：不然 `COPY` 会把本机的 `.venv`、`.git` 和权重文件一起带进去。
- **自带 torch 的镜像不会更小**：NGC 的 26.12 镜像压缩后是 12.2 GB，里面还有很多用不到的工具。

```text title=".dockerignore"
.venv/
.git/
__pycache__/
.mypy_cache/
.ruff_cache/
*.safetensors
*.pt
models/
```

### 3. 运行镜像里只留 .venv

构建需要 uv、下载缓存和源码，运行时都用不到。**多阶段构建**用两个 `FROM`：第一个阶段负责安装，第二个阶段从它那里只拷走 `.venv`。

![多阶段构建：builder 里有 uv、缓存、源码和 .venv，runtime 只拷走 .venv](/img/in-post/python-engineering-and-production-delivery-multi-stage.svg)

容器已经隔离了，仍然要用 `.venv`，就是为了这一步：全部依赖都在一个目录里，拷起来不会漏。

第三章说过，`.venv` 不能单独搬家，所以两个阶段有两处必须一致：

- **基础镜像相同**：`pyvenv.cfg` 里的 `home` 指向的解释器要在。
- **路径相同**：`.venv/bin/` 下的脚本里写着绝对路径，都用 `/app/.venv`。

> [!NOTE] 要在镜像里编译 CUDA 扩展时
> `nvidia/cuda` 镜像有几种：`devel` 带 `nvcc` 和头文件，`runtime` 只有运行库，小几个 GB。用 `devel` 做构建阶段，用 `runtime` 做运行阶段，两边的 CUDA 版本和系统版本保持一致。

### 4. 启动几个 worker

启动命令写 `--workers 1`。每个 worker 是一个独立的进程，应用在启动时加载模型的话，开几个 worker 就有几份权重：一个 14 GB 的模型开 4 个 worker，要 56 GB 显存。

worker 数怎么定、两种健康检查怎么写、收到停机信号后怎么退出，见[《并发、异步与任务协作（下）》的「启动与关闭」一章](/python-concurrency-combining-models-into-an-inference-service.html#七启动与关闭多进程-worker-与-lifespan)。

## 九、完整骨架

把前面各章加过的内容放到一起。`pyproject.toml`、锁文件、测试和检查都实际运行过；Dockerfile 和 CI 没有实际构建，用之前先在自己的环境里跑一遍。

### 1. 目录

```text title="inference-service 的目录"
inference-service/
├── pyproject.toml              # 声明与工具配置（第二、五、六章）
├── uv.lock                     # 锁，提交进 git（第四章）
├── .pre-commit-config.yaml     # 提交前检查（第六章）
├── .dockerignore               # 第八章
├── Dockerfile                  # 第八章
├── README.md
├── .github/workflows/ci.yml
├── src/
│   └── inference_service/
│       ├── __init__.py
│       ├── py.typed            # 带有类型注解的标记（第七章）
│       ├── cli.py              # inference-server 命令（第二章）
│       ├── main.py             # FastAPI 应用
│       ├── prompt.py
│       └── templates/
│           └── chat.jinja      # 要写进 package-data（第七章）
└── tests/
    └── test_api.py
```

### 2. pyproject.toml

```toml title="pyproject.toml：完整内容"
[project]
name = "inference-service"
version = "0.1.0"
description = "Model inference service"
readme = "README.md"
requires-python = ">=3.12,<3.13"
license = "Apache-2.0"
dependencies = [
    "fastapi>=0.170",
    "pydantic>=2.14",
    "pydantic-settings>=2.10",
    "torch==2.14.0",
    "uvicorn[standard]>=0.35",
]

[project.optional-dependencies]
s3 = ["boto3>=1.40"]

[project.scripts]
inference-server = "inference_service.cli:main"

[dependency-groups]
dev = [
    "httpx>=0.28",
    "mypy>=2.5",
    "pre-commit>=4.7",
    "pytest>=9.2",
    "pytest-asyncio>=1.5",
    "ruff>=0.17",
]

[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["src"]

[tool.setuptools.package-data]
inference_service = ["templates/*.jinja"]

# ---- 支持的平台，以及 torch 从哪里来 ----
[tool.uv]
environments = [
    "sys_platform == 'linux' and platform_machine == 'x86_64'",
    "sys_platform == 'darwin' and platform_machine == 'arm64'",
]

[[tool.uv.index]]
name = "pytorch-cu126"
url = "https://download.pytorch.org/whl/cu126"
explicit = true

[tool.uv.sources]
torch = [
    { index = "pytorch-cu126", marker = "sys_platform == 'linux'" },
]

# ---- 检查 ----
[tool.ruff]
line-length = 100
src = ["src", "tests"]

[tool.ruff.lint]
select = ["E", "W", "F", "I", "UP", "B", "SIM", "ASYNC", "RUF", "PGH"]
ignore = ["E501"]

[tool.ruff.lint.per-file-ignores]
"__init__.py" = ["F401"]

[tool.mypy]
strict = true
warn_unreachable = true

[tool.pytest.ini_options]
testpaths = ["tests"]
asyncio_mode = "auto"
addopts = "-q --strict-markers"
markers = ["gpu: requires a GPU"]
```

### 3. Dockerfile

```dockerfile title="Dockerfile：多阶段构建（未实际构建）"
# syntax=docker/dockerfile:1

# ---------- 构建阶段 ----------
FROM python:3.12-slim AS builder
WORKDIR /app
RUN pip install --no-cache-dir uv==0.14.0
# never：只用镜像里的 Python，版本不符就报错
# copy：缓存和 .venv 不在同一个文件系统，不能用硬链接
ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy

# 依赖层：声明和锁不变就复用
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# 代码层
COPY README.md ./
COPY src/ ./src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable
RUN /app/.venv/bin/python -c "import torch, inference_service.main"

# ---------- 运行阶段 ----------
FROM python:3.12-slim AS runtime
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "inference_service.main:app", \
     "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
```

- **`--mount=type=cache`**：uv 的下载缓存留在构建机上，不进镜像。锁变了，也只下载变了的包。
- **`ENV PATH`**：让 `uvicorn` 直接指向 `.venv/bin/uvicorn`，作用等于激活。
- **`PYTHONUNBUFFERED=1`**：日志立刻输出，不会在进程崩溃时丢掉最后几行。
- **`USER appuser`**：不用 root 运行服务。
- **两个 `FROM` 在生产中都要加上 `@sha256:<digest>`**：`3.12-slim` 这个 tag 指向的镜像会更新。

### 4. CI

```yaml title=".github/workflows/ci.yml（未实际运行）"
name: CI
on: [push, pull_request]

jobs:
  check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7.0.1
      - uses: astral-sh/setup-uv@v10.4.2
        with:
          version: "0.14.0"

      - run: uv sync --locked                # 锁过期就失败（第四章）
      - run: uv run --no-sync ruff check .
      - run: uv run --no-sync ruff format --check .
      - run: uv run --no-sync mypy src/
      - run: uv run --no-sync pytest -m "not gpu"

      # 在干净环境里装一次 wheel（第七章）
      - run: uv build --wheel
      - run: |
          uv run --isolated --no-project --with dist/*.whl \
            python -c "import inference_service.main"
```

没有 GPU 的机器也能安装和导入 cu126 的 torch，只是 `torch.cuda.is_available()` 是 `False`，所以这里只跑没有 `gpu` 标记的测试。**CI 通过不能说明 GPU 能用**。发布前还要在目标节点上启动镜像，跑一次最小的推理，核对第五章说的驱动版本。

## 十、本文小结

- **版本会变**：范围每次解析的结果可能不同，变的常常是没有写进声明的传递依赖。锁文件记下全部版本和哈希。
- **锁不随 wheel 走**：wheel 里只有版本范围，所以服务用镜像交付。
- **torch 除了版本还有构建**：用 `explicit` 的索引指定 cu126，再核对宿主机的驱动。
- **检查要自己加**：Ruff 看写法，mypy 看类型，两个都放进 CI。
- **开发机上能跑不算数**：editable 安装读的是源码目录，wheel 漏了文件也发现不了。
- **镜像的体积来自 torch 和它带来的库**：依赖单独一层，运行镜像只留 `.venv`。

**落地顺序**：

1. 写 `pyproject.toml`，用 `uv lock` 生成锁，一起提交。
2. CI 里用 `uv sync --locked` 安装，再跑 Ruff、mypy、pytest。
3. 写清楚 torch 从哪个索引来，在目标节点上核对驱动。
4. CI 里构建 wheel，在新环境里安装并导入一次。
5. 写多阶段 Dockerfile，先装依赖后拷代码，基础镜像用 digest 固定。

## 十一、自测

1. 直接依赖全部写成 `==`，重新构建时环境还会变吗？

   <details markdown="1"><summary>答案</summary>

   会。传递依赖没有写死，例如只写死 `fastapi==0.115.6`，Pydantic 仍会从 2.10.5 变成 2.14.4。要用锁文件记下每一个包。

   </details>

2. `uv sync --locked` 和 `uv sync --frozen` 遇到过期的锁，各会怎样？

   <details markdown="1"><summary>答案</summary>

   `--locked` 报错退出，什么都不装。`--frozen` 不检查，照旧锁安装，并且成功退出。所以 CI 用前者，已经在 CI 里查过之后才能用后者。

   </details>

3. 一台机器的驱动是 550，`pip install torch` 装完后 GPU 用不了。为什么？怎么改？

   <details markdown="1"><summary>答案</summary>

   PyPI 上的默认构建用 CUDA 13，要求驱动不低于 580。升级驱动，或者从 PyTorch 的 cu126 索引装 `+cu126` 的构建，它只要求 525。

   </details>

4. 测试全部通过，把 wheel 装到另一台机器上却报 `FileNotFoundError`。怎样在合并之前发现？

   <details markdown="1"><summary>答案</summary>

   开发机是 editable 安装，读的是源码目录，看不出 wheel 漏了数据文件。在 CI 里构建 wheel，装进一个新环境再导入一次。修复方法是把文件写进 `package-data`。

   </details>

5. 只改了一行业务代码，重新构建镜像时却重装了 torch。Dockerfile 哪里写错了？

   <details markdown="1"><summary>答案</summary>

   在安装依赖之前就拷了全部源码，源码一变，后面的依赖层跟着重做。先只拷 `pyproject.toml` 和 `uv.lock`，用 `uv sync --no-install-project` 装依赖，再拷源码。

   </details>

[^q0]: 声明里写的是范围，每次构建都会按当天的索引重新解析。同一行 `fastapi>=0.115`，解析出的 Pydantic 可以是 2.10.5，也可以是 2.14.4；只写死 FastAPI 也拦不住它的传递依赖（[第四章](#四锁定uvlock)）。

[^q1]: 用 `uv.lock` 记下全部版本和哈希，CI 用 `--locked` 检查（[第四章](#四锁定uvlock)）；写明 torch 的构建从哪里来，并核对驱动（[第五章](#五torch-与-cuda)）；检查通过后构建 wheel，在干净环境里装一次（[第七章](#七打包wheel)）；最后按锁装进镜像，每台机器运行同一个镜像（[第八章](#八镜像分层体积与多阶段构建)）。
