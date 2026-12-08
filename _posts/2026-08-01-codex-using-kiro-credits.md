---
layout: post
title: 如何让 Codex 使用你的 Kiro 额度
tags: [ai, codex, kiro, tools]
---

> 听朋友说 Codex + GPT 模型有神秘加成，但手头只有 Kiro 订阅，好在 Kiro 订阅里本身就带了 GPT 模型——这种情况下怎么才能直接用上 Codex 的体验？以下是我亲测跑通的完整方案。（注：本文使用 DeepSeek 润色语言。）

## 前提准备

- **WSL 或其他 Linux 发行版**（本文以 Linux 环境为例）
- **有效的 Kiro 订阅**（个人账号或 AWS SSO 登录均可）
- [kiro-gateway](https://github.com/jwadow/kiro-gateway) —— 将 Kiro 订阅包装为本地 OpenAI 兼容 API 网关
- [cc-switch-cli](https://github.com/SaladDay/cc-switch-cli) —— 将 Codex 发出的 Responses API 请求转换为 Chat Completions API 格式
- **Codex CLI**（终端 AI 助手，安装步骤略）

---

## 第一步：安装并登录 Kiro CLI

Kiro 提供 CLI 和 IDE 两种使用方式，这里选用 CLI：

1. 根据官方文档下载并安装 `kiro-cli`。
2. 在终端执行登录命令，完成账号认证（支持个人账号与 AWS SSO 登录）。

登录成功后，Kiro 会在本地生成认证凭据缓存文件，供后续本地网关读取。

---

## 第二步：部署 kiro-gateway 本地 API 网关

`kiro-gateway` 会把你的 Kiro 订阅暴露为一个 **OpenAI 兼容的 Chat Completions API**，但 Codex 默认使用的是 Responses API，无法直接对接，因此后面还需要通过 `cc-switch-cli` 做一层协议转换。

### 2.1 克隆项目并安装依赖

```bash
git clone https://github.com/Jwadow/kiro-gateway.git
cd kiro-gateway
pip install -r requirements.txt
```

### 2.2 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env` 文件，修改以下两项：

```ini
# 替换为你的 Kiro SSO 缓存文件路径（通常在 ~/.aws/sso/cache/ 下）
KIRO_CREDS_FILE="~/.aws/sso/cache/你的实际缓存文件.json"

# 为本地代理设置一个访问密码（可自定义）
PROXY_API_KEY="my-super-secret-password-123"
```

> 提示：如果使用 AWS SSO 登录，`PROFILE_ARN` 通常无需填写，网关会自动处理。

### 2.3 启动网关

```bash
python main.py
```

默认会监听 `localhost:8000`，此时你就拥有了一个本地 OpenAI 兼容的 API 端点：`http://localhost:8000/v1`。

---

## 第三步：用 cc-switch-cli 搭起 Codex 与网关的桥梁

`cc-switch-cli` 是一个终端代理与配置工具，可以拦截 Codex 发出的 Responses API 请求，实时转换为 Chat Completions API 格式后再转发给 `kiro-gateway`。

### 3.1 启动 cc-switch-cli

安装完成后在终端运行：

```bash
cc-switch-cli
```

启动后将进入一个 TUI（终端用户界面）配置环境。

### 3.2 配置 Provider

在 `cc-switch-cli` 界面中：

1. 按下 `]` 键切换到 **Codex 配置页面**。
2. 添加一个新的 Provider，填入以下配置：
   - **Base URL**：`http://localhost:8000/v1`（若修改了 `kiro-gateway` 端口，请保持一致）
   - **API Key**：`my-super-secret-password-123`（即上一步 `.env` 中设置的 `PROXY_API_KEY`）
   - **Upstream Format**：选择 `chat completions`

配置界面效果可参考下图：

<figure>
  <img src="/assets/img/posts/codex-using-kiro-credits-fig1.png" alt="cc-switch-cli 添加 Provider 配置示例" loading="lazy">
  <figcaption>图 1：在 cc-switch-cli 中添加 Provider 配置示例</figcaption>
</figure>

### 3.3 模型映射与快捷配置

- **Model Mapping**：如果 Kiro 订阅本身包含对应 GPT 模型，无需手动修改映射；如果想在 Codex 中调用其他模型（如 Claude），可以在此编辑模型映射关系。
- **Quick Config Menu**：按提示打开快捷配置菜单，勾选两个选项（启用本地代理与转发 API Key）。
- 按 `Esc` 退出快捷菜单，然后按 `Ctrl + S` 保存配置。

### 3.4 启动本地代理

1. 在 `cc-switch-cli` 中进入 **Settings** 页面，开启 **Local Proxy**。
2. 按下 `Shift + /` 打开帮助菜单，按 `T` 键启动本地代理。

代理启动后，`cc-switch-cli` 就会接管 Codex 请求并自动完成 `Responses -> Chat Completions` 的协议转换。

---

## 第四步：启动 Codex

现在整条调用链路已经打通：

```text
Codex 发送 Responses API 请求
        │
        ▼
cc-switch-cli 本地代理接收并转换为 Chat Completions API 格式
        │
        ▼
kiro-gateway 接收 Chat Completions 请求并转发至 Kiro 服务
        │
        ▼
使用 Kiro 额度畅享 Codex 体验
```

确保 `kiro-gateway`、`cc-switch-cli` 本地代理以及 `codex` 处于可用状态，即可在 Codex 中正常对话与编码，所有模型消耗都会走你的 Kiro 额度。
