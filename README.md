# teeup

> **Open, cloud-neutral zero-trust launcher, proxy & protocol for ephemeral confidential LLM inference — hardware-attested, end-to-end encrypted, drop-in OpenAI compatible.**
>
> **teeup** 是一个开源、算力中立的零信任私有大模型一键启动器、透明代理与协议：通过 **CPU TEE + GPU CC 双重硬件远程证明**、**启动期模型权重实测哈希校验** 与 **应用层端到端加密（HPKE RFC 9180 + 流式分帧 AES-256-GCM）**，一条命令在任意机密云拉起专属大模型并在本机挂出标准 OpenAI 接口，空闲自动销毁省钱，云厂商、宿主机与中间网关全程对内容完全不可见。

## 核心特性

- **一条命令一键拉起 + 空闲自动销毁（`teeup up`）**：支持 `local`、`docker`、`phala`（`dstack` TDX + H100/H200）实时拉起与验签挂接，以及 `gcp` / `azure`（当前支持 `--dry-run` 加固模板预览，原生 Linux TSM TDX 与 AMD SEV-SNP 采集器接入前默认 fail-closed 拦截防误烧钱）；支持 `--idle-timeout 15m`（基于单调时钟与在途请求计数，空闲超时或 `Ctrl-C`/`SIGTERM` 自动销毁远端实例）。
- **零改造接入（Drop-in OpenAI Compatible）**：本机暴露标准 `http://127.0.0.1:8080/v1`，Cursor、Open WebUI、Agent 框架及任意 OpenAI SDK 无需改代码即可获得硬件级零信任隐私推理。
- **强制自动验签，默认 Fail-Closed**：发任何 Prompt 前，本地自动验证 **Intel TDX DCAP 根证书链 + 完整 `MRTD`/`RTMR0~2` 固件内核锚定 + `RTMR3` SHA-384 事件日志重放** 与 **NVIDIA Confidential Computing NRAS Claims v3.0 `ES384` JWKS 签名 + `submods` 摘要绑定**，生产模式默认拒绝空测量白名单（需显式锁定 `--expected-measurement` 或手动传 `--insecure-allow-any-measurement`）。
- **模型权重启动期实测校验**：支持对只读挂载的模型目录（多片 `.safetensors` / `.gguf`）流式计算确定性 SHA-256（或直接读取内核 `dm-verity` 根哈希），实测摘要直接绑入硬件 Quote，与预期不符则启动即熔断，彻底杜绝宿主机偷偷掉包权重。
- **应用层端到端加密，穿透一切网关**：HPKE + 零 RTT 派生流式 AEAD，私钥仅存于远端 Enclave 加密内存中（重启即焚，无需信任 KMS 或边缘网关），支持固定粒度分块 Padding 防长度侧信道与认证 `EndOfStream` 防静默截断。

## 架构概览

```text
[任意 OpenAI 客户端: Cursor / SDK / UI]
          │ 标准 HTTP (仅本机 127.0.0.1:8080)
          ▼
   [teeup / teeup-proxy] ── 1. 自动验签 CPU TDX + NVIDIA NRAS + 实测模型权重哈希
          │                 ── Idle Watchdog: 连续空闲超时自动调用 CloudProvider::down()
          │ 2. POST /v1/encrypted (HPKE 加密请求 + 流式分帧 AES-256-GCM + Padding)
          │    (可穿透 Nginx / Cloudflare / dstack-gateway 等任意中间代理)
          ▼
   [teeup-gateway]  (运行在 CVM 内：启动期实测权重哈希、内存生成临时私钥、零日志)
          │ 内部回环 / 私有网络
          ▼
   [vLLM / SGLang]  (禁用跨用户 Prefix Cache、禁用请求日志、不对外暴露端口)
```

## Workspace 模块

- `crates/teeup-cli` (`teeup`)：主 CLI，实现 `up` / `down` / `ps` / `status` / `digest`、会话持久化（`~/.teeup/sessions`）、`CloudProvider` 插件（`local` / `docker` / `phala` / `gcp` / `azure`）与 Idle Watchdog 自动销毁。
- `crates/protocol` (`teeup-protocol`)：HPKE 请求封装、零 RTT 导出流式密钥、AES-256-GCM 防重排/防截断分帧、固定粒度 Padding、`report_data` / `gpu_nonce` 绑定、以及流式模型权重哈希与 `dm-verity` 根哈希读取（协议版本 `teeup-v1`）。
- `crates/verifier` (`teeup-verifier`)：生产级可插拔零信任验签器（`dcap-qvl` Intel TDX DCAP + `RTMR3` SHA-384 事件日志重放 + 纯 Rust `p384` NVIDIA NRAS `ES384` JWKS 验签）。
- `crates/enclave-gateway` (`teeup-gateway`)：远端机密网关，支持启动期实测权重哈希强制校验、`DstackAttestationProvider`（`/var/run/dstack.sock`）、`NvattestCollector`（NVIDIA C++ `nvattest` + NRAS `/v4/attest/gpu`）及自定义采集脚本。
- `crates/local-proxy` (`teeup-proxy`)：本地透明 OpenAI 兼容代理（`127.0.0.1:8080/v1`），内置活跃度与在途请求计数供 Idle Watchdog 监控。

## 安装 CLI

```bash
# 从源码一键安装 `teeup` 到 ~/.cargo/bin
cargo install --path crates/teeup-cli

# 验证安装
teeup --version
teeup --help
```

## 30 秒快速体验（无需 GPU）

### 1. 一键本地拉起（含完整 HPKE 加密 + 模拟验签 + 空闲自动回收）

```bash
teeup up \
  --cloud local \
  --model Qwen/Qwen3-32B \
  --idle-timeout 15m
```

如果本地有 Ollama（`11434`）或 vLLM（`8000`），加上 `--local-upstream http://127.0.0.1:11434` 即可直接代理真模型。

### 2. 像调用普通 OpenAI API 一样调用（支持流式 SSE）

```bash
# 查看已锁定的远端 Enclave 验签状态与空闲时间
curl http://127.0.0.1:8080/_teeup/status

# 发送流式对话请求
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-32B",
    "stream": true,
    "messages": [{"role": "user", "content": "这是一段绝密内容"}]
  }'
```

### 3. 计算并锁定模型权重哈希（防云端掉包）

```bash
# 计算本地模型目录或 GGUF 文件的确定性摘要（流式计算，不占内存）
teeup digest /path/to/Qwen3-32B
# 输出例如: sha256:9f86d081...

# 拉起时锁定该权重摘要（与挂载权重不符则远端启动即熔断 + 客户端验签熔断）
teeup up \
  --cloud local \
  --model Qwen/Qwen3-32B \
  --model-dir /path/to/Qwen3-32B \
  --expected-model-digest sha256:9f86d081...
```

### 4. 一键拉起远端机密云（支持 `--dry-run` 先预览配置）

```bash
# Phala Cloud (dstack Intel TDX + NVIDIA H100/H200 CC)
# 生产模式必须锁定 --expected-measurement（首次 bootstrap 可传 --insecure-allow-any-measurement 查看测量值）；
# 如需锁定 --expected-model-digest，必须同时通过 --model-dir 挂载共享只读权重目录。
export PHALA_CLOUD_API_KEY="your-key"
teeup up \
  --cloud phala \
  --model Qwen/Qwen3-32B \
  --model-dir /path/to/Qwen3-32B \
  --expected-model-digest sha256:<official-digest> \
  --expected-measurement <tdx-canonical-measurement> \
  --idle-timeout 15m \
  --dry-run

# GCP Confidential VM (a3-highgpu-1g: Intel TDX + H100 CC)
teeup up \
  --cloud gcp --region us-central1-a \
  --model Qwen/Qwen3-32B --idle-timeout 15m --dry-run

# Azure Confidential VM (Standard_NCC40ads_H100_v5: AMD SEV-SNP + H100 CC)
teeup up \
  --cloud azure --region teeup-rg \
  --model Qwen/Qwen3-32B --idle-timeout 15m --dry-run

# 查看与手动清理会话
teeup ps
teeup down --all
```

## 运行全部测试

```bash
cargo test --workspace
```
