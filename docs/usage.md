# Using teeup

[Quickstart](../README.md#quickstart) · [Cloud deployment](deployment.md) · [Security](security.md)

## Connect a local model

Start Ollama and make sure your model appears in its OpenAI-compatible model list. Use the exact ID returned by the server.

```bash
curl http://127.0.0.1:11434/v1/models
teeup up --cloud local --name chat --model qwen2.5:7b \
  --local-upstream http://127.0.0.1:11434
```

For an existing vLLM server, use its base URL, typically `http://127.0.0.1:8000`. Omit the trailing `/v1` from `--local-upstream`. To have teeup start vLLM with Docker instead, see [mounted model weights](security.md#verify-model-weights).

Local and Docker sessions use mock attestation. Running with `--cloud local` and no upstream starts the built-in echo server.

## Use an OpenAI client

Point your client at `http://127.0.0.1:8080/v1`. The example below uses the local Ollama session above. For the [echo demo](../README.md#quickstart), set `model="demo"`.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="not-needed")
stream = client.chat.completions.create(
    model="qwen2.5:7b",
    messages=[{"role": "user", "content": "What causes a solar eclipse?"}],
    stream=True,
)
for chunk in stream:
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="", flush=True)
```

For streaming with curl, use `-N` and set `"stream": true` in the request body.

## CLI reference

| Command | What it does |
| --- | --- |
| `teeup up --name chat` | Starts a foreground session. Add `--cloud` to select a provider. |
| `teeup ps` | Lists sessions tracked under `~/.teeup/sessions`. |
| `teeup status chat` | Queries the provider and checks the local proxy when attached. |
| `teeup down chat` | Stops the session and removes its record after cleanup. |
| `teeup down --all` | Requests teardown for every tracked session. |
| `teeup digest PATH` | Computes a model digest. Add `--dm-verity` to normalize a root hash file. |

Run `teeup up --help` for the full list of launch options. If you have exactly one session, you can omit its name from `status` and `down`.

## Check readiness

```bash
curl http://127.0.0.1:8080/_teeup/status
```

- `READY` means the gateway passed the configured checks and encrypted `GET /v1/models` listed the requested model. Send a chat request to test generation.
- `/_teeup/status` checks model availability without resetting the idle timer. HTTP 503 means the proxy lacks a verified gateway or cannot find the model. Check the upstream URL, model ID and whether discovery requires credentials.
- `/healthz` on either the proxy or gateway reports process liveness only.

| Setting | Default | When to change it |
| --- | --- | --- |
| `--ready-timeout-secs` | 180 seconds locally and on Docker, 600 in the cloud | Allow more time for gateway startup, verification and model loading. |
| `--idle-timeout` | `15m` | Change the idle period after the last request finishes. Set `0` to disable automatic shutdown. |
| `TEEUP_READ_TIMEOUT_SECS` | 300 | Increase the maximum wait between network reads for long, silent generations. Active streams can run longer. |

## Session recovery

**To stop a foreground session**, press Ctrl-C or run `teeup down NAME` in a second terminal with the same home directory. The second terminal waits up to 60 seconds for confirmation. During startup, Ctrl-C and SIGTERM let an in-progress create command finish so the launcher can identify and remove the resource.

**If shutdown fails or the launcher exits unexpectedly**, check for ongoing billing.

1. Run `teeup ps` and `teeup status NAME`. A local record alone cannot establish that a VM is running.
2. Check the original provider console for the instance. On GCP, confirm the project, zone and numeric VM ID.
3. Retry `teeup down NAME`. If cleanup fails again, use the provider console to confirm the resource identity and remove it. Verify that billing has stopped before discarding recovery information.

A failed deletion keeps the record for retry. `down --all` reports damaged records and still processes readable ones. GCP uses a unique label to identify a pending VM if the create response was lost. Older GCP records without a project require manual reconciliation. Stop older local sessions in their original terminal.

**Detached sessions** skip the local proxy, verification and idle watchdog. A crash or SIGKILL also stops the watchdog. Consider a [GCP lifetime limit](deployment.md#gcp) if you need shutdown independent of your laptop.
