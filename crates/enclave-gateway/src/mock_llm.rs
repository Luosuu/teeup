use std::convert::Infallible;
use std::time::Duration;

use axum::{
    Json, Router,
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{get, post},
};
use serde_json::{Value, json};
use tokio_stream::wrappers::ReceiverStream;

/// Lightweight OpenAI-compatible mock LLM backend for local end-to-end testing without a GPU.
/// Supports `/v1/models` and `/v1/chat/completions` (both streaming SSE and non-streaming JSON).
pub fn mock_llm_router(model_id: String) -> Router {
    let model_for_list = model_id.clone();
    Router::new()
        .route(
            "/v1/models",
            get(move || {
                let m = model_for_list.clone();
                async move {
                    Json(json!({
                        "object": "list",
                        "data": [{ "id": m, "object": "model", "owned_by": "private-enclave" }]
                    }))
                }
            }),
        )
        .route(
            "/v1/chat/completions",
            post(move |Json(req): Json<Value>| {
                let default_model = model_id.clone();
                async move { handle_chat_completions(req, default_model).await }
            }),
        )
}

async fn handle_chat_completions(req: Value, default_model: String) -> Response {
    let model = req
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or(&default_model)
        .to_string();
    let stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);

    let last_user_msg = req
        .get("messages")
        .and_then(|v| v.as_array())
        .and_then(|arr| arr.last())
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .unwrap_or("(empty)")
        .to_string();

    let reply_text = format!(
        "[Private Enclave Echo] Securely processed prompt ({} chars): {}",
        last_user_msg.chars().count(),
        last_user_msg
    );

    if !stream {
        return Json(json!({
            "id": "chatcmpl-priv-mock-1",
            "object": "chat.completion",
            "model": model,
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": reply_text },
                "finish_reason": "stop"
            }]
        }))
        .into_response();
    }

    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(16);
    tokio::spawn(async move {
        let tokens: Vec<String> = reply_text
            .split_inclusive(' ')
            .map(|s| s.to_string())
            .collect();

        for tok in tokens {
            let chunk = json!({
                "id": "chatcmpl-priv-mock-stream",
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": { "content": tok },
                    "finish_reason": Value::Null
                }]
            });
            if tx
                .send(Ok(Event::default().data(chunk.to_string())))
                .await
                .is_err()
            {
                return;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }

        let stop_chunk = json!({
            "id": "chatcmpl-priv-mock-stream",
            "object": "chat.completion.chunk",
            "model": model,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": "stop"
            }]
        });
        let _ = tx
            .send(Ok(Event::default().data(stop_chunk.to_string())))
            .await;
        let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
    });

    Sse::new(ReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}
