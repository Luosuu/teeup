use std::{collections::BTreeMap, sync::Arc};

use axum::{
    Json, Router,
    body::Body,
    extract::{Request, State},
    http::{HeaderName, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::{any, get, post},
};
use base64::{Engine, engine::general_purpose::STANDARD as B64};
use serde_json::json;
use teeup_protocol::{framing::InnerHttpRequest, is_hop_by_hop_header};

use crate::client::AttestedClient;

pub fn build_router(client: Arc<AttestedClient>) -> Router {
    Router::new()
        .route("/healthz", get(healthz))
        .route("/_teeup/status", get(teeup_status))
        .route("/_teeup/reverify", post(teeup_reverify))
        .route("/v1/{*path}", any(proxy_openai))
        .route("/v1", any(proxy_openai))
        .with_state(client)
}

async fn healthz() -> impl IntoResponse {
    Json(json!({ "status": "ok" }))
}

async fn teeup_status(State(client): State<Arc<AttestedClient>>) -> impl IntoResponse {
    let ready = match client.current_enclave().await {
        Some(enclave) => matches!(
            tokio::time::timeout(
                std::time::Duration::from_secs(2),
                client.probe_model(&enclave.model_id)
            )
            .await,
            Ok(Ok(()))
        ),
        None => false,
    };
    let idle_seconds = client.idle_seconds();
    let in_flight = client.in_flight_requests();
    match client.current_enclave().await {
        Some(enclave) => (
            if ready {
                StatusCode::OK
            } else {
                StatusCode::SERVICE_UNAVAILABLE
            },
            Json(json!({
                "ready": ready,
                "verified": true,
                "idle_seconds": idle_seconds,
                "in_flight_requests": in_flight,
                "enclave": enclave
            })),
        ),
        None => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "verified": false,
                "ready": false,
                "idle_seconds": idle_seconds,
                "in_flight_requests": in_flight,
                "error": "no verified enclave pinned"
            })),
        ),
    }
}

async fn teeup_reverify(State(client): State<Arc<AttestedClient>>) -> impl IntoResponse {
    match client.verify_and_pin().await {
        Ok(enclave) => (
            StatusCode::OK,
            Json(json!({
                "verified": true,
                "enclave": enclave
            })),
        ),
        Err(err) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({
                "verified": false,
                "error": err.to_string()
            })),
        ),
    }
}

async fn proxy_openai(State(client): State<Arc<AttestedClient>>, req: Request) -> Response {
    let method = req.method().as_str().to_string();
    let path_and_query = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str().to_string())
        .unwrap_or_else(|| "/v1".to_string());

    let mut headers = BTreeMap::new();
    for (k, v) in req.headers() {
        let lower = k.as_str().to_ascii_lowercase();
        if is_hop_by_hop_header(&lower) || lower == "host" || lower == "content-length" {
            continue;
        }
        if let Ok(val) = v.to_str() {
            headers.insert(lower, val.to_string());
        }
    }

    // Cap single request body at 32 MiB.
    let body_bytes = match axum::body::to_bytes(req.into_body(), 32 * 1024 * 1024).await {
        Ok(b) => b,
        Err(err) => {
            return (
                StatusCode::PAYLOAD_TOO_LARGE,
                Json(json!({ "error": format!("failed to read request body: {err}") })),
            )
                .into_response();
        }
    };

    let inner_req = InnerHttpRequest {
        method,
        path_and_query,
        headers,
        body_b64: B64.encode(&body_bytes),
        padding_block: client.padding_block(),
    };

    match client.forward_encrypted(&inner_req).await {
        Ok((head, stream)) => {
            let status =
                StatusCode::from_u16(head.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
            let mut resp = Response::new(Body::from_stream(stream));
            *resp.status_mut() = status;
            for (k, v) in head.headers {
                if let (Ok(name), Ok(val)) = (
                    HeaderName::from_bytes(k.as_bytes()),
                    HeaderValue::from_str(&v),
                ) {
                    resp.headers_mut().insert(name, val);
                }
            }
            resp
        }
        Err(err) => {
            tracing::error!(error = %err, "failed to forward encrypted inference request");
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({
                    "error": {
                        "message": err.to_string(),
                        "type": "teeup_error"
                    }
                })),
            )
                .into_response()
        }
    }
}
