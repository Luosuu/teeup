use std::{sync::Arc, time::Duration};

use teeup_proxy::client::AttestedClient;

/// Waits until `AttestedClient::idle_seconds()` reaches `idle_timeout_secs`
/// (never triggering while any streaming request is in flight).
/// If `idle_timeout_secs == 0`, pends forever.
pub async fn wait_for_idle(
    client: Arc<AttestedClient>,
    idle_timeout_secs: u64,
    poll_interval: Duration,
) {
    if idle_timeout_secs == 0 {
        std::future::pending::<()>().await;
        return;
    }

    loop {
        if client.idle_seconds() >= idle_timeout_secs {
            return;
        }
        tokio::time::sleep(poll_interval).await;
    }
}
