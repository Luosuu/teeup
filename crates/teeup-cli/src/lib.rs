pub mod duration;
pub mod provider;
pub mod state;
pub mod watchdog;

use std::sync::Arc;

use anyhow::{Result, bail};

use crate::provider::{
    CloudProvider, azure::AzureProvider, docker::DockerProvider, gcp::GcpProvider,
    local::LocalProvider, phala::PhalaProvider,
};

pub fn build_provider(cloud: &str) -> Result<Arc<dyn CloudProvider>> {
    match cloud.to_ascii_lowercase().as_str() {
        "local" => Ok(Arc::new(LocalProvider::new())),
        "docker" => Ok(Arc::new(DockerProvider)),
        "phala" | "dstack" => Ok(Arc::new(PhalaProvider)),
        "gcp" => Ok(Arc::new(GcpProvider)),
        "azure" => Ok(Arc::new(AzureProvider)),
        other => bail!("unsupported cloud provider '{other}' (expected: local, docker, phala, gcp, azure)"),
    }
}
