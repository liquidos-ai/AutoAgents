//! AtlasCloud API client implementation for chat functionality.
//!
//! This module provides integration with the Atlas Cloud gateway through its
//! OpenAI-compatible API. Model ids use the `org/model` form, for example
//! `deepseek-ai/deepseek-v4-flash` or `moonshotai/kimi-k3`.

use crate::builder::LLMBuilder;
use crate::http::ensure_success;
use crate::{
    LLMProvider,
    builder::LLMBackend,
    chat::{StructuredOutputFormat, ToolChoice},
    completion::{CompletionProvider, CompletionRequest, CompletionResponse},
    embedding::EmbeddingProvider,
    error::LLMError,
    models::{ModelListRequest, ModelListResponse, ModelsProvider, StandardModelListResponse},
    providers::openai_compatible::{OpenAICompatibleProvider, OpenAIProviderConfig},
};
use async_trait::async_trait;
use std::sync::Arc;

/// AtlasCloud configuration for the generic provider
pub struct AtlasCloudConfig;

impl OpenAIProviderConfig for AtlasCloudConfig {
    const PROVIDER_NAME: &'static str = "Atlas Cloud";
    const DEFAULT_BASE_URL: &'static str = "https://api.atlascloud.ai/v1/";
    const DEFAULT_MODEL: &'static str = "deepseek-ai/deepseek-v4-flash";
    const SUPPORTS_REASONING_EFFORT: bool = true;
    const SUPPORTS_STRUCTURED_OUTPUT: bool = true;
    const SUPPORTS_PARALLEL_TOOL_CALLS: bool = false;
}

pub type AtlasCloud = OpenAICompatibleProvider<AtlasCloudConfig>;

impl AtlasCloud {
    /// Creates a new AtlasCloud client with the specified configuration.
    #[allow(clippy::too_many_arguments)]
    pub fn with_config(
        api_key: impl Into<String>,
        base_url: Option<String>,
        model: Option<String>,
        max_tokens: Option<u32>,
        temperature: Option<f32>,
        timeout_seconds: Option<u64>,
        top_p: Option<f32>,
        top_k: Option<u32>,
        tool_choice: Option<ToolChoice>,
        extra_body: Option<serde_json::Value>,
        _embedding_encoding_format: Option<String>,
        _embedding_dimensions: Option<u32>,
        reasoning_effort: Option<String>,
        parallel_tool_calls: Option<bool>,
        normalize_response: Option<bool>,
    ) -> Self {
        OpenAICompatibleProvider::<AtlasCloudConfig>::new(
            api_key,
            base_url,
            model,
            max_tokens,
            temperature,
            timeout_seconds,
            top_p,
            top_k,
            tool_choice,
            reasoning_effort,
            None, // voice - not supported by Atlas Cloud
            extra_body,
            parallel_tool_calls,
            normalize_response,
            None, // embedding_encoding_format - not supported by Atlas Cloud
            None, // embedding_dimensions - not supported by Atlas Cloud
        )
    }
}

impl LLMProvider for AtlasCloud {}

impl crate::HasConfig for AtlasCloud {
    type Config = crate::NoConfig;
}

#[async_trait]
impl CompletionProvider for AtlasCloud {
    async fn complete(
        &self,
        _req: &CompletionRequest,
        _json_schema: Option<StructuredOutputFormat>,
    ) -> Result<CompletionResponse, LLMError> {
        Err(LLMError::ProviderError(
            "Atlas Cloud completion not implemented, use chat instead".into(),
        ))
    }
}

#[async_trait]
impl EmbeddingProvider for AtlasCloud {
    async fn embed(&self, _text: Vec<String>) -> Result<Vec<Vec<f32>>, LLMError> {
        Err(LLMError::ProviderError(
            "Embedding not supported".to_string(),
        ))
    }
}

#[async_trait]
impl ModelsProvider for AtlasCloud {
    /// Lists models from `/v1/models`, which requires an API key.
    async fn list_models(
        &self,
        _request: Option<&ModelListRequest>,
    ) -> Result<Box<dyn ModelListResponse>, LLMError> {
        if self.api_key.is_empty() {
            return Err(LLMError::missing_api_key(
                "Missing Atlas Cloud API key".to_string(),
            ));
        }

        let url = self
            .base_url
            .join("models")
            .map_err(|e| LLMError::HttpError(e.to_string()))?;

        let resp = self
            .client
            .get(url)
            .bearer_auth(&self.api_key)
            .send()
            .await?;
        let resp = ensure_success(resp, "Atlas Cloud").await?;

        let result = StandardModelListResponse {
            inner: resp.json().await?,
            backend: LLMBackend::AtlasCloud,
        };
        Ok(Box::new(result))
    }
}

impl LLMBuilder<AtlasCloud> {
    pub fn build(self) -> Result<Arc<AtlasCloud>, LLMError> {
        let api_key = self.api_key.ok_or_else(|| {
            LLMError::invalid_request("No API key provided for Atlas Cloud".to_string())
        })?;

        let atlascloud = AtlasCloud::with_config(
            api_key,
            self.base_url,
            self.model,
            self.max_tokens,
            self.temperature,
            self.timeout_seconds,
            self.top_p,
            self.top_k,
            self.tool_choice,
            self.extra_body,
            self.embedding_encoding_format,
            self.embedding_dimensions,
            self.reasoning_effort,
            self.enable_parallel_tool_use,
            self.normalize_response,
        );

        Ok(Arc::new(atlascloud))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::LLMBuilder;
    use httpmock::prelude::*;

    fn test_provider(server: &MockServer, api_key: &str) -> AtlasCloud {
        AtlasCloud::with_config(
            api_key,
            Some(server.url("/v1")),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
    }

    #[test]
    fn test_atlascloud_builder_requires_api_key() {
        let result = LLMBuilder::<AtlasCloud>::new().build();
        assert!(result.is_err());
        let err = result.err().unwrap();
        assert!(
            err.to_string()
                .contains("No API key provided for Atlas Cloud")
        );
    }

    #[test]
    fn test_atlascloud_builder_defaults() {
        let provider = LLMBuilder::<AtlasCloud>::new()
            .api_key("test-key")
            .build()
            .unwrap();
        assert_eq!(provider.api_key, "test-key");
        assert_eq!(provider.model, AtlasCloudConfig::DEFAULT_MODEL);
        assert_eq!(
            provider.base_url.as_str(),
            AtlasCloudConfig::DEFAULT_BASE_URL
        );
    }

    #[test]
    fn test_atlascloud_builder_custom_base_url_and_model() {
        let provider = LLMBuilder::<AtlasCloud>::new()
            .api_key("test-key")
            .base_url("https://example.com/v1")
            .model("moonshotai/kimi-k3")
            .build()
            .unwrap();
        assert_eq!(provider.base_url.as_str(), "https://example.com/v1/");
        assert_eq!(provider.model, "moonshotai/kimi-k3");
    }

    #[tokio::test]
    async fn test_atlascloud_list_models() {
        let server = MockServer::start();
        let models = server.mock(|when, then| {
            when.method(GET)
                .path("/v1/models")
                .header("authorization", "Bearer test-key");
            then.status(200).json_body(serde_json::json!({
                "object": "list",
                "data": [{"id": "deepseek-ai/deepseek-v4-flash", "created": 1700000000}]
            }));
        });

        let provider = test_provider(&server, "test-key");
        let response = provider.list_models(None).await.unwrap();

        models.assert();
        assert_eq!(
            response.get_models(),
            vec!["deepseek-ai/deepseek-v4-flash".to_string()]
        );
        assert_eq!(response.get_backend(), "atlascloud");
    }

    #[tokio::test]
    async fn test_atlascloud_list_models_requires_key() {
        let server = MockServer::start();
        let provider = test_provider(&server, "");
        let err = provider.list_models(None).await.err().unwrap();
        assert!(matches!(err, LLMError::AuthError { .. }));
    }

    #[tokio::test]
    async fn test_atlascloud_list_models_auth_error() {
        let server = MockServer::start();
        let models = server.mock(|when, then| {
            when.method(GET).path("/v1/models");
            then.status(401).json_body(serde_json::json!({
                "error": {"message": "Invalid API key"}
            }));
        });

        let provider = test_provider(&server, "bad-key");
        let err = provider.list_models(None).await.err().unwrap();

        models.assert();
        assert!(matches!(
            err,
            LLMError::AuthError {
                status_code: Some(401),
                ..
            }
        ));
    }

    #[tokio::test]
    async fn test_atlascloud_complete_returns_explicit_error() {
        let server = MockServer::start();
        let provider = test_provider(&server, "test-key");
        let req = CompletionRequest {
            prompt: "hello".to_string(),
            max_tokens: None,
            temperature: None,
        };
        let err = provider.complete(&req, None).await.err().unwrap();
        assert!(matches!(err, LLMError::ProviderError(_)));
    }
}
