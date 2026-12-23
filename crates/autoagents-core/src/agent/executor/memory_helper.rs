use crate::agent::memory::MemoryProvider;
use crate::tool::ToolCallResult;
use autoagents_llm::ToolCall;
use autoagents_llm::chat::{ChatMessage, ChatRole, MessageType};
use autoagents_llm::error::LLMError;
use autoagents_protocol::ImageMime;
use std::sync::Arc;

use super::tool_processor::ToolProcessor;

#[cfg(not(target_arch = "wasm32"))]
use tokio::sync::Mutex;

#[cfg(target_arch = "wasm32")]
use futures::lock::Mutex;

/// Helper for managing agent memory operations
pub struct MemoryHelper;

impl MemoryHelper {
    /// Store a message in memory if available
    pub async fn store_message(
        memory: &Option<Arc<Mutex<Box<dyn MemoryProvider>>>>,
        message: ChatMessage,
    ) -> Result<(), LLMError> {
        if let Some(mem) = memory {
            let mut mem = mem.lock().await;
            mem.remember(&message).await?;
        }
        Ok(())
    }

    /// Store tool calls and results in memory
    pub async fn store_tool_interaction(
        memory: &Option<Arc<Mutex<Box<dyn MemoryProvider>>>>,
        tool_calls: &[ToolCall],
        tool_results: &[ToolCallResult],
        response_text: &str,
    ) -> Result<(), LLMError> {
        Self::store_tool_interaction_with_reasoning(
            memory,
            tool_calls,
            tool_results,
            response_text,
            None,
        )
        .await
    }

    /// Store tool calls, results, and assistant reasoning in memory
    pub async fn store_tool_interaction_with_reasoning(
        memory: &Option<Arc<Mutex<Box<dyn MemoryProvider>>>>,
        tool_calls: &[ToolCall],
        tool_results: &[ToolCallResult],
        response_text: &str,
        reasoning_content: Option<&str>,
    ) -> Result<(), LLMError> {
        if let Some(mem) = memory {
            let result_tool_calls =
                ToolProcessor::create_result_tool_calls(tool_calls, tool_results);
            let messages = [
                ChatMessage {
                    role: ChatRole::Assistant,
                    message_type: MessageType::ToolUse(ToolProcessor::create_history_tool_calls(
                        tool_calls,
                    )),
                    content: response_text.to_string(),
                    reasoning_content: reasoning_content
                        .filter(|content| !content.is_empty())
                        .map(str::to_owned),
                },
                ChatMessage {
                    role: ChatRole::Tool,
                    message_type: MessageType::ToolResult(result_tool_calls),
                    content: String::default(),
                    reasoning_content: None,
                },
            ];

            mem.lock().await.remember_many(&messages).await?;
        }
        Ok(())
    }

    /// Store user message in memory
    pub async fn store_user_message(
        memory: &Option<Arc<Mutex<Box<dyn MemoryProvider>>>>,
        content: String,
        image: Option<(ImageMime, Vec<u8>)>,
    ) -> Result<(), LLMError> {
        if let Some(mem) = memory {
            let mut mem = mem.lock().await;
            let message = if let Some((mime, data)) = image {
                ChatMessage {
                    reasoning_content: None,
                    role: ChatRole::User,
                    message_type: MessageType::Image((mime.into(), data)),
                    content,
                }
            } else {
                ChatMessage {
                    reasoning_content: None,
                    role: ChatRole::User,
                    message_type: MessageType::Text,
                    content,
                }
            };
            mem.remember(&message).await?;
        }
        Ok(())
    }

    /// Store assistant response in memory
    pub async fn store_assistant_response(
        memory: &Option<Arc<Mutex<Box<dyn MemoryProvider>>>>,
        response: String,
    ) -> Result<(), LLMError> {
        Self::store_message(
            memory,
            ChatMessage {
                reasoning_content: None,
                role: ChatRole::Assistant,
                message_type: MessageType::Text,
                content: response,
            },
        )
        .await
    }

    /// Recall messages from memory
    pub async fn recall_messages(
        memory: &Option<Arc<Mutex<Box<dyn MemoryProvider>>>>,
    ) -> Vec<ChatMessage> {
        if let Some(mem) = memory
            && let Ok(messages) = mem.lock().await.recall("", None).await
        {
            return messages;
        }
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::memory::{MemoryType, SlidingWindowMemory, TrimStrategy};

    #[derive(Clone)]
    struct FailingMemoryProvider;

    #[async_trait::async_trait]
    impl MemoryProvider for FailingMemoryProvider {
        async fn remember(&mut self, _message: &ChatMessage) -> Result<(), LLMError> {
            Err(LLMError::ProviderError("memory write failed".to_string()))
        }

        async fn recall(
            &self,
            _query: &str,
            _limit: Option<usize>,
        ) -> Result<Vec<ChatMessage>, LLMError> {
            Ok(Vec::new())
        }

        async fn clear(&mut self) -> Result<(), LLMError> {
            Ok(())
        }

        fn memory_type(&self) -> MemoryType {
            MemoryType::Custom
        }

        fn size(&self) -> usize {
            0
        }

        fn clone_box(&self) -> Box<dyn MemoryProvider> {
            Box::new(self.clone())
        }
    }

    fn make_memory() -> Arc<Mutex<Box<dyn MemoryProvider>>> {
        Arc::new(Mutex::new(Box::new(SlidingWindowMemory::new(10))))
    }

    fn make_failing_memory() -> Arc<Mutex<Box<dyn MemoryProvider>>> {
        Arc::new(Mutex::new(Box::new(FailingMemoryProvider)))
    }

    fn assert_memory_write_error(result: Result<(), LLMError>) {
        match result {
            Err(LLMError::ProviderError(message)) => assert_eq!(message, "memory write failed"),
            other => panic!("expected provider error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn test_store_message_with_none() {
        // Should not panic
        MemoryHelper::store_message(
            &None,
            ChatMessage {
                reasoning_content: None,
                role: ChatRole::User,
                message_type: MessageType::Text,
                content: "test".to_string(),
            },
        )
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn test_store_message_with_memory() {
        let mem = make_memory();
        MemoryHelper::store_message(
            &Some(mem.clone()),
            ChatMessage {
                reasoning_content: None,
                role: ChatRole::User,
                message_type: MessageType::Text,
                content: "hello".to_string(),
            },
        )
        .await
        .unwrap();
        let stored = mem.lock().await.recall("", None).await.unwrap();
        assert_eq!(stored.len(), 1);
        assert_eq!(stored[0].content, "hello");
    }

    #[tokio::test]
    async fn test_store_user_message_text() {
        let mem = make_memory();
        MemoryHelper::store_user_message(&Some(mem.clone()), "user msg".to_string(), None)
            .await
            .unwrap();
        let stored = mem.lock().await.recall("", None).await.unwrap();
        assert_eq!(stored.len(), 1);
        assert_eq!(stored[0].content, "user msg");
        assert!(matches!(stored[0].message_type, MessageType::Text));
    }

    #[tokio::test]
    async fn test_store_user_message_image() {
        let mem = make_memory();
        MemoryHelper::store_user_message(
            &Some(mem.clone()),
            "image msg".to_string(),
            Some((ImageMime::PNG, vec![1, 2, 3])),
        )
        .await
        .unwrap();
        let stored = mem.lock().await.recall("", None).await.unwrap();
        assert_eq!(stored.len(), 1);
        assert_eq!(stored[0].content, "image msg");
    }

    #[tokio::test]
    async fn test_store_user_message_none_memory() {
        MemoryHelper::store_user_message(&None, "msg".to_string(), None)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn test_store_assistant_response() {
        let mem = make_memory();
        MemoryHelper::store_assistant_response(&Some(mem.clone()), "reply".to_string())
            .await
            .unwrap();
        let stored = mem.lock().await.recall("", None).await.unwrap();
        assert_eq!(stored.len(), 1);
        assert_eq!(stored[0].content, "reply");
        assert!(matches!(stored[0].role, ChatRole::Assistant));
    }

    #[tokio::test]
    async fn test_store_assistant_response_none() {
        MemoryHelper::store_assistant_response(&None, "reply".to_string())
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn test_store_tool_interaction() {
        let mem = make_memory();
        let calls = vec![autoagents_llm::ToolCall {
            id: "t1".to_string(),
            call_type: "function".to_string(),
            function: autoagents_llm::FunctionCall {
                name: "tool".to_string(),
                arguments: "{}".to_string(),
            },
        }];
        let results = vec![crate::tool::ToolCallResult {
            tool_name: "tool".to_string(),
            success: true,
            arguments: serde_json::json!({}),
            result: serde_json::json!("ok"),
        }];
        MemoryHelper::store_tool_interaction_with_reasoning(
            &Some(mem.clone()),
            &calls,
            &results,
            "text",
            Some("inspect the workspace"),
        )
        .await
        .unwrap();
        let stored = mem.lock().await.recall("", None).await.unwrap();
        assert_eq!(stored.len(), 2);
        assert_eq!(
            stored[0].reasoning_content.as_deref(),
            Some("inspect the workspace")
        );
        assert!(stored[1].reasoning_content.is_none());
    }

    #[tokio::test]
    async fn test_store_tool_interaction_replaces_malformed_arguments() {
        let mem = make_memory();
        let calls = vec![autoagents_llm::ToolCall {
            id: "t1".to_string(),
            call_type: "function".to_string(),
            function: autoagents_llm::FunctionCall {
                name: "tool".to_string(),
                arguments: r#"{"content":"unterminated"#.to_string(),
            },
        }];
        MemoryHelper::store_tool_interaction(&Some(mem.clone()), &calls, &[], "text")
            .await
            .unwrap();
        let stored = mem.lock().await.recall("", None).await.unwrap();
        let MessageType::ToolUse(stored_calls) = &stored[0].message_type else {
            panic!("expected ToolUse");
        };
        assert!(
            serde_json::from_str::<serde_json::Value>(&stored_calls[0].function.arguments).is_ok()
        );
    }

    #[tokio::test]
    async fn test_store_tool_interaction_none() {
        MemoryHelper::store_tool_interaction(&None, &[], &[], "text")
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn test_store_message_returns_memory_write_failure() {
        let mem = make_failing_memory();
        let message = ChatMessage {
            reasoning_content: None,
            role: ChatRole::User,
            message_type: MessageType::Text,
            content: "test".to_string(),
        };

        assert_memory_write_error(MemoryHelper::store_message(&Some(mem), message).await);
    }

    #[tokio::test]
    async fn test_store_user_message_returns_memory_write_failure() {
        let mem = make_failing_memory();

        assert_memory_write_error(
            MemoryHelper::store_user_message(&Some(mem), "user msg".to_string(), None).await,
        );
    }

    #[tokio::test]
    async fn test_store_assistant_response_returns_memory_write_failure() {
        let mem = make_failing_memory();

        assert_memory_write_error(
            MemoryHelper::store_assistant_response(&Some(mem), "reply".to_string()).await,
        );
    }

    #[tokio::test]
    async fn test_store_tool_interaction_returns_memory_write_failure() {
        let mem = make_failing_memory();
        let calls = vec![autoagents_llm::ToolCall {
            id: "t1".to_string(),
            call_type: "function".to_string(),
            function: autoagents_llm::FunctionCall {
                name: "tool".to_string(),
                arguments: "{}".to_string(),
            },
        }];
        let results = vec![crate::tool::ToolCallResult {
            tool_name: "tool".to_string(),
            success: true,
            arguments: serde_json::json!({}),
            result: serde_json::json!("ok"),
        }];

        assert_memory_write_error(
            MemoryHelper::store_tool_interaction(&Some(mem), &calls, &results, "text").await,
        );
    }

    #[tokio::test]
    async fn test_store_tool_interaction_does_not_partially_write_when_memory_is_full() {
        let mut memory = SlidingWindowMemory::with_strategy(2, TrimStrategy::Summarize);
        for content in ["Message 1", "Message 2"] {
            memory
                .remember(&ChatMessage {
                    reasoning_content: None,
                    role: ChatRole::User,
                    message_type: MessageType::Text,
                    content: content.to_string(),
                })
                .await
                .unwrap();
        }
        let mem: Arc<Mutex<Box<dyn MemoryProvider>>> = Arc::new(Mutex::new(Box::new(memory)));
        let calls = vec![autoagents_llm::ToolCall {
            id: "t1".to_string(),
            call_type: "function".to_string(),
            function: autoagents_llm::FunctionCall {
                name: "tool".to_string(),
                arguments: "{}".to_string(),
            },
        }];
        let results = vec![crate::tool::ToolCallResult {
            tool_name: "tool".to_string(),
            success: true,
            arguments: serde_json::json!({}),
            result: serde_json::json!("ok"),
        }];

        let result =
            MemoryHelper::store_tool_interaction(&Some(mem.clone()), &calls, &results, "text")
                .await;

        assert!(matches!(result, Err(LLMError::ProviderError(_))));
        let stored = mem.lock().await.recall("", None).await.unwrap();
        assert_eq!(stored.len(), 2);
        assert_eq!(stored[0].content, "Message 1");
        assert_eq!(stored[1].content, "Message 2");
    }

    #[tokio::test]
    async fn test_recall_messages_empty() {
        let mem = make_memory();
        let messages = MemoryHelper::recall_messages(&Some(mem)).await;
        assert!(messages.is_empty());
    }

    #[tokio::test]
    async fn test_recall_messages_populated() {
        let mem = make_memory();
        MemoryHelper::store_message(
            &Some(mem.clone()),
            ChatMessage {
                reasoning_content: None,
                role: ChatRole::User,
                message_type: MessageType::Text,
                content: "msg1".to_string(),
            },
        )
        .await
        .unwrap();
        MemoryHelper::store_message(
            &Some(mem.clone()),
            ChatMessage {
                reasoning_content: None,
                role: ChatRole::Assistant,
                message_type: MessageType::Text,
                content: "msg2".to_string(),
            },
        )
        .await
        .unwrap();
        let messages = MemoryHelper::recall_messages(&Some(mem)).await;
        assert_eq!(messages.len(), 2);
    }

    #[tokio::test]
    async fn test_recall_messages_none() {
        let messages = MemoryHelper::recall_messages(&None).await;
        assert!(messages.is_empty());
    }
}
