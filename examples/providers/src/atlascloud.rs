use autoagents::core::agent::memory::SlidingWindowMemory;
use autoagents::core::agent::prebuilt::executor::{BasicAgent, BasicAgentOutput};
use autoagents::core::agent::task::Task;
use autoagents::core::agent::{AgentBuilder, AgentOutputT, DirectAgent};
use autoagents::core::error::Error;
use autoagents::llm::backends::atlascloud::AtlasCloud;
use autoagents::llm::builder::LLMBuilder;
use autoagents_derive::{AgentHooks, AgentOutput, agent};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Debug, Serialize, Deserialize, AgentOutput)]
struct ChatAgentOutput {
    #[output(description = "The response from the agent")]
    response: String,
}

impl From<BasicAgentOutput> for ChatAgentOutput {
    fn from(output: BasicAgentOutput) -> Self {
        // The agent asks the model for JSON matching `ChatAgentOutput`; fall back
        // to the raw text when the model answers in plain prose instead.
        output.parse_or_map(|raw| ChatAgentOutput {
            response: raw.to_string(),
        })
    }
}

#[agent(
    name = "chat_agent",
    description = "You are a helpful assistant.",
    output = ChatAgentOutput,
)]
#[derive(Default, Clone, AgentHooks)]
struct ChatAgent {}

pub async fn run() -> Result<(), Error> {
    let api_key = std::env::var("ATLASCLOUD_API_KEY").unwrap_or_else(|_| "".into());

    let llm: Arc<AtlasCloud> = LLMBuilder::<AtlasCloud>::new()
        .api_key(api_key)
        .model("deepseek-ai/deepseek-v4-flash")
        .max_tokens(512)
        .temperature(0.7)
        .build()
        .expect("Failed to build AtlasCloud LLM");

    let sliding_window_memory = Box::new(SlidingWindowMemory::new(10));

    let agent = BasicAgent::new(ChatAgent {});
    let agent_handle = AgentBuilder::<_, DirectAgent>::new(agent)
        .llm(llm)
        .memory(sliding_window_memory)
        .build()
        .await?;

    let result = agent_handle
        .agent
        .run(Task::new("What is 20 + 10?"))
        .await?;
    println!("Result: {:?}", result);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atlascloud_output_preserves_response_text() {
        let output = ChatAgentOutput::from(BasicAgentOutput {
            response: "hello".to_string(),
            done: true,
        });
        assert_eq!(output.response, "hello");
    }

    #[test]
    fn atlascloud_output_parses_structured_json_reply() {
        let output = ChatAgentOutput::from(BasicAgentOutput {
            response: r#"{"response":"30"}"#.to_string(),
            done: true,
        });
        assert_eq!(output.response, "30");
    }
}
