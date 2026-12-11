//! This example demonstrates different Backends

mod anthropic;
mod atlascloud;
mod groq;
mod litellm;
mod minimax;
mod ollama;
mod openai;
mod openai_responses;
mod openrouter;
mod requesty;

use autoagents::init_logging;
use clap::{Parser, ValueEnum};

#[derive(Debug, ValueEnum, Clone)]
pub enum Backend {
    OpenAI,
    OpenAIResponses,
    OpenRouter,
    Requesty,
    #[value(name = "litellm")]
    LiteLLM,
    AtlasCloud,
    Anthropic,
    Ollama,
    Groq,
    MiniMax,
}

#[derive(Parser, Debug)]
#[command(version, about, long_about = None)]
struct Args {
    #[arg(short, long, help = "LLM Backend")]
    backend: Backend,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    init_logging();
    // Parse command line arguments
    let args = Args::parse();

    println!("Running example with backend: {:?}", args.backend);

    match args.backend {
        Backend::OpenAI => {
            println!("Using OpenAI backend (default OpenAI mode, requires OPENAI_API_KEY)");
            openai::run().await?;
        }
        Backend::OpenAIResponses => {
            println!("Using OpenAI Responses backend (requires OPENAI_API_KEY)");
            openai_responses::run().await?;
        }
        Backend::OpenRouter => {
            println!("Using OpenRouter backend (requires OPENROUTER_API_KEY)");
            openrouter::run().await?;
        }
        Backend::Requesty => {
            println!("Using Requesty backend (requires REQUESTY_API_KEY)");
            requesty::run().await?;
        }
        Backend::LiteLLM => {
            println!("Using LiteLLM backend (requires a running LiteLLM proxy)");
            litellm::run().await?;
        }
        Backend::AtlasCloud => {
            println!("Using Atlas Cloud backend (requires ATLASCLOUD_API_KEY)");
            atlascloud::run().await?;
        }
        Backend::Anthropic => {
            println!("Using Anthropic backend (requires ANTHROPIC_API_KEY)");
            anthropic::run().await?;
        }
        Backend::Ollama => {
            println!("Using Ollama backend (requires local Ollama server)");
            ollama::run().await?;
        }
        Backend::Groq => {
            println!("Using Groq backend (requires GROQ_API_KEY)");
            groq::run().await?;
        }
        Backend::MiniMax => {
            println!("Using MiniMax backend (requires MINIMAX_API_KEY)");
            minimax::run().await?;
        }
    }

    Ok(())
}
