# --- SMU Assistant Chat via Hugging Face Transformers (no llama.cpp) ---
# pip install "transformers>=4.42" accelerate torch \
#             langchain langchain-community langchain-huggingface

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from langchain.chains import LLMChain
from langchain.memory import ConversationBufferMemory
from langchain_core.messages import SystemMessage
from langchain_core.prompts.chat import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    MessagesPlaceholder,
)
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace

HF_TOKEN = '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'#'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'

# -----------------------------
# Prompt
# -----------------------------
template_messages = [
    SystemMessage(content="You are a helpful assistant."),
    MessagesPlaceholder(variable_name="chat_history"),
    HumanMessagePromptTemplate.from_template("{text}"),
]
prompt_template = ChatPromptTemplate.from_messages(template_messages)


# -----------------------------
# HF model init
# -----------------------------
def init_hf_chat_model(
    model_id: str,
    max_new_tokens: int = 256,
    temperature: float = 0.2,
    hf_token: str | None = None,
):
    """
    Load a chat-tuned model from Hugging Face and wrap it for LangChain chat usage.
    """
    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True, token=hf_token)

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
        token=hf_token,
    )

    text_gen = pipeline(
        task="text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        do_sample=(temperature > 0.0),
        temperature=temperature,
        pad_token_id=tokenizer.eos_token_id,
    )

    # Wrap into a LangChain chat model
    llm = HuggingFacePipeline(pipeline=text_gen)
    chat = ChatHuggingFace(llm=llm)
    return chat


# -----------------------------
# CLI (optional)
# -----------------------------
def parse_args():
    p = argparse.ArgumentParser(description="SMU Assistant Chat using Hugging Face")
    # Use an OPEN default to avoid gated 403s; change if you have access to Llama.
    p.add_argument(
        "--hf_model_id",
        type=str,
        default= "meta-llama/Llama-3.1-8B-Instruct",
        help="HF model id, e.g., mistralai/Mistral-7B-Instruct-v0.3 or meta-llama/Llama-3.1-8B-Instruct",
    )
    p.add_argument("--hf_token", type=str, default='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', help="Hugging Face token (if needed)")
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.2)
    return p.parse_args()


# -----------------------------
# Main: interactive chat
# -----------------------------
def main():
    args = parse_args()
    hf_token = args.hf_token or os.getenv("HUGGINGFACE_HUB_TOKEN")

    # Initialize HF chat model
    model = init_hf_chat_model(
        model_id=args.hf_model_id,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        hf_token=hf_token,
    )

    # Conversation chain
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        input_key="text",
        output_key="text",
    )
    chain = LLMChain(llm=model, prompt=prompt_template, memory=memory)

    print(f"💬 SMU Assistant Chat (HF model: {args.hf_model_id})  — type 'exit' to quit\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit", "q"}:
            print("👋 Ending chat. Goodbye!")
            break
        response = chain.run(text=user_input)
        print(f"Assistant: {response}\n")


if __name__ == "__main__":
    main()
