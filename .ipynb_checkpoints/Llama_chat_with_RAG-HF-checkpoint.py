# --- RAG + Terminal Chat over faq.md with Hugging Face Llama Instruct ---
# Safe against long-context errors: windowed memory + token-aware packing + preflight trim
#
# Dependencies:
#   pip install "transformers>=4.42" accelerate torch --extra-index-url https://download.pytorch.org/whl/cu121
#   pip install langchain langchain-community langchain-huggingface faiss-cpu sentence-transformers

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from os.path import exists
import argparse
from typing import List

from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch

from langchain.chains import LLMChain
from langchain.memory import ConversationBufferWindowMemory, ConversationBufferMemory
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline, ChatHuggingFace
from langchain_community.vectorstores import FAISS

from langchain_core.messages import SystemMessage, BaseMessage, HumanMessage, AIMessage
from langchain_core.prompts.chat import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    MessagesPlaceholder,
)

# -----------------------------
# Config (overridable via CLI)
# -----------------------------

# -----------------------------
# Config (overridable via CLI)
# -----------------------------
FAQ_PATH_DEFAULT = "faq.md"
HF_MODEL_ID_DEFAULT = "meta-llama/Llama-3.1-8B-Instruct"  # change to any chat-tuned model you have 
TOP_K_DEFAULT = 3
CHUNK_SIZE = 400
CHUNK_OVERLAP = 60

# Token budgets (safe defaults)
RETRIEVAL_TOKEN_BUDGET_DEFAULT = 40_000   # max tokens for retrieved context
RESERVE_FOR_GEN_DEFAULT = 512             # leave room for the model's answer

# Optional: use env var for gated models (e.g., Llama)
HF_TOKEN = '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'#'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'


# -----------------------------
# Token utilities
# -----------------------------
def count_tokens(tokenizer: AutoTokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def messages_to_text(messages: List[BaseMessage]) -> str:
    out = []
    for m in messages:
        role = "USER" if isinstance(m, HumanMessage) else "ASSISTANT" if isinstance(m, AIMessage) else "SYS"
        out.append(f"{role}: {getattr(m, 'content', '')}")
    return "\n".join(out)


def pack_context_with_budget(docs, tokenizer: AutoTokenizer, token_budget: int) -> str:
    """Pack retrieved docs up to a token budget using real token counts."""
    selected, used = [], 0
    for i, d in enumerate(docs, 1):
        chunk = f"[Chunk {i}]\n{d.page_content.strip()}"
        t = count_tokens(tokenizer, chunk)
        if used + t > token_budget:
            break
        selected.append(chunk)
        used += t
    return "\n\n".join(selected)


def preflight_will_exceed(
    tokenizer: AutoTokenizer,
    system_text: str,
    context_text: str,
    question_text: str,
    history_messages: List[BaseMessage],
    model_max_ctx: int,
    reserve_for_gen: int,
) -> bool:
    """Estimate if the composed prompt would exceed the model max context."""
    # Approximate the rendered chat tokens:
    #   system + history (as concatenated text) + "Context:\n{...}" + "Question:\n{...}"
    history_text = messages_to_text(history_messages) if history_messages else ""
    parts = [
        system_text or "",
        f"Context:\n{context_text}" if context_text else "",
        history_text,
        f"Question:\n{question_text}",
    ]
    total = sum(count_tokens(tokenizer, p) for p in parts if p)
    return total + reserve_for_gen > model_max_ctx


# -----------------------------
# Build / Load Vector Index
# -----------------------------
def build_retriever(faq_path: str, top_k: int = TOP_K_DEFAULT):
    if not exists(faq_path):
        raise FileNotFoundError(f"Could not find {faq_path}. Make sure the file is in this directory.")

    loader = TextLoader(faq_path, encoding="utf-8")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n## ", "\n# ", "\n\n", "\n", " "],
    )
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": top_k})


# -----------------------------
# HF Chat Model (Transformers)
# -----------------------------
def init_hf_chat_model(model_id: str, max_new_tokens: int = 256, temperature: float = 0.2):
    """
    Creates a Transformers text-generation pipeline and wraps it
    with LangChain's ChatHuggingFace so you can use chat prompts + memory.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True, token=HF_TOKEN)
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
        token=HF_TOKEN,
    )

    gen_pipe = pipeline(
        task="text-generation",
        model=model,
        tokenizer=tokenizer,
        # Important: do not set a global max_length; use max_new_tokens instead
        max_new_tokens=max_new_tokens,
        do_sample=(temperature > 0.0),
        temperature=temperature,
        pad_token_id=tokenizer.eos_token_id,
    )

    # Wrap in LangChain
    hf_llm = HuggingFacePipeline(pipeline=gen_pipe)
    chat_model = ChatHuggingFace(llm=hf_llm)
    return tokenizer, chat_model


# -----------------------------
# Prompt + Chain
# -----------------------------
def build_chain(llm_model, window_k: int):
    # Prefer context, but still answer if missing (no hard guardrails)
    system_msg = SystemMessage(
        content=(
            "You are a helpful SMU assistant. Prefer using the provided context when relevant. "
            "If the context is missing details, answer the question as best as you can."
        )
    )

    template_messages = [
        system_msg,
        MessagesPlaceholder(variable_name="chat_history"),
        HumanMessagePromptTemplate.from_template(
            "Context:\n{context}\n\nQuestion: {question}"
        ),
    ]

    prompt_template = ChatPromptTemplate.from_messages(template_messages)

    # Windowed memory -> prevents unbounded history growth
    memory = ConversationBufferWindowMemory(
        k=window_k,
        memory_key="chat_history",
        input_key="question",  # human input key
        output_key="text",     # LLMChain default output key
        return_messages=True
    )

    chain = LLMChain(llm=llm_model, prompt=prompt_template, memory=memory)
    return chain, system_msg.content


# -----------------------------
# CLI
# -----------------------------
def parse_args():
    p = argparse.ArgumentParser(description="RAG over faq.md using a Hugging Face Instruct model (long-context safe)")
    p.add_argument("--faq", type=str, default=FAQ_PATH_DEFAULT, help="Path to faq.md (default: faq.md)")
    p.add_argument("--hf_model_id", type=str, default=HF_MODEL_ID_DEFAULT,
                   help="HF model id (e.g., mistralai/Mistral-7B-Instruct-v0.3)")
    p.add_argument("--k", type=int, default=TOP_K_DEFAULT, help="Top-k chunks to retrieve per query")
    p.add_argument("--max_new_tokens", type=int, default=256, help="Max new tokens to generate (per response)")
    p.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature (0 = greedy)")
    p.add_argument("--retrieval_budget_tokens", type=int, default=RETRIEVAL_TOKEN_BUDGET_DEFAULT,
                   help="Token budget for retrieved context packing")
    p.add_argument("--reserve_for_gen", type=int, default=RESERVE_FOR_GEN_DEFAULT,
                   help="Tokens to reserve for generation")
    p.add_argument("--interactive_window_k", type=int, default=1,
                   help="How many previous exchanges to keep in interactive mode")
    return p.parse_args()


# -----------------------------
# Main: RAG + Interactive Loop
# -----------------------------
def main():
    args = parse_args()

    # HF chat model + tokenizer
    tokenizer, model = init_hf_chat_model(
        model_id=args.hf_model_id,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )

    # Determine model max context from tokenizer; fall back conservatively
    model_max_ctx = getattr(tokenizer, "model_max_length", None)
    if model_max_ctx is None or model_max_ctx == float("inf"):
        model_max_ctx = 131072

    # Build retriever from faq.md
    retriever = build_retriever(args.faq, top_k=args.k)

    # Build chain + capture the system text for preflight accounting
    chain, system_text = build_chain(model, window_k=args.interactive_window_k)

    print(f"💬 SMU RAG Chat over {args.faq} (HF model: {args.hf_model_id})  — type 'exit' to quit\n")
    while True:
        try:
            user_input = input("You: ").strip()
            if user_input.lower() in {"exit", "quit", "q"}:
                print("👋 Ending chat. Goodbye!")
                break

            # 1) Retrieve relevant chunks
            retrieved_docs = retriever.get_relevant_documents(user_input)

            # 2) Pack context with real token budget
            context = pack_context_with_budget(
                retrieved_docs,
                tokenizer=tokenizer,
                token_budget=args.retrieval_budget_tokens
            )

            # 3) PRE-FLIGHT TOKEN CHECK
            #    If we predict the composed prompt will exceed the model context,
            #    clear memory BEFORE the call to avoid indexing errors.
            history_messages = []
            # chain.memory is ConversationBufferWindowMemory; pull what it's holding
            if isinstance(chain.memory, (ConversationBufferWindowMemory, ConversationBufferMemory)):
                # returns a list[BaseMessage] if return_messages=True
                hist = chain.memory.chat_memory.messages
                history_messages = hist if isinstance(hist, list) else []

            will_exceed = preflight_will_exceed(
                tokenizer=tokenizer,
                system_text=system_text,
                context_text=context,
                question_text=user_input,
                history_messages=history_messages,
                model_max_ctx=model_max_ctx,
                reserve_for_gen=args.reserve_for_gen,
            )

            if will_exceed:
                # Clean memory *before* we call the model
                chain.memory.chat_memory.clear()
                # Optionally, you could also shrink retrieval budget here if desired.
                # context = pack_context_with_budget(retrieved_docs, tokenizer, token_budget=args.retrieval_budget_tokens // 2)

            # 4) Run the prompt
            response = chain.run(context=context, question=user_input)

            print(f"Assistant: {response}\n")

        except KeyboardInterrupt:
            print("\n👋 Chat interrupted. Goodbye!")
            break


if __name__ == "__main__":
    main()
