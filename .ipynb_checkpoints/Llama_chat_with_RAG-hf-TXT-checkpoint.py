# --- RAG over faq.md with Hugging Face (batch to CSV + token-aware trimming) ---
# pip install "transformers>=4.42" accelerate torch \
#             langchain langchain-community langchain-huggingface faiss-cpu sentence-transformers

import os, time
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from os.path import exists
import argparse
import csv
from typing import List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain.chains import LLMChain
from langchain.memory import ConversationBufferMemory, ConversationBufferWindowMemory
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import (
    HuggingFaceEmbeddings,
    HuggingFacePipeline,
    ChatHuggingFace,
)
from langchain_community.vectorstores import FAISS
from langchain_core.messages import SystemMessage
from langchain_core.prompts.chat import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    MessagesPlaceholder,
)

# -----------------------------
# Defaults / Config
# -----------------------------
FAQ_PATH_DEFAULT = "faq.md"
HF_MODEL_ID_DEFAULT = "meta-llama/Llama-3.1-8B-Instruct"  # change to any chat-tuned model you have access to
TOP_K_DEFAULT = 3
CHUNK_SIZE = 400
CHUNK_OVERLAP = 60

# Safe context budgeting
GENERATION_RESERVE_TOKENS = 512          # leave room for the model to answer
RETRIEVAL_TOKEN_BUDGET_DEFAULT = 40000  # budget just for retrieved chunks (adjust to your GPU/RAM)

# HF_TOKEN = os.getenv("HUGGINGFACE_HUB_TOKEN", None)  # optional token for gated models
HF_TOKEN = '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'#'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'

# -----------------------------
# Token utilities
# -----------------------------
def count_tokens(tokenizer: AutoTokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def pack_context_with_budget(
    docs,
    tokenizer: AutoTokenizer,
    token_budget: int,
) -> str:
    """
    Add retrieved chunks until we hit the token_budget.
    Uses REAL token counts (not heuristic).
    """
    selected, used = [], 0
    for i, d in enumerate(docs, 1):
        chunk = f"[Chunk {i}]\n{d.page_content.strip()}"
        t = count_tokens(tokenizer, chunk)
        if used + t > token_budget:
            break
        selected.append(chunk)
        used += t
    return "\n\n".join(selected)


def trim_messages_to_fit(
    tokenizer: AutoTokenizer,
    parts: List[str],
    max_ctx: int,
    reserve_for_gen: int = GENERATION_RESERVE_TOKENS,
) -> List[str]:
    """
    Given sequenced strings that will be concatenated by the chat template,
    keep only the tail that fits within (max_ctx - reserve_for_gen) tokens.
    Order in 'parts' is preserved.
    """
    target = max_ctx - reserve_for_gen
    trimmed = []
    total = 0
    for msg in reversed(parts):
        t = count_tokens(tokenizer, msg)
        if total + t > target:
            break
        trimmed.append(msg)
        total += t
    return list(reversed(trimmed))


# -----------------------------
# Retriever / Vector store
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

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2", encode_kwargs={"normalize_embeddings": True})
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore.as_retriever( search_type="mmr", search_kwargs={"k": tok_k, 
                                                                       "fetch_k": 20, "lambda_mult": 
                                                                       0.5})#vectorstore.as_retriever(search_kwargs={"k": top_k})


# -----------------------------
# HF Chat model init
# -----------------------------
def init_hf_chat_model(
    model_id: str,
    max_new_tokens: int = 256,
    temperature: float = 0.2,
    hf_token: str | None = HF_TOKEN,
):
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True, token=hf_token)
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
        token=hf_token,
    )
    gen_pipe = pipeline(
        task="text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        do_sample=(temperature > 0.0),
        temperature=temperature,
        pad_token_id=tokenizer.eos_token_id,
    )
    chat = ChatHuggingFace(llm=HuggingFacePipeline(pipeline=gen_pipe))
    return tokenizer, chat


# -----------------------------
# Prompt + Chain builders
# -----------------------------
def build_prompt():
    system_msg = SystemMessage(
        content=(
            "You are a helpful SMU assistant. Prefer using the provided context when relevant. "
            "If the context is missing details, answer the question as best as you can."
        )
    )
    template_messages = [
        system_msg,
        MessagesPlaceholder(variable_name="chat_history"),
        HumanMessagePromptTemplate.from_template("Context:\n{context}\n\nQuestion: {question}"),
    ]
    return ChatPromptTemplate.from_messages(template_messages)


def build_chain(chat_model, use_windowed_memory: bool, window_k: int = 3):
    if use_windowed_memory:
        memory = ConversationBufferWindowMemory(
            k=window_k,
            memory_key="chat_history",
            input_key="question",
            output_key="text",
            return_messages=True,
        )
    else:
        memory = ConversationBufferMemory(
            memory_key="chat_history",
            input_key="question",
            output_key="text",
            return_messages=True,
        )
    prompt = build_prompt()
    return LLMChain(llm=chat_model, prompt=prompt, memory=memory), memory


# -----------------------------
# Answer helpers (token-safe)
# -----------------------------
def render_safe_context(
    q: str,
    retriever,
    tokenizer: AutoTokenizer,
    retrieval_budget_tokens: int,
) -> str:
    retrieved = retriever.get_relevant_documents(q)
    return pack_context_with_budget(retrieved, tokenizer, token_budget=retrieval_budget_tokens)


def answer_one(
    q: str,
    chain: LLMChain,
    memory: ConversationBufferMemory | ConversationBufferWindowMemory | None,
    retriever,
    tokenizer: AutoTokenizer,
    max_ctx_tokens: int,
    retrieval_budget_tokens: int,
    batch_mode: bool = False,
) -> str:
    # For batch mode, avoid history bloat (either no memory or clear per Q)
    if batch_mode and memory is not None:
        memory.chat_memory.clear()

    # Build context within budget
    context = render_safe_context(q, retriever, tokenizer, retrieval_budget_tokens)

    # Optional: final safety trim over concatenated parts
    parts = [
        "SYSTEM: You are a helpful SMU assistant.",
        f"Context:\n{context}",
        f"Question:\n{q}",
    ]
    safe_parts = trim_messages_to_fit(tokenizer, parts, max_ctx=max_ctx_tokens)

    # If trimming dropped context heavily, try again with smaller budget (defensive)
    if len(safe_parts) < len(parts):
        # Reduce context budget and rebuild context
        smaller_budget = max(1_000, retrieval_budget_tokens // 2)
        context = render_safe_context(q, retriever, tokenizer, smaller_budget)

    # Run chain (the prompt template will place context & question correctly)
    ans = chain.run(context=context, question=q)
    return ans


# -----------------------------
# Batch run (to CSV)
# -----------------------------
def run_batch(
    questions_file: str,
    chain: LLMChain,
    memory,
    retriever,
    tokenizer: AutoTokenizer,
    out_csv: str,
    max_ctx_tokens: int,
    retrieval_budget_tokens: int,
):
    if not exists(questions_file):
        raise FileNotFoundError(f"Questions file not found: {questions_file}")
    
    total_time = 0.0
    count = 0
    with open(questions_file, "r", encoding="utf-8") as f:
        questions = [ln.strip() for ln in f if ln.strip()]
    
    rows = []
    for i, q in enumerate(questions, 1):
        start_time = time.time()
        ans = answer_one(
            q=q,
            chain=chain,
            memory=memory,
            retriever=retriever,
            tokenizer=tokenizer,
            max_ctx_tokens=max_ctx_tokens,
            retrieval_budget_tokens=retrieval_budget_tokens,
            batch_mode=True,
        )
        elapsed = time.time() - start_time
        total_time += elapsed
        count += 1
        
        rows.append({"question": q, "answer": ans})
        print(f"[{i}/{len(questions)}] ✅ Q: {q}\nA: {ans}\n")

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["question", "answer"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"📝 Wrote CSV: {out_csv}  ({len(rows)} rows)")

     # -----------------------------
    # Average time reporting
    # -----------------------------
    avg_time = total_time / count if count > 0 else 0.0
    print(f"\n📂 Results saved to {output_file}")
    print(f"📊 Processed {count} questions")
    print(f"⏱️ Average time per question: {avg_time:.2f} seconds")


# -----------------------------
# CLI
# -----------------------------
def parse_args():
    p = argparse.ArgumentParser(description="RAG over faq.md with Hugging Face (batch CSV + token-aware trimming)")
    p.add_argument("--faq", type=str, default=FAQ_PATH_DEFAULT, help="Path to faq.md")
    p.add_argument("--hf_model_id", type=str, default=HF_MODEL_ID_DEFAULT, help="HF model id")
    p.add_argument("--max_new_tokens", type=int, default=256, help="Max new tokens to generate")
    p.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature")
    p.add_argument("--k", type=int, default=TOP_K_DEFAULT, help="Top-k retrieved chunks")
    p.add_argument("--retrieval_budget_tokens", type=int, default=RETRIEVAL_TOKEN_BUDGET_DEFAULT,
                   help="Token budget reserved for retrieved context")
    p.add_argument("--questions_file", type=str, default=None, help="File with one question per line")
    p.add_argument("--out_csv", type=str, default="answers_eval.csv", help="CSV output path")
    p.add_argument("--interactive_window_k", type=int, default=3, help="History turns to keep in interactive mode")
    return p.parse_args()


# -----------------------------
# Main
# -----------------------------
def main():
    args = parse_args()

    # Initialize HF tokenizer + chat model
    tokenizer, chat_model = init_hf_chat_model(
        model_id=args.hf_model_id,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        hf_token=HF_TOKEN,
    )

    # Model max context (cap to tokenizer.model_max_length if available)
    model_max_ctx = getattr(tokenizer, "model_max_length", 131072)
    if model_max_ctx is None or model_max_ctx == float("inf"):
        model_max_ctx = 131072  # conservative default for modern long-context instruct models

    # Retriever
    retriever = build_retriever(args.faq, top_k=args.k)

    # Build chain + memory
    interactive_mode = args.questions_file is None
    chain, memory = build_chain(
        chat_model,
        use_windowed_memory=interactive_mode,
        window_k=args.interactive_window_k,
    )

    if args.questions_file:
        run_batch(
            questions_file=args.questions_file,
            chain=chain,
            memory=memory,
            retriever=retriever,
            tokenizer=tokenizer,
            out_csv=args.out_csv,
            max_ctx_tokens=model_max_ctx,
            retrieval_budget_tokens=args.retrieval_budget_tokens,
        )
    else:
        print(f"💬 SMU RAG Chat over {args.faq} (HF model: {args.hf_model_id}) — type 'exit' to quit\n")
        while True:
            try:
                user_input = input("You: ").strip()
                if user_input.lower() in {"exit", "quit", "q"}:
                    print("👋 Ending chat. Goodbye!")
                    break
                ans = answer_one(
                    q=user_input,
                    chain=chain,
                    memory=memory,
                    retriever=retriever,
                    tokenizer=tokenizer,
                    max_ctx_tokens=model_max_ctx,
                    retrieval_budget_tokens=args.retrieval_budget_tokens,
                    batch_mode=False,
                )
                print(f"Assistant: {ans}\n")
            except KeyboardInterrupt:
                print("\n👋 Chat interrupted. Goodbye!")
                break


if __name__ == "__main__":
    main()
