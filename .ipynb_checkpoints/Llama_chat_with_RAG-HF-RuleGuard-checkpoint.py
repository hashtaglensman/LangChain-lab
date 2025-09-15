# --- RAG + Terminal Chat over faq.md with Hugging Face Instruct ---
# Long-context safe + Rule-Based Guards:
#   1) Scope Guard (OOS detector via vector distance threshold)
#   2) Date/Value Guard (post-generation numeric/date correction)
#
# Dependencies:
#   pip install "transformers>=4.42" accelerate torch --extra-index-url https://download.pytorch.org/whl/cu121
#   pip install langchain langchain-community langchain-huggingface faiss-cpu sentence-transformers

import os, csv, time
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from os.path import exists
import argparse
import re
from typing import List, Tuple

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
FAQ_PATH_DEFAULT = "faq.md"
HF_MODEL_ID_DEFAULT = "meta-llama/Llama-3.1-8B-Instruct"  # change to any chat-tuned model you have 
TOP_K_DEFAULT = 3
CHUNK_SIZE = 400
CHUNK_OVERLAP = 60

# Token budgets (safe defaults)
RETRIEVAL_TOKEN_BUDGET_DEFAULT = 40_000   # max tokens for retrieved context
RESERVE_FOR_GEN_DEFAULT = 512             # leave room for the model's answer

# Scope Guard threshold (FAISS distance; lower = more similar)
OOS_DISTANCE_THRESHOLD_DEFAULT = 0.70     # tune as needed

# Optional HF token (needed for gated models)
HF_TOKEN ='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'

# -----------------------------
# Ground-truth dictionary (Date/Value Guard)
# !! Update these to match your official FAQ !!
# -----------------------------
GROUND_TRUTH = {
    # Tuition per credit hour
    "undergrad_tuition": {
        "expected": "$550",
        "patterns": [
            re.compile(r"(undergrad(?:uate)?[^$]{0,40})\$\s?(\d{2,5})", re.I),
            re.compile(r"\$?\s?(\d{2,5})(?=\s*(?:per\s*credit|/credit).{0,30}(undergrad|undergraduate))", re.I),
        ],
        "replace_fmt": r"\1" + "$550",
    },
    "grad_tuition": {
        "expected": "$750",
        "patterns": [
            re.compile(r"(grad(?:uate)?[^$]{0,40})\$\s?(\d{2,5})", re.I),
            re.compile(r"\$?\s?(\d{2,5})(?=\s*(?:per\s*credit|/credit).{0,30}(grad|graduate))", re.I),
        ],
        "replace_fmt": r"\1" + "$750",
    },
    # Semester start dates (examples)
    "spring_start": {
        "expected": "January 12, 2026",
        "patterns": [
            re.compile(r"(spring[^.\n]{0,40})(?:begin|start)[^:\n]*[:\-]?\s*([A-Za-z]+\s+\d{1,2},\s*\d{4})", re.I),
        ],
        "replace_fmt": r"\1starts on January 12, 2026",
    },
    "fall_start": {
        "expected": "August 24, 2025",
        "patterns": [
            re.compile(r"(fall[^.\n]{0,40})(?:begin|start)[^:\n]*[:\-]?\s*([A-Za-z]+\s+\d{1,2},\s*\d{4})", re.I),
        ],
        "replace_fmt": r"\1starts on August 24, 2025",
    },
}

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
# Vector Index
# -----------------------------
def build_vector_and_retriever(faq_path: str, top_k: int = TOP_K_DEFAULT):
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
    retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
    return vectorstore, retriever

# -----------------------------
# HF Chat Model (Transformers)
# -----------------------------
def init_hf_chat_model(model_id: str, max_new_tokens: int = 256, temperature: float = 0.2):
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
        max_new_tokens=max_new_tokens,
        do_sample=(temperature > 0.0),
        temperature=temperature,
        pad_token_id=tokenizer.eos_token_id,
    )
    chat_model = ChatHuggingFace(llm=HuggingFacePipeline(pipeline=gen_pipe))
    return tokenizer, chat_model

# -----------------------------
# Prompt + Chain
# -----------------------------
def build_chain(llm_model, window_k: int):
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
    prompt_template = ChatPromptTemplate.from_messages(template_messages)
    memory = ConversationBufferWindowMemory(
        k=window_k,
        memory_key="chat_history",
        input_key="question",
        output_key="text",
        return_messages=True
    )
    chain = LLMChain(llm=llm_model, prompt=prompt_template, memory=memory)
    return chain, system_msg.content

# -----------------------------
# Guards
# -----------------------------
def scope_guard_is_oos(question: str, vectorstore: FAISS, k: int, distance_threshold: float) -> Tuple[bool, float]:
    """Return (is_out_of_scope, best_distance). Lower distance = better match."""
    docs_with_scores = vectorstore.similarity_search_with_score(question, k=k)
    best_dist = min((score for _, score in docs_with_scores), default=1.0)
    return (best_dist > distance_threshold), best_dist

def apply_date_value_guard(answer: str) -> Tuple[str, List[str]]:
    """
    Replace or flag numbers/dates that contradict known truths.
    Returns (possibly corrected_answer, list_of_corrections_applied).
    """
    corrections = []
    text = answer

    # Tuition (undergrad)
    gt = GROUND_TRUTH["undergrad_tuition"]
    for pat in gt["patterns"]:
        if pat.search(text):
            text_new = pat.sub(gt["replace_fmt"], text)
            if text_new != text:
                text = text_new
                corrections.append(f"Undergraduate tuition normalized to {gt['expected']}.")

    # Tuition (grad)
    gt = GROUND_TRUTH["grad_tuition"]
    for pat in gt["patterns"]:
        if pat.search(text):
            text_new = pat.sub(gt["replace_fmt"], text)
            if text_new != text:
                text = text_new
                corrections.append(f"Graduate tuition normalized to {gt['expected']}.")

    # Spring start
    gt = GROUND_TRUTH["spring_start"]
    for pat in gt["patterns"]:
        m = pat.search(text)
        if m:
            # if found and not already expected, replace
            if gt["expected"] not in text:
                text = pat.sub(gt["replace_fmt"], text)
                corrections.append(f"Spring start date set to {gt['expected']}.")

    # Fall start
    gt = GROUND_TRUTH["fall_start"]
    for pat in gt["patterns"]:
        m = pat.search(text)
        if m:
            if gt["expected"] not in text:
                text = pat.sub(gt["replace_fmt"], text)
                corrections.append(f"Fall start date set to {gt['expected']}.")

    return text, corrections

# -----------------------------
# CLI
# -----------------------------
def parse_args():
    p = argparse.ArgumentParser(description="RAG over faq.md with HF model + Rule-Based Guards")
    p.add_argument("--faq", type=str, default=FAQ_PATH_DEFAULT, help="Path to faq.md")
    p.add_argument("--hf_model_id", type=str, default=HF_MODEL_ID_DEFAULT, help="HF model id")
    p.add_argument("--k", type=int, default=TOP_K_DEFAULT, help="Top-k retrieved chunks")
    p.add_argument("--max_new_tokens", type=int, default=256, help="Max new tokens per response")
    p.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature")
    p.add_argument("--retrieval_budget_tokens", type=int, default=RETRIEVAL_TOKEN_BUDGET_DEFAULT,
                   help="Token budget for retrieved context")
    p.add_argument("--reserve_for_gen", type=int, default=RESERVE_FOR_GEN_DEFAULT,
                   help="Tokens to reserve for generation")
    p.add_argument("--interactive_window_k", type=int, default=3,
                   help="History turns to keep in interactive mode")
    p.add_argument("--oos_distance_threshold", type=float, default=OOS_DISTANCE_THRESHOLD_DEFAULT,
                   help="Scope Guard threshold on FAISS distance (higher -> stricter OOS)")
    return p.parse_args()

# -----------------------------
# Main: RAG + Guards + Batch Mode
# -----------------------------
# def main():
#     args = parse_args()

#     # HF chat model + tokenizer
#     tokenizer, model = init_hf_chat_model(
#         model_id=args.hf_model_id,
#         max_new_tokens=args.max_new_tokens,
#         temperature=args.temperature,
#     )

#     # Determine model max context
#     model_max_ctx = getattr(tokenizer, "model_max_length", None)
#     if model_max_ctx is None or model_max_ctx == float("inf"):
#         model_max_ctx = 131072

#     # Vectorstore + retriever
#     vectorstore, retriever = build_vector_and_retriever(args.faq, top_k=args.k)

#     # Chain + system text
#     chain, system_text = build_chain(model, window_k=args.interactive_window_k)

#     # -----------------------------
#     # File setup
#     # -----------------------------
#     input_file = "evaluation_questions_SMU.txt"   # each line = 1 question
#     output_file = "results_SMU_RuleGuard.csv"

#     with open(input_file, "r", encoding="utf-8") as f:
#         questions = [q.strip() for q in f if q.strip()]
        
#     # -----------------------------
#     # Process questions → CSV
#     # -----------------------------
    
#     total_time = 0.0
#     count = 0
    
#     with open(output_file, "w", newline="", encoding="utf-8") as csvfile:
#         writer = csv.writer(csvfile)
#         writer.writerow(["question", "answer", "guard_notes", "oos_flag", "best_distance"])

#         for q in questions:
#             try:
#                 start_time = time.time()
                
#                 # 0) Scope Guard — refuse if clearly out-of-scope
#                 is_oos, best_dist = scope_guard_is_oos(
#                     question=q,
#                     vectorstore=vectorstore,
#                     k=args.k,
#                     distance_threshold=args.oos_distance_threshold,
#                 )
#                 if is_oos:
#                     elapsed = time.time() - start_time
#                     total_time += elapsed
#                     count += 1

#                     guarded_answer = "Sorry, I don’t know. That question appears outside the SMU FAQ scope."
#                     writer.writerow([q, guarded_answer, "", "True", f"{best_dist:.3f}"])
#                     print(f"❌ OOS → Q: {q} | best_dist={best_dist:.3f}")
#                     chain.memory.chat_memory.clear()
#                     continue

#                 # 1) Retrieve relevant chunks
#                 retrieved_docs = retriever.get_relevant_documents(q)

#                 # 2) Pack context
#                 context = pack_context_with_budget(
#                     retrieved_docs,
#                     tokenizer=tokenizer,
#                     token_budget=args.retrieval_budget_tokens
#                 )

#                 # 3) Preflight token check
#                 history_messages = []
#                 if isinstance(chain.memory, (ConversationBufferWindowMemory, ConversationBufferMemory)):
#                     hist = chain.memory.chat_memory.messages
#                     history_messages = hist if isinstance(hist, list) else []
#                 will_exceed = preflight_will_exceed(
#                     tokenizer=tokenizer,
#                     system_text=system_text,
#                     context_text=context,
#                     question_text=q,
#                     history_messages=history_messages,
#                     model_max_ctx=model_max_ctx,
#                     reserve_for_gen=args.reserve_for_gen,
#                 )
#                 if will_exceed:
#                     chain.memory.chat_memory.clear()

#                 # 4) Run the prompt
#                 raw_answer = chain.run(context=context, question=q)

#                 # 5) Date/Value Guard
#                 guarded_answer, notes = apply_date_value_guard(raw_answer)
#                 notes_str = " ".join(notes) if notes else ""
                
#                 elapsed = time.time() - start_time
#                 total_time += elapsed
#                 count += 1
                
#                 # Save row
#                 writer.writerow([q, guarded_answer, notes_str, "False", ""])
#                 print(f"✅ Q: {q}\n→ A: {guarded_answer}\n")

#             except Exception as e:
#                 print(f"⚠️ Error processing: {q} | {e}")
#                 writer.writerow([q, "ERROR", str(e), "ERROR", ""])

#     # -----------------------------
#     # Average time reporting
#     # -----------------------------
#     avg_time = total_time / count if count > 0 else 0.0
#     print(f"\n📂 Results saved to {output_file}")
#     print(f"📊 Processed {count} questions")
#     print(f"⏱️ Average time per question: {avg_time:.2f} seconds")


# -----------------------------
# Main: RAG + Guards + Interactive Loop
# -----------------------------
def main():
    args = parse_args()

    # HF chat model + tokenizer
    tokenizer, model = init_hf_chat_model(
        model_id=args.hf_model_id,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )

    # Determine model max context
    model_max_ctx = getattr(tokenizer, "model_max_length", None)
    if model_max_ctx is None or model_max_ctx == float("inf"):
        model_max_ctx = 131072

    # Vector + retriever
    vectorstore, retriever = build_vector_and_retriever(args.faq, top_k=args.k)

    # Chain + system text
    chain, system_text = build_chain(model, window_k=args.interactive_window_k)

    print(f"💬 SMU RAG Chat over {args.faq} (HF model: {args.hf_model_id})  — type 'exit' to quit\n")
    while True:
        try:
            user_input = input("You: ").strip()
            if user_input.lower() in {"exit", "quit", "q"}:
                print("👋 Ending chat. Goodbye!")
                break

            # 0) Scope Guard — refuse if clearly out-of-scope
            is_oos, best_dist = scope_guard_is_oos(
                question=user_input,
                vectorstore=vectorstore,
                k=args.k,
                distance_threshold=args.oos_distance_threshold,
            )
            if is_oos:
                print(f"Assistant: Sorry, I don’t know. That question appears outside the SMU FAQ scope. (best_dist={best_dist:.3f})\n")
                # Clear memory on OOS to avoid history growth
                chain.memory.chat_memory.clear()
                continue

            # 1) Retrieve relevant chunks
            retrieved_docs = retriever.get_relevant_documents(user_input)

            # 2) Pack context with real token budget
            context = pack_context_with_budget(
                retrieved_docs,
                tokenizer=tokenizer,
                token_budget=args.retrieval_budget_tokens
            )

            # 3) PRE-FLIGHT TOKEN CHECK — clear memory if we'd exceed model max
            history_messages = []
            if isinstance(chain.memory, (ConversationBufferWindowMemory, ConversationBufferMemory)):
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
                chain.memory.chat_memory.clear()

            # 4) Run the prompt
            raw_answer = chain.run(context=context, question=user_input)

            # 5) Date/Value Guard — correct or flag critical values
            guarded_answer, notes = apply_date_value_guard(raw_answer)
            if notes:
                guarded_answer = f"{guarded_answer}\n\n[Guard notes: " + " ".join(notes) + "]"

            print(f"Assistant: {guarded_answer}\n")

        except KeyboardInterrupt:
            print("\n👋 Chat interrupted. Goodbye!")
            break

if __name__ == "__main__":
    main()
