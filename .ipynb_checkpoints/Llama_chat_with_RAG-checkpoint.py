# --- RAG + Terminal Chat over faq.md with Llama 2 (llama.cpp) ---
# Dependencies you'll need (typical installs):
#   pip install langchain langchain-community langchain-huggingface faiss-cpu sentence-transformers
# (faiss-gpu if you have GPU-enabled FAISS)

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # keep tokenizer warnings quiet

from os.path import expanduser, exists

from langchain.chains import LLMChain
from langchain.memory import ConversationBufferMemory
from langchain_experimental.chat_models import Llama2Chat
from langchain_community.llms import LlamaCpp

from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_core.messages import SystemMessage
from langchain_core.prompts.chat import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    MessagesPlaceholder,
)


# -----------------------------
# Config
# -----------------------------
FAQ_PATH = "faq.md"  # your custom dataset
MODEL_PATH = expanduser("../Models/llama-2-7b-chat.Q4_0.gguf")  # your llama.cpp gguf
TOP_K = 3  # number of chunks to retrieve per query
CHUNK_SIZE = 400
CHUNK_OVERLAP = 60

# How many tokens to reserve for retrieved context (rough estimate using word count)
# With n_ctx=4096 and max_tokens=256, leave ~700 tokens for system+history+prompt formatting.
RETRIEVAL_TOKEN_BUDGET = 3000  # adjust if needed

def estimate_tokens(txt: str) -> int:
    # crude heuristic: ~1 token ≈ 4 characters or ~0.75 words; use words here
    return max(1, int(len(txt.split())))

def pack_context_with_budget(docs, token_budget=RETRIEVAL_TOKEN_BUDGET):
    selected = []
    used = 0
    for i, d in enumerate(docs, 1):
        t = estimate_tokens(d.page_content)
        if used + t > token_budget:
            break
        selected.append(f"[Chunk {i}]\n{d.page_content.strip()}")
        used += t
    return "\n\n".join(selected)
    
# -----------------------------
# Build / Load Vector Index
# -----------------------------
def build_retriever(faq_path: str, top_k: int = TOP_K):
    if not exists(faq_path):
        raise FileNotFoundError(f"Could not find {faq_path}. Make sure the file is in this directory.")

    # 1) Load docs
    loader = TextLoader(faq_path, encoding="utf-8")
    docs = loader.load()

    # 2) Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n## ", "\n# ", "\n\n", "\n", " "],
    )
    chunks = splitter.split_documents(docs)

    # 3) Embeddings + FAISS vector store
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": top_k})


def format_context(docs):
    # Keep it compact and faithful to source
    parts = []
    for i, d in enumerate(docs, start=1):
        parts.append(f"[Chunk {i}]\n{d.page_content.strip()}")
    return "\n\n".join(parts)


# -----------------------------
# Prompt + Chain
# -----------------------------
def build_chain(llm_model):
    # System instruction enforces grounded answers
    system_msg = SystemMessage(
        content=(
            "You are a helpful SMU assistant. Use ONLY the provided context to answer.\n"
            "If the answer is not in the context, say \"I don’t see that in the SMU FAQ.\" "
            "Be concise and keep numbers/dates exactly as shown in the context."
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

    # ✅ Tell memory which field is the human input and which is the model output
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        input_key="question",   # <-- important
        output_key="text",      # <-- LLMChain default output key is "text"
        return_messages=True
    )

    return LLMChain(llm=llm_model, prompt=prompt_template, memory=memory)  

# -----------------------------
# Main: RAG + Interactive Loop
# -----------------------------
def main():
    # -- LlamaCpp init: increase context window and cap generation length
    llm_raw = LlamaCpp(
        model_path=MODEL_PATH,
        n_ctx=4096,          # << crucial: expand context window
        max_tokens=256,      # << cap generation to avoid overshooting
        # n_threads= None,     # or set explicitly, e.g., 8
        # n_gpu_layers=0,      # adjust if you offload layers to GPU
        streaming=False,
    )
    
    model = Llama2Chat(llm=llm_raw)
    
    # Build retriever from faq.md
    retriever = build_retriever(FAQ_PATH)

    # Build LLMChain with RAG-aware prompt
    chain = build_chain(model)

    print("💬 SMU RAG Chat over faq.md (type 'exit' to quit)\n")
    while True:
        try:
            user_input = input("You: ").strip()
            if user_input.lower() in {"exit", "quit", "q"}:
                print("👋 Ending chat. Goodbye!")
                break

            # 1) Retrieve relevant chunks
            retrieved_docs = retriever.get_relevant_documents(user_input)

            # 2) Pack context
            context = pack_context_with_budget(retrieved_docs, RETRIEVAL_TOKEN_BUDGET)

            # 3) Run the grounded prompt
            response = chain.run(context=context, question=user_input)

            print(f"Assistant: {response}\n")

        except KeyboardInterrupt:
            print("\n👋 Chat interrupted. Goodbye!")
            break


if __name__ == "__main__":
    main()
