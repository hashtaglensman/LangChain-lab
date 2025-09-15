from langchain.chains import LLMChain
from langchain.memory import ConversationBufferMemory
from langchain_experimental.chat_models import Llama2Chat
from os.path import expanduser
from langchain_community.llms import LlamaCpp
from langchain_core.messages import SystemMessage
from langchain_core.prompts.chat import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    MessagesPlaceholder,
)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
# HF_TOKEN = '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'


template_messages = [
    SystemMessage(content="You are a helpful assistant."),
    MessagesPlaceholder(variable_name="chat_history"),
    HumanMessagePromptTemplate.from_template("{text}"),
]
prompt_template = ChatPromptTemplate.from_messages(template_messages)

from os.path import expanduser

from langchain_community.llms import LlamaCpp

model_path = expanduser("Models/llama-2-7b-chat.Q4_0.gguf")

llm = LlamaCpp(
    model_path=model_path,
    streaming=False,
)

def main():
    model = Llama2Chat(llm=llm)
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    chain = LLMChain(llm=model, prompt=prompt_template, memory=memory)

    print("💬 SMU Assistant Chat (type 'exit' to quit)\n")
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit", "q"]:
            print("👋 Ending chat. Goodbye!")
            break

        response = chain.run(text=user_input)
        print(f"Assistant: {response}\n")

if __name__ == "__main__":
    main()