import os


def get_llm():
    """Pick the chat model from LLM_PROVIDER: anthropic (default), openai or ollama."""
    provider = os.getenv("LLM_PROVIDER", "anthropic").lower()

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=os.getenv("LLM_MODEL", "claude-sonnet-5-5"), temperature=0, max_tokens=1024)
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=os.getenv("LLM_MODEL", "gpt-4o-mini"), temperature=0)
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=os.getenv("LLM_MODEL", "llama3.1"), temperature=0)

    raise ValueError(f"Unknown LLM_PROVIDER '{provider}'. Use anthropic, openai or ollama.")
