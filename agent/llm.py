import asyncio
import os

import openai
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()


def get_model() -> ChatOpenAI:
    """Fail fast: explicit timeout and no hidden retries."""
    return ChatOpenAI(
        model=os.environ["MODEL"],
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ["OPENAI_BASE_URL"],
        timeout=40,
        max_retries=0,
        temperature=0,
    )


async def invoke_with_retry(agent, inputs, config, retries=3, wait=30):
    """Retry only on provider rate limits (429), with growing waits."""
    for attempt in range(1, retries + 1):
        try:
            return await agent.ainvoke(inputs, config=config)
        except openai.RateLimitError:
            if attempt == retries:
                raise
            delay = wait * attempt
            print(f"[rate limit] waiting {delay}s before retry {attempt + 1}/{retries} ...")
            await asyncio.sleep(delay)
