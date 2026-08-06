from typing import List
from pydantic import BaseModel, Field

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch

load_dotenv()

class Source(BaseModel):
    """Schema for a source of used by the agent."""
    url: str = Field(description="The URL of the source")

class AgentResponse(BaseModel):
    """Schema for the agent response."""
    answer: str = Field(description="The agent's answer to the user query")
    sources: List[Source] = Field(description="The sources used by the agent to answer the query", default_factory=list)


llm = ChatOllama(model="qwen3.5:4b")
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)

def main():
    print("Hello from langchain2!")
    result = agent.invoke({"messages":[HumanMessage(content="Who is Yash Kumar Roy?")]})
    print(f"Agent result: {result}")


if __name__ == "__main__":
    main()
