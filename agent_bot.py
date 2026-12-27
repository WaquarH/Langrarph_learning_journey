from typing import TypedDict , List
from langgraph.graph import StateGraph,START,END
from langchain_core.messages import HumanMessage #Message type for human input to the agent
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv #used to store secret stuff like API keys in a .env file
import os

load_dotenv()

class AgentState(TypedDict):
    messages: List[HumanMessage]

llm = ChatOpenAI(
    model="openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)

def process(state: AgentState)-> AgentState:
    response = llm.invoke(state["messages"])
    print(f"\nAI: {response.content}")
    return state

graph = StateGraph(AgentState)
graph.add_node("process", process)
graph.add_edge(START, "process")
graph.add_edge("process", END)

agent =graph.compile()

user_input = input("You Enter Something: ")

while user_input.lower() != "exit":
    agent.invoke({"messages":[HumanMessage(content=user_input)]})
    user_input = input("You Enter Something: ")
