#To handle the memory of the agent, we will use a memory agent. This agent will store the conversation history and allow the agent to recall previous messages. This is useful for maintaining context in a conversation.

import os
from typing import TypedDict, List , Union
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

class MemoryAgentState(TypedDict):
    messages: List[Union[HumanMessage, AIMessage]]

#HumanMessage is a message type for human input to the agent,
#  and AIMessage is a message type for AI output from the agent. 
# The messages list will store both types of messages.

llm = ChatOpenAI(
    model="openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",)

def process(state: MemoryAgentState) -> MemoryAgentState:
    """This node will process the messages in the state and 
    generate a response using the LLM."""

    response = llm.invoke(state["messages"])
    print(f"\nAI: {response.content}")
    # Append the AI's response to the messages list
    state["messages"].append(AIMessage(content=response.content))
    print("Current State Messages:" + str(state["messages"]))
    return state

graph = StateGraph(MemoryAgentState)
graph.add_node("process", process)
graph.add_edge(START, "process")
graph.add_edge("process", END)

agent = graph.compile()

conversation_history = []
user_input = input("You Enter Something: ")

while user_input.lower() != "exit":
    # Append the user's input to the conversation history
    conversation_history.append(HumanMessage(content=user_input))
    agent.invoke({"messages": conversation_history})
    user_input = input("You Enter Something: ")