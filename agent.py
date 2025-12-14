import os
from typing import TypedDict, List
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END

# --- SETUP ---
api_key = os.environ.get("GEMINI_API_KEY")
model = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=api_key)

# --- 1. THE STATE (Memory) ---
# We define a dictionary to hold our conversation history.
class AgentState(TypedDict):
    messages: List[str]

# --- 2. THE NODE (Action) ---
# This function looks at the state, asks Gemini, and updates the state.
def call_gemini(state: AgentState):
    print("🤖 Agency is thinking...")
    messages = state['messages']
    response = model.invoke(messages)
    # We return the new list of messages (old messages + new AI response)
    return {"messages": messages + [response.content]}

# --- 3. THE GRAPH (Workflow) ---
workflow = StateGraph(AgentState)

workflow.add_node("chatbot", call_gemini) # Add our action node
workflow.set_entry_point("chatbot")       # Start at this node
workflow.add_edge("chatbot", END)         # Stop after this node

# Compile the graph into a runnable app
app = workflow.compile()

# --- RUN IT ---
print("Sending 'Hello' to the agent...")
initial_state = {"messages": ["Hello, I am learning to build AI agents!"]}
result = app.invoke(initial_state)

print("\nResult:")
print(result["messages"][-1])