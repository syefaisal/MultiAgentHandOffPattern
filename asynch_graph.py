import asyncio
import typing
import os
from dotenv import load_dotenv
from typing import Annotated, Literal
from pydantic import BaseModel, Field
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import tool
from langchain_anthropic import ChatAnthropic
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

# Import Async PostgreSQL Checkpointer components
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool # Non-blocking connection pool
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver # Asynchronous checkpointer
load_dotenv(".env")
reasoning_model_name = os.getenv("REASONING_MODEL_NAME")
llm = ChatAnthropic(model=reasoning_model_name, temperature=0)

# ==========================================
# 1. State & Tool Payload Schemas
# ==========================================
class TechnicalTransferPayload(BaseModel):
    issue_category: Literal["api_error", "hardware", "webhook_timeout", "other"] = Field(
        description="The classified technical category of the problem."
    )
    urgency: Literal["low", "medium", "high"] = Field(
        description="The priority classification based on customer sentiment."
    )
    technical_summary: str = Field(
        description="A concise summary of the technical hurdles encountered."
    )

class AgentState(typing.TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    active_agent: str
    pending_transfer_payload: typing.Optional[dict]

# ==========================================
# 2. Asynchronous Handoff Tool
# ==========================================
@tool(args_schema=TechnicalTransferPayload)
def transfer_to_technical_support(issue_category: str, urgency: str, technical_summary: str) -> Command:
    """Use this tool when the user asks technical, software, API, or webhook setup questions."""
    # CHANGED: Removed 'async def' to ensure .func is natively populated by LangChain
    payload = {
        "issue_category": issue_category,
        "urgency": urgency,
        "technical_summary": technical_summary
    }
    return Command(
        goto="human_review_gate",
        update={
            "pending_transfer_payload": payload,
            "messages": [AIMessage(content=f"[System]: Initiating handoff request ({issue_category} - Urgency: {urgency}).")]
        }
    )


# ==========================================
# 1. Stable Synchronous Node Configuration
# ==========================================
# Keep the LLM instance async-compatible, but run the nodes synchronously 
# to keep ContextVars perfectly bound on Python 3.9.
# llm = ChatAnthropic(model="claude-3-5-sonnet-20241022", temperature=0)

def billing_agent_node(state: AgentState) -> Command:
    system_prompt = (
        "You are an expert Billing Support Agent. Handle orders and invoices. "
        "If the customer asks technical questions, you MUST call 'transfer_to_technical_support' "
        "and fill out all requested payload arguments accurately based on user context."
    )
    messages = [{"role": "system", "content": system_prompt}] + state["messages"]
    llm_with_tools = llm.bind_tools([transfer_to_technical_support])
    
    # Use standard .invoke()
    response = llm_with_tools.invoke(messages)
    
    if response.tool_calls:
        for tool_call in response.tool_calls:
            if tool_call["name"] == "transfer_to_technical_support":
                tool_args = tool_call["args"]
                # This works perfectly now because transfer_to_technical_support is a standard def
                return transfer_to_technical_support.func(
                    issue_category=tool_args.get("issue_category"),
                    urgency=tool_args.get("urgency"),
                    technical_summary=tool_args.get("technical_summary")
                )
                
    return Command(update={"messages": [response]})

async def human_review_gate(state: AgentState) -> Command:
    payload = state.get("pending_transfer_payload")

    # Must be async: under astream(), sync nodes run in a thread pool where the
    # runnable-config ContextVar isn't bound, so interrupt()/get_config() would fail.
    human_decision = interrupt({
        "instruction": "Verify and approve this cross-agent technical handoff request.",
        "metadata_to_review": payload
    })
    
    if human_decision.get("action") == "approve":
        return Command(
            goto="tech_agent",
            update={
                "active_agent": "tech_agent",
                "pending_transfer_payload": None,
                "messages": [AIMessage(content="[System]: Handoff approved by supervisor. Connecting to Tech...")]
            }
        )
    else:
        feedback = human_decision.get("feedback", "Handoff rejected by human supervisor.")
        return Command(
            goto="billing_agent",
            update={
                "pending_transfer_payload": None,
                "messages": [AIMessage(content=f"[System]: Handoff Denied. Reason: {feedback}")]
            }
        )

def tech_agent_node(state: AgentState) -> Command:
    system_prompt = "You are an expert Technical Support Engineer. Resolve application error codes."
    messages = [{"role": "system", "content": system_prompt}] + state["messages"]
    response = llm.invoke(messages)
    return Command(update={"messages": [response]})

# ==========================================
# 2. Graph Construction (Remains Identical)
# ==========================================
workflow = StateGraph(AgentState)
workflow.add_node("billing_agent", billing_agent_node)
workflow.add_node("human_review_gate", human_review_gate)
workflow.add_node("tech_agent", tech_agent_node)
workflow.add_edge(START, "billing_agent")