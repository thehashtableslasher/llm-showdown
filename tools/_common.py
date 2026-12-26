#!/usr/bin/env python3

from dataclasses import dataclass

import andes
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.types import Command
from typing_extensions import Literal, Optional, TypedDict

from ._common import *

@dataclass
class AgentContext:
    model: BaseChatModel

def recreate_andes(ss_steps):
    ss = getattr(andes, ss_steps[0]["func"])(*ss_steps[0].get("args", []), **ss_steps[0].get("kwargs", {}))
    
    for step in ss_steps[1:]:
        getattr(ss, step["func"])(*step.get("args", []), **step.get("kwargs", {}))
        
    return ss

def test_recreate_andes(ss_steps, runtime):
    update = {}
    
    try:
        ss = recreate_andes(ss_steps)
    except Exception as err:
        update["messages"] = [ToolMessage(
            status="error",
            content=err,
            tool_call_id=runtime.tool_call_id
        )]
    else:
        update["ss_steps"] = ss_steps
        update["messages"] = [ToolMessage(
            status="success",
            content=ss,
            tool_call_id=runtime.tool_call_id
        )]
        
    return Command(update=update)

class ToolCallerNode(Runnable):
    def __init__(self, llm):
        super().__init__()
        self._llm = llm.bind_tools(type(self).TOOLS)

    def invoke(self, state, context):
        messages = [SystemMessage(content=type(self).SYSTEM_MESSAGE)] + state["messages"]
    
        while True:
            message = self._llm.invoke(messages)
            
            if message.tool_calls:
                return {"messages": [message]}
                
            if state.get("debug"):
                print("GOT AN INVALID RESPONSE", message)
                
            messages.extend([
                message,
                HumanMessage(content="That was an invalid response. You must make at least one tool call. Please follow your system prompt more closely and try again.")
            ])

    async def ainvoke(self, state, context):
        messages = [SystemMessage(content=type(self).SYSTEM_MESSAGE)] + state["messages"]
    
        while True:
            message = await self._llm.ainvoke(messages)
            
            if message.tool_calls:
                return {"messages": [message]}
                
            if state.get("debug"):
                print("GOT AN INVALID RESPONSE", message)
                
            messages.extend([
                message,
                HumanMessage(content="That was an invalid response. You must make at least one tool call. Please follow your system prompt more closely and try again.")
            ])
