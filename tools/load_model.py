#!/usr/bin/env python3

import json
from dataclasses import dataclass

import andes
from langchain.tools import tool, ToolRuntime
from langgraph.types import Command
from langchain.messages import ToolMessage

from ._common import *

@tool
def load_model(filename: str, test_case: bool, runtime: ToolRuntime[AgentContext]) -> Command:
    '''
    Load a model in a specified path.
    
    Parameters:
    * filename: The file containing the saved dataframes for the model.
    * test_case: True if the model is a premade test case (this should be considered the default behavior), false otherwise.
    '''
    
    ss_steps = [{
        "func": "load",
        "args": [andes.get_case(filename) if test_case else filename],
        "kwargs": {"setup": False}
    }]
    
    return test_recreate_andes(ss_steps, runtime)
    
class LoadModelNode(ToolCallerNode):
    TOOLS = [load_model]
    SYSTEM_MESSAGE = """
    Use the `load_model' tool to load an ANDES model, according to the most recent messages in the conversation history.
    """
