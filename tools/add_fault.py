#!/usr/bin/env python3

from langchain.tools import tool, ToolException, ToolRuntime
from langgraph.types import Command

from ._common import test_recreate_andes, ToolCallerNode

@tool
def add_fault(bus: int, tfault: float, tclear: float, runtime: ToolRuntime) -> Command:
    '''
    Add a bus fault to the loaded model.
    
    Parameters:
    * bus: The ID of the bus to trigger a fault on.
    * tfault: The time (seconds) at which the fault is triggered.
    * tclear: The time (seconds) at which the fault is resolved.
    '''

    ss = runtime.state.get("ss")
    
    if ss is None:
        raise ToolException("No model is loaded")
    
    #if bus not in ss.Bus.idx.v:
    #    raise ToolException("Bus ID \"{}\" is not present in the model (valid bus IDs are \"{}\")".format(bus, "\", \"".join(ss.Bus.idx.v)))
        
        
    ss_steps = runtime.state["ss_steps"] + [{
        "func": "add",
        "args": ["Fault"],
        "kwargs": {"bus": bus, "tf": tfault, "tc": tclear}
    }]
    
    return test_recreate_andes(ss_steps, runtime)

class AddFaultNode(ToolCallerNode):
    TOOLS = [add_fault]
    SYSTEM_MESSAGE = """
    Use the `add_fault' tool to add a fault in the given bus and at the given times, according to the most recent messages in the conversation history.
    """
