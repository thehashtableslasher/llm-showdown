#!/usr/bin/env python3

from langchain.tools import tool, ToolRuntime
from langgraph.types import Command
from typing_extensions import Literal

from ._common import test_recreate_andes, ToolCallerNode

@tool
def add_trip(kind: Literal["GENROU", "PQ", "Line"], device: str, ttrip: float, runtime: ToolRuntime) -> Command:
    '''
    Add a device trip to the loaded model.
    
    Parameters:
    * kind: The specific kind of trip to add to the model. Valid options are:
      - GENROU: used to add a generator trip
      - PQ: used to add load shedding
      - Line: used to add a transformer trip
    * device: The device ID to add the trip to.
    * ttrip: The time (seconds) at which the selected device is tripped.
    '''
    
    if "ss_steps" not in runtime.state:
        raise ToolException("No model is loaded (run load_model first)")
        
    #if bus not in getattr(ss, kind).idx.v:
    #    raise ToolException("Device ID \"{}\" is not present in the model (valid device IDs for {} are \"{}\")".format(device, kind, "\", \"".join(getattr(ss, kind).idx.v)))
        
    ss_steps = runtime.state["ss_steps"] + [{
        "func": "add",
        "args": ["Toggle"],
        "kwargs": {"model": kind, "dev": device, "t": ttrip}
    }]
    
    return test_recreate_andes(ss_steps, runtime)

class AddTripNode(ToolCallerNode):
    TOOLS = [add_trip]
    SYSTEM_MESSAGE = '''
    Use the `add_trip' tool to add a device trip in the given device and at the given time, according to the most recent messages in the conversation history.
    '''
