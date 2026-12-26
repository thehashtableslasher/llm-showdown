#!/usr/bin/env python3

import copy
import uuid

import andes
from langchain_core.runnables import RunnableLambda
from langchain.messages import AIMessage
from langchain.tools import tool, ToolException, ToolRuntime
from typing_extensions import TypedDict, Literal, Optional

from ._common import recreate_andes

class PFlowGeneratorResult(TypedDict):
    gen_id: str
    gen_type: Literal["PV", "Slack"]
    active_power: float
    reactive_power: float

class PFlowLineResult(TypedDict):
    line_id: str
    other_bus_id: str
    other_bus_power: float

class PFlowResult(TypedDict):
    bus_id: str
    bus_voltage: float
    bus_angle: float
    
    pv_generators: Optional[list[PFlowGeneratorResult]]
    slack_generators: Optional[list[PFlowGeneratorResult]]
    
    lines: Optional[list[PFlowLineResult]]

@tool
def run_pflow(runtime: ToolRuntime) -> list[PFlowResult]:
    '''
    Run a power flow simulation on the model.
    '''
    
    if "ss_steps" not in runtime.state:
        raise ToolException("No model is loaded (run load_model first)")
        
    ss = recreate_andes(runtime.state["ss_steps"])
        
    print(ss)
    #ss = copy.deepcopy(ss)
    ss.setup()
    ss.PFlow.run()
    
    results = []
    
    for id, v, a in zip(ss.Bus.idx.v, ss.Bus.v.v, ss.Bus.a.v):
        subresult = {"bus_id": str(id), "bus_voltage": v, "bus_angle": a}
        
        connected = ss.find_connected("Bus", id)
        
        if "PV" in connected:
            pv_generators = []
            
            for i in connected["PV"]:
                p = ss.PV.get("p", i)
                q = ss.PV.get("q", i)
                pv_generators.append({"gen_id": i, "gen_type": "PV", "active_power": p, "reactive_power": q})
                
            subresult["pv_generators"] = pv_generators
        
        if "Slack" in connected:
            slack_generators = []
            
            for i in connected["Slack"]:
                p = ss.Slack.get("p", i)
                q = ss.Slack.get("q", i)
                slack_generators.append({"gen_id": i, "gen_type": "Slack", "active_power": p, "reactive_power": q})
                
            subresult["slack_generators"] = slack_generators
            
        if "Line" in connected:
            lines = []
            
            for i in connected["Line"]:
                from_bus_id = ss.Line.get("bus1", i)
                to_bus_id = ss.Line.get("bus2", i)
                from_bus_power = ss.Line.get("a1", i)
                to_bus_power = ss.Line.get("a2", i)
                
                if id == from_bus_id:
                    lines.append({"line_id": str(i), "other_bus_id": to_bus_id, "other_bus_power": from_bus_power})
                else:
                    lines.append({"line_id": str(i), "other_bus_id": from_bus_id, "other_bus_power": to_bus_power})
            
            subresult["lines"] = lines
        
        results.append(subresult)
                    
    return results 
    
class RunPFlowNode(RunnableLambda):
    def __init__(self):
        super().__init__(lambda _: {"messages": [AIMessage(content="", tool_calls=[{"name": "run_pflow", "args": {}, "id": str(uuid.uuid4())}])]})
