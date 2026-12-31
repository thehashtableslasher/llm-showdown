#!/usr/bin/env python3

from io import BytesIO
import uuid

import andes
from langchain_community.document_loaders.parsers import LLMImageBlobParser
from langchain_core.documents.base import Blob
from langchain_core.runnables import RunnableLambda
from langchain.messages import AIMessage
from langchain.tools import tool, ToolException, ToolRuntime
import matplotlib
import pandas as pd
from typing_extensions import TypedDict

from ._common import *

class TDSResultA(TypedDict):
    generator_speed_desc: str
    bus_voltage_desc: str

@tool
def run_tds_a(time: float, runtime: ToolRuntime[AgentContext]) -> TDSResultA:
    '''
    Run a time-domain simulation on the model.
    '''
    
    matplotlib.use("Agg")
    
    if "ss_steps" not in runtime.state:
        raise ToolException("No model is loaded (run load_model first)")
        
    ss = recreate_andes(runtime.state["ss_steps"])

    ss.setup()
    ss.PFlow.run()
    ss.TDS.config.tf = time
    ss.TDS.run()
    
    parser = LLMImageBlobParser(model=runtime.context.model, prompt="Describe the following chart of a power grid time-domain simulation in detail. Make note of any cusps.")
    ret = {}
    
    figimg = BytesIO()
    ax, *_ = ss.TDS.plot(ss.GENROU.omega, title="Generator speeds over time", ylabel='Generator Speed [pu]')
    ax.figure.savefig(figimg, format="png")
    blob = Blob.from_data(data=figimg.getvalue(), mime_type="image/png")
    ret["generator_speed_desc"] = "".join(doc.page_content for doc in parser.parse(blob))
    
    figimg = BytesIO()
    ax, *_ = ss.TDS.plt.plot(ss.Bus.v, title="Bus voltages over time", ylabel='Bus Voltage [%]')
    ax.figure.savefig(figimg, format="png")
    blob = Blob.from_data(data=figimg.getvalue(), mime_type="image/png")
    ret["bus_voltage_desc"] = "".join(doc.page_content for doc in parser.parse(blob))
    
    return ret

@tool
def run_tds_b(time: float, runtime: ToolRuntime[AgentContext]) -> str:
    '''
    Run a time-domain simulation on the model.
    '''
    
    matplotlib.use("Agg")
    
    if "ss_steps" not in runtime.state:
        raise ToolException("No model is loaded (run load_model first)")
        
    ss = recreate_andes(runtime.state["ss_steps"])

    ss.setup()
    ss.PFlow.run()
    ss.TDS.config.tf = time
    ss.TDS.run()
    
    df_a = ss.TDS.get_timeseries(ss.GENROU.omega)
    df_a.rename(columns=lambda i: f"Generator {i} speed [pu]", inplace=True)
    df_b = ss.TDS.get_timeseries(ss.Bus.v)
    df_b.rename(columns=lambda i: f"Bus {i} voltage [%]", inplace=True)
    df = pd.concat([df_a, df_b], axis=1)
    df.rename_axis("Time [s]", inplace=True)
    
    return df.to_markdown()
    
class RunTDSNode(RunnableLambda):
    def __init__(self):
        super().__init__(lambda _: {"messages": [AIMessage(content="", tool_calls=[{"name": "run_tds_b", "args": {"time": 20}, "id": str(uuid.uuid4())}])]})
