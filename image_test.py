#!/usr/bin/env python3

import configparser
import sys

from langchain_core.language_models import BaseChatModel
from dataclasses import dataclass
from langchain_core.documents.base import Blob
from langchain_community.document_loaders.parsers import LLMImageBlobParser
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain.messages import HumanMessage
from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime

def get_model(cfgfile):
    cfg = configparser.ConfigParser()
    cfg.read(cfgfile)
    
    for name, section in cfg.items():
        temperature = section.get("temperature")
        if temperature is not None:
            temperature = float(temperature)
            
        try:
            if section.get("backend") == "ollama":
                model = ChatOllama(
                    model = section.get("model", "llama3.1:8b").strip(),
                    base_url = section.get("base_url", "http://localhost:11434").strip(),
                    temperature = temperature
                )
                    
            elif section.get("backend") == "openai":
                model = ChatOpenAI(
                    model = section.get("model", "gpt-5-mini-2025-08-07").strip(),
                    api_key = section["api_key"].strip(),
                    base_url = section.get("base_url", "https://api.openai.com/v1").strip(),
                    temperature = temperature
                )
            
            # Test prompt intended to not consume very many tokens
            model.invoke([HumanMessage(content="Say \"aardwolf\"")])
        except Exception as err:
            pass # Intentional fallthrough
        else:
            return model


@dataclass
class AgentContext:
    llm: BaseChatModel
    
@tool
def search(image_path: str, runtime: ToolRuntime[AgentContext]) -> str:
    """Have an LLM describe an image to you."""
    print(runtime.context.llm)
    parser = LLMImageBlobParser(model=runtime.context.llm, prompt="Describe this image in detail.")
    return "".join(doc.page_content for doc in parser.parse(Blob.from_path(path)))


agent = create_agent(model=model, tools=[describe])

if __name__ == "__main__":
    cfgfile = "config.ini"
    path = sys.argv[1]
    
    model = get_model(cfgfile)
    assert model is not None
    print(model)
    
    for doc in parser.parse(Blob.from_path(path)):
        print(doc.page_content)
