import os
from dotenv import load_dotenv
from evoagentx.models import GoogleLLMConfig,GoogleLLM,LiteLLMConfig,LiteLLM
from evoagentx.workflow import WorkFlowGenerator, WorkFlowGraph ,WorkFlow 
from evoagentx.agents import AgentManager
from evoagentx.actions.code_extraction import CodeExtractor
from evoagentx.actions.code_verification import CodeGenerator
from evoagentx.core.module_utils import extract_code_blocks

load_dotenv()
google_api_key = os.getenv("GOOGLE_API_KEY")
google_model_name = os.getenv("GOOGLE_MODEL_NAME")

def main():

    google_llm_config= GoogleLLMConfig(api_key=google_api_key, model_name=google_model_name,stream=True,max_tokens=2048,output_format="json",output_response=True)

    llm=GoogleLLM(config=google_llm_config)

    goal = "Generate html code for the Tetris game that can be played in the browser."
    target_directory = "examples/output/tetris_game"

    workflow_generator = WorkFlowGenerator(llm=llm)

    workflow_graph: WorkFlowGraph = workflow_generator.generate_workflow(goal=goal, target_directory=target_directory)

    workflow_graph.display()

    agent_manager = AgentManager(llm=llm)

    

