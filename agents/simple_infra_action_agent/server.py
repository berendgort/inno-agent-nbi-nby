import os
import time
import logging
import json
import asyncio
import requests
import traceback
from flask import Flask, request, jsonify
from dotenv import load_dotenv

from llm_api_providers import get_chat_provider
from agents.agent_utils import clear_agent_logs
from agents.infra_action_agent import InfraActionAgent

# Load environment variables
load_dotenv(override=True)

# Get absolute path to logs directory (from project root)
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logs_dir = os.path.join(project_root, "logs")
os.makedirs(logs_dir, exist_ok=True)

# Clear existing logs for this agent before setting up new logging
clear_agent_logs("infra_action")

# Configure logging
# Only configure if not already configured to prevent duplicate handlers
if not logging.getLogger().hasHandlers():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(logs_dir, "infra_action.log")),
            logging.StreamHandler()
        ]
    )
else:
    # If already configured, just ensure we have the right level
    logging.getLogger().setLevel(logging.INFO)
    
logger = logging.getLogger("MAESTRO.InfraActionAgent.Server")

# Create Flask app
app = Flask(__name__)

# Initialize LLM client
try:
    # Get provider name from environment or use default (cerebras)
    provider = os.getenv("LLM_PROVIDER", "openrouter")
    model = os.getenv("MAESTRO_MODEL_NAME")
    api_key = os.getenv(f"{provider.upper()}_API_KEY")
    
    if not api_key:
        logger.warning(f"No API key found for {provider.upper()}, checking for generic LLM_API_KEY")
        api_key = os.getenv("LLM_API_KEY")
    
    
    llm = get_chat_provider(
        provider=provider, 
        api_key=api_key,
        model=model,
        agent_name="infra_action_agent"
    )
    logger.info(f"Initialized LLM client using {provider} provider with model {model}")
except Exception as e:
    logger.error(f"Failed to initialize LLM client: {str(e)}")
    logger.error(traceback.format_exc())
    llm = None

# Initialize the agent with the LLM client
agent = InfraActionAgent(
    llm=llm,
    simulator_url=os.getenv("SIMULATOR_URL", "http://localhost:8004")
)

# Store the start time for uptime tracking
agent.start_time = time.time()
logger.info("Infrastructure Action Agent initialized")

@app.route('/process', methods=['POST'])
def process_request():
    """Primary endpoint for processing all infrastructure action requests."""
    request_data = request.json
    if request_data is None:
        return jsonify({"error": "No JSON data provided"}), 400
        
    logger.info(f"Received request: {json.dumps(request_data)}")
    result = asyncio.run(agent.process_request(request_data))
    return jsonify(result)

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    simulator_status = "unknown"
    try:
        response = requests.get(f"{agent.simulator_url}/health")
        if response.status_code == 200:
            simulator_status = "running"
        else:
            simulator_status = "error"
    except:
        simulator_status = "unreachable"
        
    return jsonify({
        "status": "healthy",
        "uptime": time.time() - agent.start_time,
        "simulator_status": simulator_status,
        "graph_status": "available" if hasattr(agent, "execution_app") else "unavailable"
    })

@app.route('/shutdown', methods=['POST'])
def shutdown():
    """API endpoint to shut down the agent cleanly."""
    if hasattr(agent, 'shutdown'):
        agent.shutdown()
    return jsonify({"status": "success", "message": "Agent shutting down"})

if __name__ == '__main__':
    try:
        port = int(os.getenv("INFRA_ACTION_AGENT_PORT", 8003))
        logger.info(f"Starting Infrastructure Action Agent API server with LangGraph on port {port}")
        app.run(host='0.0.0.0', port=port)
    except KeyboardInterrupt:
        logger.info("Shutting down Infrastructure Action Agent")
        if hasattr(agent, 'shutdown'):
            agent.shutdown() 