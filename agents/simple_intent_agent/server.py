import logging
import os
import json
import time
import traceback
import uuid
from flask import Flask, request, jsonify
from dotenv import load_dotenv

from llm_api_providers import get_chat_provider
from agents.simple_intent_agent.simple_intent_agent import SimpleIntentAgent
from agents.agent_utils import clear_agent_logs

# Load environment variables
load_dotenv(override=True)

# Clear existing logs for this agent before setting up new logging
clear_agent_logs("simple_intent")

# Get absolute path to logs directory (from project root)
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logs_dir = os.path.join(project_root, "logs")
os.makedirs(logs_dir, exist_ok=True)

# Configure logging - single simple_intent.log file for all simple intent-related logs
# Only configure if not already configured to prevent duplicate handlers
if not logging.getLogger().hasHandlers():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(logs_dir, "simple_intent.log")),
            logging.StreamHandler()
        ]
    )
else:
    # If already configured, just ensure we have the right level
    logging.getLogger().setLevel(logging.INFO)
    
logger = logging.getLogger("MAESTRO.SimpleIntentAgent.Server")

# Create Flask app
app = Flask(__name__)

# Initialize LLM client
try:
    # Get provider name from environment or use default
    provider = os.getenv("LLM_PROVIDER", "openrouter")
    model = os.getenv("MAESTRO_MODEL_NAME")  # Respect the model set in environment
    api_key = os.getenv(f"{provider.upper()}_API_KEY")
    
    if not api_key:
        logger.warning(f"No API key found for {provider.upper()}, checking for generic LLM_API_KEY")
        api_key = os.getenv("LLM_API_KEY")
    
    llm = get_chat_provider(
        provider=provider, 
        api_key=api_key, 
        model=model,
    )
    logger.info(f"Initialized LLM client using {provider} provider with model {model}")
except Exception as e:
    logger.error(f"Failed to initialize LLM client: {str(e)}")
    logger.error(traceback.format_exc())
    raise

# Initialize Simple Intent Agent
agent = SimpleIntentAgent(llm=llm)
logger.info("Simple Intent Agent initialized")

@app.route('/process', methods=['POST'])
def process_intent():
    request_data = request.json
    if request_data is None:
        return jsonify({"error": "No JSON data provided"}), 400
        
    request_id = request.headers.get('X-Request-ID') or str(uuid.uuid4())
    
    logger.info(f"[REQUEST:{request_id}] Received simple intent request: {json.dumps(request_data)}")
    
    # Process the request
    result = agent.process_request(
        request_data.get("user_request", "")
    )
    
    # Log the response
    logger.info(f"[RESPONSE:{request_id}] Simple intent response: {json.dumps(result)}")
    return jsonify(result)

@app.route('/health', methods=['GET'])
def get_health():
    """Simple API endpoint to check agent health."""
    return jsonify({
        "status": "healthy",
        "uptime": time.time() - agent.start_time,
        "agent_type": "simple_intent"
    })

@app.route('/catalog', methods=['GET'])
def get_catalog():
    """API endpoint to get service catalog."""
    category = request.args.get('category')
    return jsonify(agent.get_service_catalog(category))

if __name__ == '__main__':
    try:
        host = os.getenv("SIMPLE_INTENT_AGENT_HOST", "0.0.0.0")
        port = int(os.getenv("SIMPLE_INTENT_AGENT_PORT", "8050"))  # Different port from regular intent agent
        logger.info(f"Starting Simple Intent Agent API server on {host}:{port}")
        app.run(host=host, port=port)
    except KeyboardInterrupt:
        logger.info("Shutting down Simple Intent Agent")
        agent.shutdown()