import logging
import os
import time
import uuid
import json
import traceback
from typing import Dict, Any, List, Optional, Callable

from dotenv import load_dotenv

from langgraph.graph import StateGraph, END

from agents.simple_intent_agent.state import SimpleIntentState
from agents.simple_intent_agent.utils import create_error_response
from agents.base_models import ReasoningStep, Decision, AgentResult
from agents.agent_utils import setup_agent_with_seed_and_llm

# Import simplified node functions directly
from agents.simple_intent_agent.nodes import (
    extract_entities,
    identify_intent,
    create_intent_config,
    error_handler
)

# Configurable recursion limit with environment variable override
RECURSION_LIMIT = int(os.getenv("LANGGRAPH_RECURSION_LIMIT", "1000"))

# Configure logging
load_dotenv(override=True)
logger = logging.getLogger("MAESTRO.SimpleIntentAgent")

def create_simple_intent_graph(llm):
    """Create the simplified LangGraph for intent agent workflow."""
    logger.info("Creating simple intent agent LangGraph")
    
    # Create the graph builder
    builder = StateGraph(SimpleIntentState)
    
    # Add simplified nodes to the graph
    builder.add_node("extract_entities", lambda state: extract_entities(state, llm))
    builder.add_node("identify_intent", lambda state: identify_intent(state, llm))
    builder.add_node("create_intent_config", lambda state: create_intent_config(state, llm))
    builder.add_node("error_handler", lambda state: error_handler(state, llm))
    
    # Set entry point
    builder.set_entry_point("extract_entities")
    
    # Add edges from extract_entities
    builder.add_conditional_edges(
        "extract_entities",
        lambda state: state.current_step,
        {
            "identify_intent": "identify_intent",
            "error_handler": "error_handler"
        }
    )
    
    # Add edges from identify_intent
    builder.add_conditional_edges(
        "identify_intent",
        lambda state: state.current_step,
        {
            "create_intent_config": "create_intent_config",
            "error_handler": "error_handler"
        }
    )
    
    # Add edges from create_intent_config
    builder.add_conditional_edges(
        "create_intent_config",
        lambda state: state.current_step,
        {
            "complete": END,
            "error_handler": "error_handler"
        }
    )
    
    # Add edge from error_handler to END
    builder.add_edge("error_handler", END)
    
    # Compile and return the graph
    graph = builder.compile()
    logger.info("Simple Intent Agent graph compiled successfully")
    return graph

class SimpleIntentAgent:
    """
    Simplified LLM-powered Intent Agent for the MAESTRO system.
    Educational version with same structure as full agent but simplified logic.
    
    Demonstrates:
    - Same agent architecture patterns
    - LangGraph workflow structure  
    - AgentResult response format
    - But with simple regex-based processing instead of complex LLM reasoning
    """
    
    def __init__(self, llm=None):
        """Initialize the Simple Intent Agent with an LLM and compile the intent graph."""
        
        # Use provided LLM or initialize a default one with seed tracking
        # (Same pattern as full agent)
        if llm is None:
            provider = os.getenv("LLM_PROVIDER", "openrouter")
            model = os.getenv("MAESTRO_MODEL_NAME")
            
            seed, self.llm, _ = setup_agent_with_seed_and_llm(
                agent_name="SimpleIntentAgent",
                llm_provider=provider,
                temperature=0.7,
            )
            logger.info(f"🎲 Simple Intent Agent initialized with seed={seed}")
        else:
            # Handle provided LLM (same pattern as full agent)
            maestro_seed = os.getenv("MAESTRO_RUN_SEED")
            if maestro_seed:
                try:
                    seed = int(maestro_seed)
                    import random
                    random.seed(seed)
                    try:
                        import numpy as np
                        np.random.seed(seed % (2**32))
                    except ImportError:
                        pass
                except ValueError:
                    seed = None
            else:
                seed = None
            
            self.llm = llm
            logger.info(f"🎲 Using provided LLM client with seed={seed}")
        
        # Create the simplified graph
        self.graph = create_simple_intent_graph(self.llm)
            
        # Store the start time for uptime calculation (same as full agent)
        self.start_time = time.time()
    
    def process_request(self, request_text: str) -> Dict[str, Any]:
        """
        Process a request to determine intent and required action.
        Same signature and response format as full agent.
        
        Args:
            request_text: The user's request text
            
        Returns:
            Dict containing the processed intent in standardized AgentResult format
        """
        
        # Enhanced header for request processing (same as full agent)
        separator = "=" * 80
        request_id = str(uuid.uuid4())
        start_time = time.time()
        
        logger.info(f"\n\n{separator}")
        logger.info(f"🚀 PROCESSING SIMPLE INTENT REQUEST: {request_id}")
        logger.info(f"{separator}")
        logger.info(f"📄 User request: \"{request_text}\"")
        
        try:
            # Prepare initial state for the graph
            initial_state = SimpleIntentState(
                user_request=request_text,
                current_step="extract_entities"
            )
            
            # Execute the simplified graph
            logger.info(f"⚙️ Executing simple intent graph for request: \"{request_text}\"")
            result = self.graph.invoke(initial_state, {"recursion_limit": RECURSION_LIMIT})
            
            # Extract the response from the final state
            response = result.get("response", {})
            
            # Add processing time
            processing_time = time.time() - start_time
            
            # Extract reasoning effort from the final state
            total_reasoning_effort = result.get("total_reasoning_effort", {})
            
            # Log detailed response information (same pattern as full agent)
            sub_separator = "-" * 70
            logger.info(f"\n{sub_separator}")
            logger.info(f"✨ SIMPLE INTENT PROCESSING COMPLETED:")
            logger.info(f"  └─ Intent type: {response.get('intent_type', 'unknown').upper()}")
            logger.info(f"  └─ Confidence: {response.get('llm_confidence', 0.0):.4f}")
            logger.info(f"  └─ Next agent: {response.get('next_agent', 'unknown')}")
            
            # Log service configuration details
            service_config = response.get('service_config', {})
            if service_config:
                logger.info(f"  🛠️ Service configuration:")
                for key, value in service_config.items():
                    if isinstance(value, dict):
                        logger.info(f"    - {key}: {json.dumps(value, indent=2)}")
                    else:
                        logger.info(f"    - {key}: {value}")
            
            logger.info(f"  └─ Processing time: {processing_time:.2f}s")
            logger.info(f"{sub_separator}")
            
            # Extract or create reasoning steps
            reasoning_steps = result.get("reasoning_steps", [])
            
            # Create Decision object (same as full agent)
            decision = Decision(
                selected_option=response.get("intent_type", "unknown"),
                **({"llm_confidence": response.get("llm_confidence")} if "llm_confidence" in response and response.get("llm_confidence") is not None else {}),
                key_factor=f"Service: {response.get('service_config', {}).get('service_type', 'unknown')}"
            )
            
            # Log confidence value if available
            if "llm_confidence" in response and response.get("llm_confidence") is not None:
                logger.info(f"Simple intent agent confidence: {response.get('llm_confidence'):.4f}")
            else:
                logger.info("Simple intent agent: No confidence value available")
            
            # Create standardized AgentResult (same format as full agent)
            agent_result = AgentResult(
                status="success",
                summary=response.get("summary", "Simple intent analysis completed"),
                reasoning_steps=reasoning_steps,
                decision=decision,
                quantitative_metrics={
                    **({"llm_confidence": response.get("llm_confidence")} if "llm_confidence" in response and response.get("llm_confidence") is not None else {}),
                    "processing_time": processing_time,
                    "timestamp": time.time(),
                    "request_id": request_id
                },
                agent_name="simple_intent",
                output=response,  # Store original response in output field
                reasoning_effort=total_reasoning_effort if total_reasoning_effort else None
            )
            
            # Log the final result
            logger.info(f"🏆 Simple intent processing completed successfully")
            
            return agent_result.model_dump()
            
        except Exception as e:
            # Enhanced error handling (same pattern as full agent)
            error_details = []
            
            # Check for LangGraph-specific errors
            if "KeyError" in str(type(e)) and "None" in str(e):
                error_details.append("LangGraph conditional edge returned None - a node failed to set state.current_step")
                
            # Check for other common errors
            elif "timeout" in str(e).lower():
                error_details.append("Processing timeout")
            
            # Add generic exception information
            error_details.append(f"Exception type: {type(e).__name__}")
            if str(e) and str(e) != "None":
                error_details.append(f"Exception message: {str(e)}")
                
            # Create comprehensive error message
            if error_details:
                comprehensive_error_msg = f"Simple intent processing failed: {'; '.join(error_details)}"
            else:
                comprehensive_error_msg = f"Simple intent processing failed with {type(e).__name__} but no specific details available"
                
            logger.error(f"❌ {comprehensive_error_msg}")
            logger.error(f"⚠️ Exception details: {type(e).__name__}")
            logger.error(traceback.format_exc())
            
            # Create standardized error response using AgentResult
            error_result = AgentResult(
                status="error",
                summary=f"Simple intent agent failed: {comprehensive_error_msg}",
                reasoning_steps=[
                    ReasoningStep(step=1, focus="Simple Intent Processing Error", details=comprehensive_error_msg)
                ],
                decision=Decision(
                    selected_option="error",
                    key_factor=f"Simple intent failure: {comprehensive_error_msg}"
                ),
                quantitative_metrics={
                    "processing_time": time.time() - start_time,
                    "timestamp": time.time(),
                    "request_id": request_id
                },
                agent_name="simple_intent",
                output={
                    "intent_type": "error",
                    "service_config": {"service_type": "error"},
                    "next_agent": "complete",
                    "error": comprehensive_error_msg,
                    "request_id": request_id,
                    "processing_time": time.time() - start_time,
                    "failed_at": "simple_intent_processing"
                },
                reasoning_effort=None
            )
            
            logger.info(f"🛑 Simple intent processing failed: {comprehensive_error_msg}")
            
            return error_result.model_dump()
            
    def get_service_catalog(self, category: Optional[str] = None) -> Dict[str, Any]:
        """Get a catalog of available services (same signature as full agent)."""
        catalog = {
            "databases": ["mysql", "postgresql", "mongodb", "redis"],
            "web": ["nginx", "apache", "webserver"],
            "message_queues": ["rabbitmq", "kafka"],
            "analytics": ["elasticsearch", "prometheus"]
        }
        
        if category:
            return {category: catalog.get(category, [])}
        return catalog
    
    def shutdown(self) -> Dict[str, Any]:
        """Gracefully shutdown the agent (same signature as full agent)."""
        logger.info("Simple Intent Agent has been shut down")
        
        return {
            "success": True,
            "message": "Simple Intent Agent has been shut down gracefully"
        }