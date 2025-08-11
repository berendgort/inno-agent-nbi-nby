import logging
import json
import re
import traceback
from typing import Dict, Any, List, Optional

from agents.simple_intent_agent.state import SimpleIntentState
from agents.base_models import ReasoningStep
from agents.agent_utils import extract_reasoning_effort

# Configure logging
logger = logging.getLogger("MAESTRO.SimpleIntentAgent.identify_intent")

def identify_intent(state: SimpleIntentState, llm) -> SimpleIntentState:
    """
    Identify the user's intent from their request using simple pattern matching.
    Simplified version - no complex LLM prompting, just regex patterns.
    
    Args:
        state: The current state
        llm: The language model (available but not used in this simplified version)
        
    Returns:
        Updated state with identified intent
    """
    # Enhanced logging with decorative separator
    separator = "=" * 70
    logger.info(f"\n\n{separator}")
    logger.info(f"💡 SIMPLE INTENT IDENTIFICATION")
    logger.info(f"{separator}")
    
    # Get variables from state
    user_request = state.user_request if hasattr(state, "user_request") else ""
    entities = state.entities if hasattr(state, "entities") else {}
    
    # Log the request we're processing
    logger.info(f"User request: {user_request}")
    logger.info(f"Extracted entities: {json.dumps(entities, default=str)}")
    
    # Get current total reasoning effort from state
    current_effort = state.total_reasoning_effort or {}
    
    try:
        # Simple intent classification using patterns
        logger.info(f"🔍 Classifying intent using pattern matching")
        
        text = user_request.lower()
        intent_type = "unknown"
        confidence = 0.0
        
        # Define intent patterns (same as in the simple agent)
        intent_patterns = {
            "deploy": [
                r"deploy.*service",
                r"start.*service", 
                r"launch.*application",
                r"create.*service"
            ],
            "scale": [
                r"scale.*up",
                r"scale.*down", 
                r"increase.*replicas",
                r"add.*instances",
                r"\d+.*replicas"
            ],
            "monitor": [
                r"check.*status",
                r"monitor.*system",
                r"show.*metrics",
                r"health.*check"
            ],
            "migrate": [
                r"migrate.*service",
                r"move.*service",
                r"transfer.*to"
            ]
        }
        
        # Find the best matching intent
        best_intent = "unknown"
        best_confidence = 0.0
        
        for intent_name, patterns in intent_patterns.items():
            for pattern in patterns:
                if re.search(pattern, text):
                    # Simple confidence scoring based on pattern specificity
                    pattern_confidence = 0.8 + (len(pattern) / 100)
                    
                    if pattern_confidence > best_confidence:
                        best_intent = intent_name
                        best_confidence = min(pattern_confidence, 1.0)
        
        intent_type = best_intent
        confidence = best_confidence
        
        # Log classification result
        logger.info(f"✅ Intent classified: {intent_type} (confidence: {confidence:.4f})")
        
        # Create classification result
        intent_classification = {
            "intent_type": intent_type,
            "llm_confidence": confidence,
            "reasoning": f"Pattern matching identified '{intent_type}' with confidence {confidence:.4f}"
        }
        
        # Create reasoning step
        reasoning_step = ReasoningStep(
            step=len(state.reasoning_steps) + 1,
            focus="Intent Classification",
            details=f"Analyzed request '{user_request}' and classified as '{intent_type}' with confidence {confidence:.4f}"
        ).model_dump()
        
        # Update reasoning steps
        new_reasoning_steps = state.reasoning_steps + [reasoning_step]
        
        # Create summary
        summary = f"Intent classification completed: {intent_type} (confidence: {confidence:.4f})"
        
        logger.info(f"📊 Intent classification summary: {summary}")
        
        # Set next step
        next_step = "create_intent_config"
        
        logger.info(f"➡️ Next step: {next_step}")
        
        return SimpleIntentState(**{
            **state.dict(),
            "intent_type": intent_type,
            "llm_confidence": confidence,
            "reasoning_steps": new_reasoning_steps,
            "summary": summary,
            "current_step": next_step,
            "total_reasoning_effort": current_effort
        })
        
    except Exception as e:
        error_msg = f"Intent classification failed: {str(e)}"
        logger.error(f"❌ {error_msg}")
        logger.error(traceback.format_exc())
        
        # Set error state
        return SimpleIntentState(**{
            **state.dict(),
            "error": error_msg,
            "current_step": "error_handler",
            "total_reasoning_effort": current_effort
        })