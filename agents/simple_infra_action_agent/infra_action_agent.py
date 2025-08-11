import logging
import time
import os
import uuid
import requests
import json
import traceback
import asyncio
from typing import Dict, Any, List, Optional, Union, Tuple, Annotated, Sequence, TypedDict

# Import LangGraph components
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

# Import LangChain components for ReAct
from langchain_core.messages import BaseMessage, ToolMessage, SystemMessage, HumanMessage, AIMessage

# Import agent utils for trace management
from agents.agent_utils import setup_agent_with_seed_and_llm, extract_reasoning_effort

# Import from local modules
from agents.simple_infra_action_agent.state import InfraActionState
from agents.simple_infra_action_agent.nodes import (
    extract_plan,
    execute_step,
    check_complete, 
    generate_result,
    error_handler,
    react_fallback
)
from agents.base_models import AgentResult, ReasoningStep, Decision

# Configurable recursion limit with environment variable override
RECURSION_LIMIT = int(os.getenv("LANGGRAPH_RECURSION_LIMIT", "1000"))

# Configure logging
logger = logging.getLogger("MAESTRO.InfraActionAgent")

# Define ReAct agent state for fallback
class ReactFallbackState(TypedDict):
    """The state of the ReAct fallback agent."""
    messages: Annotated[Sequence[BaseMessage], add_messages]
    orchestration_plan: Dict[str, Any]
    failed_step: Optional[Dict[str, Any]]
    error_context: str
    total_reasoning_effort: Dict[str, Any]

class InfraActionAgent:
    """
    Enhanced Infrastructure Action Agent that executes orchestration plans.
    Uses a React pattern for executing each step in the orchestration plan.
    Falls back to ReAct mode only when API failures occur.
    """
    
    def __init__(self, llm=None, simulator_url: str = "http://localhost:8004"):
        """
        Initialize the Infrastructure Action Agent with LLM client and simulator URL.
        
        Args:
            llm: Language model client (if None, will initialize a default one)
            simulator_url: URL for the infrastructure simulator
        """
        self.simulator_url = simulator_url
        
        # Use provided LLM or initialize a default one with seed tracking
        if llm is None:
            # Setup agent with seed tracking and LLM client
            seed, self.llm, _ = setup_agent_with_seed_and_llm(
                agent_name="InfraActionAgent",
                llm_provider=os.getenv("LLM_PROVIDER", "openrouter"),
                temperature=0.7,
            )
            logger.info(f"🎲 Infrastructure Action Agent initialized with seed={seed}")
        else:
            # If LLM is provided, read the seed from environment and set up randomness
            maestro_seed = os.getenv("MAESTRO_RUN_SEED")
            if maestro_seed:
                try:
                    seed = int(maestro_seed)
                    # Set Python random seed for this agent
                    import random
                    random.seed(seed)
                    # Also set numpy seed if available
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
        
        self.start_time = time.time()
        
        # Set up tools and tool definitions (based on baseline agent patterns)
        self._setup_tools()
        
        # Create the execution graph
        self._create_execution_graph()
        
        # Create the ReAct fallback graph (improved version)
        self._create_react_fallback_graph()
            
        # Register node functions
        self.nodes = {
            "extract_plan": extract_plan,
            "execute_step": execute_step,
            "check_complete": check_complete,
            "generate_result": generate_result,
            "error_handler": error_handler,
            "react_fallback": react_fallback,
        }
            
        logger.info("Infrastructure Action Agent initialized")
    
    def _setup_tools(self) -> None:
        """Set up the infrastructure action tools (based on baseline agent patterns)"""
        # Define tool schemas for the LLM (similar to baseline agent)
        self.tool_definitions = [
            {
                "type": "function",
                "function": {
                    "name": "deploy_service",
                                            "description": "Deploy a new service to the infrastructure. Provide the service name, target node, and required cores. Memory and storage will be set to reasonable defaults.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "service_name": {
                                "type": "string",
                                "description": "Name/ID for the new service (e.g., 'service-4', 'WebApp', 'APIService')"
                            },
                            "node_id": {
                                "type": "string",
                                "description": "Target node ID for deployment (e.g., 'edge-0', 'edge-1', 'fog-0', 'cloud-0')"
                            },
                                            "cores": {
                    "type": "number",
                    "description": "Required cores (e.g., 2.0, 1.5, 0.5)"
                }
                        },
                        "required": ["service_name", "node_id", "cores"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "migrate_service",
                    "description": "Move an existing service from its current node to a different target node for load balancing, optimization, or maintenance.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "service_id": {
                                "type": "string",
                                "description": "Unique identifier of the service to migrate. Must match exactly the service ID from system state."
                            },
                            "target_node": {
                                "type": "string", 
                                "description": "Target node identifier where the service should be moved. Must be a valid node ID from system state."
                            }
                        },
                        "required": ["service_id", "target_node"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "scale_service",
                                            "description": "Scale a service by modifying its cores allocation. Memory and storage will be adjusted proportionally or kept at reasonable defaults.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "service_id": {
                                "type": "string",
                                "description": "Unique identifier of the service to scale (e.g., 'APIService', 'DatabaseService', 'WebApp')"
                            },
                                            "cores": {
                    "type": "number",
                    "description": "New cores allocation (e.g., 2.4, 1.0, 0.5)"
                }
                        },
                        "required": ["service_id", "cores"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "update_node_status",
                    "description": "Change the operational status of a node for energy management or maintenance. Use 'low-power' to reduce energy consumption when nodes are underutilized.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "node_id": {
                                "type": "string",
                                "description": "Identifier of the node to update. Must match exactly a node ID from system state."
                            },
                            "status": {
                                "type": "string", 
                                "description": "New operational status for the node. Valid values: 'online', 'low-power', 'maintenance'."
                            }
                        },
                        "required": ["node_id", "status"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "delete_service",
                    "description": "Permanently remove a service from the infrastructure, freeing up its allocated resources on the host node.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "service_id": {
                                "type": "string",
                                "description": "Unique identifier of the service to delete. Must match exactly the service ID from system state."
                            }
                        },
                        "required": ["service_id"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "get_system_state",
                    "description": "Retrieve comprehensive current state of the infrastructure including all nodes, services, resource utilization, and network topology.",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "required": []
                    }
                }
            }
        ]
        
        # Convert tool definitions to callable tools for ReAct fallback (based on baseline agent)
        self.available_functions = {
            "deploy_service": self._deploy_service_tool,
            "migrate_service": self._migrate_service_tool,
            "scale_service": self._scale_service_tool,
            "update_node_status": self._update_node_status_tool,
            "delete_service": self._delete_service_tool,
            "get_system_state": self._get_system_state_tool,
        }
    
    def _deploy_service_tool(self, service_name: str, node_id: str, cores: float) -> str:
        """Deploy a service tool (simplified like baseline agent)"""
        try:
            # Infer tier from node_id (e.g., "edge-0" -> "edge")
            tier = "cloud"  # default
            if "-" in node_id:
                tier_part = node_id.split("-")[0]
                if tier_part in ["edge", "fog", "cloud"]:
                    tier = tier_part
            
            # Set reasonable defaults for memory and storage
            memory = 0.128  # 128 MB default
            storage = 0.512  # 512 MB default
            
            # Infer service type from service name
            service_type = "web"  # default
            if "database" in service_name.lower() or "db" in service_name.lower():
                service_type = "database"
                memory = 0.256  # databases need more memory
                storage = 1.0   # databases need more storage
            elif "api" in service_name.lower():
                service_type = "api"
                storage = 0.5   # APIs need moderate storage
            
            # Construct the deployment plan in the format expected by the simulator
            deployment_plan = {
                "service_config": {
                    "service_type": service_type,
                    "resources": {
                        "cores": cores,
                        "memory": memory,
                        "storage": storage
                    }
                },
                "placement_info": {
                    "tier": tier,
                    "node_id": node_id,
                    "service_id": service_name  # Use service_name as service_id
                }
            }
            
            response = requests.post(f"{self.simulator_url}/deploy", json=deployment_plan, timeout=30)
            response.raise_for_status()
            result = response.json()
            
            if result.get('success'):
                service_id = result.get('service_id', service_name)
                return f"SUCCESS: Service {service_name} deployed successfully on {node_id}. Service ID: {service_id}"
            else:
                error_msg = result.get('error', result.get('message', 'Deployment failed'))
                return f"FAILED: {error_msg}"
                
        except Exception as e:
            return f"ERROR: Error deploying service {service_name}: {str(e)}"
    
    def _migrate_service_tool(self, service_id: str, target_node: str) -> str:
        """Migrate a service tool (simplified like baseline agent)"""
        try:
            response = requests.post(f"{self.simulator_url}/service/{service_id}/migrate", 
                                   json={"target_node": target_node})
            result = response.json()
            
            if result.get('success'):
                return f"SUCCESS: Service {service_id} migrated to {target_node} successfully"
            else:
                error_msg = result.get('error', result.get('message', 'Migration failed'))
                return f"FAILED: {error_msg}"
                
        except Exception as e:
            return f"ERROR: Error migrating service {service_id}: {str(e)}"
    
    def _scale_service_tool(self, service_id: str, cores: float) -> str:
        """Scale a service tool (simplified like baseline agent)"""
        try:
            # Set reasonable defaults for memory and storage based on cores
            memory = max(0.128, cores * 0.1)  # At least 128MB, or 100MB per core
            storage = max(0.512, cores * 0.25)  # At least 512MB, or 250MB per core
            
            # Adjust for service type if we can infer it from the name
            if "database" in service_id.lower() or "db" in service_id.lower():
                memory = max(0.256, cores * 0.2)  # Databases need more memory
                storage = max(1.0, cores * 0.5)   # Databases need more storage
            elif "api" in service_id.lower():
                storage = max(0.5, cores * 0.25)  # APIs need moderate storage
            
            resources = {
                "cores": cores,
                "memory": memory,
                "storage": storage
            }
            
            response = requests.put(f"{self.simulator_url}/services/{service_id}/scale", 
                                  json={"resources": resources}, timeout=30)
            response.raise_for_status()
            result = response.json()
            
            if result.get('success'):
                return f"SUCCESS: Service {service_id} scaled successfully to {cores} cores"
            else:
                error_msg = result.get('error', result.get('message', 'Scaling failed'))
                return f"FAILED: {error_msg}"
                
        except Exception as e:
            return f"ERROR: Error scaling service {service_id}: {str(e)}"
    
    def _update_node_status_tool(self, node_id: str, status: str) -> str:
        """Update node status tool (simplified like baseline agent)"""
        try:
            response = requests.put(
                f"{self.simulator_url}/node/{node_id}/status",
                json={"status": status},
                timeout=30
            )
            response.raise_for_status()
            result = response.json()
            
            if result.get('success'):
                return f"SUCCESS: Node {node_id} status updated to {status} successfully"
            else:
                error_msg = result.get('error', result.get('message', 'Status update failed'))
                return f"FAILED: {error_msg}"
                
        except Exception as e:
            return f"ERROR: Error updating node {node_id} status: {str(e)}"
    
    def _delete_service_tool(self, service_id: str) -> str:
        """Delete a service tool (simplified like baseline agent)"""
        try:
            response = requests.delete(
                f"{self.simulator_url}/services/{service_id}",
                timeout=30
            )
            response.raise_for_status()
            result = response.json()
            
            if result.get('success'):
                return f"SUCCESS: Service {service_id} deleted successfully"
            else:
                error_msg = result.get('error', result.get('message', 'Deletion failed'))
                return f"FAILED: {error_msg}"
                
        except Exception as e:
            return f"ERROR: Error deleting service {service_id}: {str(e)}"
    
    def _get_system_state_tool(self) -> str:
        """Get system state tool (simplified like baseline agent)"""
        try:
            response = requests.get(f"{self.simulator_url}/state", timeout=10)
            response.raise_for_status()
            state_data = response.json()
            
            # Format the state information for the LLM
            summary = {
                "infrastructure": {
                    "edge_nodes": len(state_data.get("edge", {}).get("nodes", {})),
                    "fog_nodes": len(state_data.get("fog", {}).get("nodes", {})),
                    "cloud_nodes": len(state_data.get("cloud", {}).get("nodes", {}))
                },
                "services": {
                    "total_services": len(state_data.get("services", {})),
                    "service_details": state_data.get("services", {})
                },
                "network": state_data.get("network", {}),
                "full_state": state_data  # Include full state for detailed analysis
            }
            
            logger.info("Retrieved system state from simulator")
            return json.dumps(summary, indent=2)
        except Exception as e:
            error_msg = f"Failed to get system state: {str(e)}"
            logger.error(error_msg)
            return json.dumps({"error": error_msg})
    
    def _create_react_fallback_graph(self) -> None:
        """Create an improved ReAct fallback graph based on baseline agent patterns"""
        
        # Create a new StateGraph for ReAct fallback agent
        react_workflow = StateGraph(ReactFallbackState)
        
        # Add nodes to the workflow
        react_workflow.add_node("agent", self._react_call_model)
        react_workflow.add_node("tools", self._react_tool_node)
        
        # Set the entrypoint
        react_workflow.add_edge(START, "agent")
        
        # Add conditional edges
        react_workflow.add_conditional_edges(
            "agent",
            self._react_should_continue,
            {
                "continue": "tools", 
                "end": END
            }
        )
        
        # Tools always go back to agent
        react_workflow.add_edge("tools", "agent")
        
        # Compile the graph
        self.react_fallback_graph = react_workflow.compile()
        
        # Set system message for ReAct fallback (based on baseline agent)
        self._set_react_system_message()
    
    def _set_react_system_message(self):
        """Set the system message for ReAct fallback (based on baseline agent)"""
        system_message = """You are an infrastructure orchestration agent that follows the ReAct pattern.

**MANDATORY ReAct PATTERN:**
1. **Thought**: Analyze the failed step and current situation. Decide what tool to call.
2. **Action**: Call ONE tool. You MUST call a tool - never respond without calling a tool.
3. **Observation**: Review the results from the tool call.
4. **Thought**: Analyze the results and plan the next action.
5. **Action**: Call the next tool if needed, or provide final response.

**CRITICAL RULES:**
- ALWAYS start with get_system_state() to understand the current infrastructure
- Make ONE tool call per response - never make multiple tool calls
- If you don't call a tool, it's considered a FAILURE
- Focus on completing the specific failed step
- Handle resource constraints by migrating services when needed
- When the failed step is complete, provide a final response
- RESPECT THE STEP'S EXACT REQUIREMENTS - if step asks for deployment on edge-0, deploy on edge-0, not edge-1

**UNDERSTANDING STEP ACTIONS:**
- "deploy_service": Create and start a new service with the given name and requirements
- "migrate_service": Move an existing service to a different node  
- "scale_service": Adjust resources for an existing service
- "update_node_status": Change node operational status
- "delete_service": Remove an existing service

**AVAILABLE TOOLS:**
- get_system_state(): Get current infrastructure state (nodes, services, resources)
- deploy_service(service_name, node_id, cores): Deploy a new service with specified configuration
- migrate_service(service_id, target_node): Move existing service to different node
- scale_service(service_id, cores): Adjust resources for existing service
- update_node_status(node_id, status): Change node status (online/low-power/maintenance)
- delete_service(service_id): Remove a service

**KEY PRINCIPLES:**
1. **Complete the Failed Step**: Focus on executing the specific step that failed due to API issues
2. **Handle Resource Constraints**: Migrate services to free up space when needed
3. **Verify Success**: Check results and continue until step is complete

Follow this pattern exactly. Be methodical and focused on completing the failed step."""
        
        self.llm.set_system_message(system_message)

    def _react_should_continue(self, state: ReactFallbackState) -> str:
        """Determine whether to continue with ReAct execution (based on baseline agent)"""
        try:
            messages = state["messages"]
            last_message = messages[-1] if messages else None
            
            # Check for maximum iterations to prevent infinite loops
            MAX_ITERATIONS = 8
            ai_message_count = sum(1 for msg in messages if hasattr(msg, 'type') and msg.type == "ai")
            
            if ai_message_count >= MAX_ITERATIONS:
                logger.info(f"🛑 END: Maximum fallback iterations reached ({ai_message_count}/{MAX_ITERATIONS})")
                return "end"
            
            # Check for repeated actions (loop detection)
            if ai_message_count >= 3:
                recent_ai_messages = [msg for msg in messages if hasattr(msg, 'type') and msg.type == "ai"][-3:]
                recent_tool_calls = []
                for msg in recent_ai_messages:
                    tool_calls = getattr(msg, 'tool_calls', None)
                    if tool_calls:
                        for tool_call in tool_calls:
                            recent_tool_calls.append(tool_call['name'])
                
                # If the same tool has been called 3 times in a row, stop
                if len(recent_tool_calls) >= 3 and len(set(recent_tool_calls[-3:])) == 1:
                    repeated_tool = recent_tool_calls[-1]
                    logger.info(f"🛑 END: Loop detected in fallback - {repeated_tool} called 3 times consecutively")
                    return "end"
            
            # If the last message has tool calls, continue
            tool_calls = getattr(last_message, 'tool_calls', None) if last_message else None
            if tool_calls:
                logger.info(f"✅ CONTINUE: Last message has {len(tool_calls)} tool calls")
                return "continue"
            else:
                logger.info(f"🛑 END: No tool calls in last message (fallback complete)")
                return "end"
                
        except Exception as e:
            logger.error(f"Error in _react_should_continue: {e}")
            return "end"

    def _react_call_model(self, state: ReactFallbackState) -> Dict[str, Any]:
        """Call the model for ReAct reasoning in fallback mode (identical to baseline agent)"""
        try:
            orchestration_plan = state["orchestration_plan"]
            failed_step = state.get("failed_step")
            error_context = state.get("error_context", "")
            messages = state["messages"]
            
            logger.info(f"🧠 REACT FALLBACK REASONING CYCLE {len([m for m in messages if hasattr(m, 'type') and m.type == 'ai']) + 1}")
            
            # Convert messages to the format expected by the LLM (same as baseline agent)
            groq_messages = []
            
            # Add system message for fallback context
            system_content = f"""You are an infrastructure orchestration agent that follows the ReAct pattern.

**FALLBACK CONTEXT:**
The normal orchestration execution failed on this step due to API failure: {json.dumps(failed_step, indent=2)}

Error context: {error_context}

**MANDATORY ReAct PATTERN:**
1. **Thought**: Analyze the failed step and current situation. Decide what tool to call.
2. **Action**: Call ONE tool. You MUST call a tool - never respond without calling a tool.
3. **Observation**: Review the results from the tool call.
4. **Thought**: Analyze the results and plan the next action.
5. **Action**: Call the next tool if needed, or provide final response.

**CRITICAL RULES:**
- ALWAYS start with get_system_state() to understand the current infrastructure
- Make ONE tool call per response - never make multiple tool calls
- If you don't call a tool, it's considered a FAILURE
- Focus on completing the specific failed step
- Handle resource constraints by migrating services when needed
- When the failed step is complete, provide a final response

**AVAILABLE TOOLS:**
- get_system_state(): Get current infrastructure state
- deploy_service(service_name, node_id, cores): Deploy a new service
- migrate_service(service_id, target_node): Move existing service
- scale_service(service_id, cores): Adjust service resources
- update_node_status(node_id, status): Change node status
- delete_service(service_id): Remove a service

Execute the failed step systematically using these tools."""
            
            groq_messages.append({"role": "system", "content": system_content})
            
            # Add conversation messages (same as baseline agent)
            for msg in messages:
                if hasattr(msg, 'content') and hasattr(msg, 'type'):
                    if msg.type == "human":
                        groq_messages.append({"role": "user", "content": msg.content})
                    elif msg.type == "ai":
                        # For AI messages, we need to handle tool calls properly
                        ai_msg = {"role": "assistant", "content": msg.content or ""}
                        if hasattr(msg, 'tool_calls') and getattr(msg, 'tool_calls', None):
                            tool_calls = getattr(msg, 'tool_calls', [])
                            ai_msg["tool_calls"] = [
                                {
                                    "id": tool_call["id"],
                                    "type": "function",
                                    "function": {
                                        "name": tool_call["name"],
                                        "arguments": json.dumps(tool_call["args"])
                                    }
                                } for tool_call in tool_calls
                            ]
                        groq_messages.append(ai_msg)
                    elif msg.type == "tool":
                        groq_messages.append({
                            "role": "tool",
                            "tool_call_id": getattr(msg, 'tool_call_id', 'unknown'),
                            "name": getattr(msg, 'name', 'unknown'),
                            "content": msg.content
                        })
            
            # Use OpenRouter client with proper provider routing (same as baseline agent)
            client_to_use = self.llm.base_client or self.llm.instructor_client
            
            response = client_to_use.chat.completions.create(
                model=self.llm.model,
                messages=groq_messages,
                tools=self.tool_definitions,
                tool_choice=None,  # OpenRouter uses None instead of "auto"
                temperature=0.1,
                max_tokens=self.llm.max_completion_tokens,
                extra_body={"provider": {"only": [self.llm.provider], "require_parameters": True}}
            )
            
            # Track token usage using the public method
            self.llm._track_usage_from_response(response)
            
            # Extract reasoning effort from the LLM client
            reasoning_effort = extract_reasoning_effort(self.llm)
            
            # Get current total reasoning effort from state
            current_effort = state.get("total_reasoning_effort", {})
            
            # Aggregate reasoning effort
            if reasoning_effort:
                for key, value in reasoning_effort.model_dump().items():
                    current_effort[key] = current_effort.get(key, 0) + value
            
            assistant_message = response.choices[0].message
            
            # Check for tool calls and create appropriate message (same as baseline agent)
            if hasattr(assistant_message, 'tool_calls') and assistant_message.tool_calls:
                # Convert OpenAI tool calls to LangChain format
                tool_calls = []
                for tool_call in assistant_message.tool_calls:
                    tool_calls.append({
                        "name": tool_call.function.name,
                        "args": json.loads(tool_call.function.arguments),
                        "id": tool_call.id
                    })
                
                # Use reasoning content if available (DeepSeek R1), otherwise use regular content
                reasoning_content = getattr(assistant_message, 'reasoning', None)
                regular_content = getattr(assistant_message, 'content', None)
                message_content = reasoning_content or regular_content or ""
                
                ai_message = AIMessage(
                    content=message_content,
                    tool_calls=tool_calls
                )
            else:
                # No tool calls - use reasoning or content for final response
                reasoning_content = getattr(assistant_message, 'reasoning', None)
                regular_content = getattr(assistant_message, 'content', None)
                message_content = reasoning_content or regular_content or ""
                
                ai_message = AIMessage(content=message_content)
            
            return {"messages": [ai_message], "total_reasoning_effort": current_effort}
            
        except Exception as e:
            logger.error(f"Error in ReAct fallback model call: {e}")
            ai_message = AIMessage(content=f"Error in ReAct fallback: {str(e)}")
            return {"messages": [ai_message], "total_reasoning_effort": state.get("total_reasoning_effort", {})}

    def _react_tool_node(self, state: ReactFallbackState) -> Dict[str, Any]:
        """Execute tools in ReAct fallback mode (based on baseline agent)"""
        last_message = state["messages"][-1]
        
        tool_calls = getattr(last_message, 'tool_calls', None)
        if not tool_calls:
            return {"messages": []}
        
        outputs = []
        for tool_call in tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_id = tool_call["id"]
            
            if tool_name in self.available_functions:
                try:
                    # Execute the function
                    function_to_call = self.available_functions[tool_name]
                    result = function_to_call(**tool_args)
                    
                    logger.info(f"ReAct fallback tool {tool_name} executed with args {tool_args}")
                    
                    # Create tool message
                    tool_message = ToolMessage(
                        content=str(result),
                        name=tool_name,
                        tool_call_id=tool_id
                    )
                    outputs.append(tool_message)
                    
                except Exception as e:
                    error_msg = f"Error executing {tool_name}: {str(e)}"
                    logger.error(error_msg)
                    
                    tool_message = ToolMessage(
                        content=f"Error: {error_msg}",
                        name=tool_name,
                        tool_call_id=tool_id
                    )
                    outputs.append(tool_message)
            else:
                error_msg = f"Tool {tool_name} not found"
                logger.error(error_msg)
                
                tool_message = ToolMessage(
                    content=f"Error: {tool_name} not found",
                    name=tool_name,
                    tool_call_id=tool_id
                )
                outputs.append(tool_message)
        
        return {"messages": outputs}
    
    def _create_execution_graph(self) -> None:
        """Create the LangGraph execution graph for reacting to orchestration plans"""
        # Define the graph for executing orchestration steps
        self.orchestration_graph = StateGraph(InfraActionState)
        
        # Add nodes for each step in the graph
        self.orchestration_graph.add_node("extract_plan", self._node_extract_plan)
        self.orchestration_graph.add_node("execute_step", self._node_execute_step)
        self.orchestration_graph.add_node("check_complete", self._node_check_complete)
        self.orchestration_graph.add_node("generate_result", self._node_generate_result)
        self.orchestration_graph.add_node("error_handler", self._node_error_handler)
        self.orchestration_graph.add_node("react_fallback", self._node_react_fallback)
        
        # Connect the nodes in the execution flow
        self.orchestration_graph.add_edge(START, "extract_plan")
        
        # Add conditional edges from extract_plan to handle errors
        self.orchestration_graph.add_conditional_edges(
            "extract_plan",
            self._should_route_after_extract_plan,
            {
                "error_handler": "error_handler",
                "execute_step": "execute_step"
            }
        )
        
        # Add conditional edges from execute_step to handle normal execution vs fallback vs error
        self.orchestration_graph.add_conditional_edges(
            "execute_step",
            self._should_fallback_or_continue,
            {
                "error_handler": "error_handler",
                "fallback": "react_fallback", 
                "continue": "check_complete"
            }
        )
        
        # Add conditional edges from react_fallback to handle errors
        self.orchestration_graph.add_conditional_edges(
            "react_fallback", 
            self._should_route_after_fallback,
            {
                "error_handler": "error_handler",
                "check_complete": "check_complete"
            }
        )
        
        # Add conditional edges from check_complete
        self.orchestration_graph.add_conditional_edges(
            "check_complete",
            self._should_continue_execution,
            {
                "error_handler": "error_handler",
                "continue": "execute_step",
                "complete": "generate_result"
            }
        )
        
        # Add error handling edges
        self.orchestration_graph.add_edge("error_handler", END)
        self.orchestration_graph.add_edge("generate_result", END)
        
        # Compile the graph into a runnable
        self.execution_app = self.orchestration_graph.compile()
    
    def _should_fallback_or_continue(self, state: InfraActionState) -> str:
        """
        Determine if execution should trigger error handling, fallback, or continue normally.
        
        Args:
            state: Current execution state
            
        Returns:
            "error_handler" if critical error detected, "fallback" if API failure detected and retries available, "continue" otherwise
        """
        # Check for critical errors first
        if getattr(state, 'error', None):
            logger.info("❌ Critical error detected, routing to error_handler")
            return "error_handler"
        
        if getattr(state, 'fallback_needed', False):
            # Check if we've exceeded maximum fallback attempts
            fallback_attempts = getattr(state, 'fallback_attempts', 0)
            max_fallback_attempts = getattr(state, 'max_fallback_attempts', 3)
            
            if fallback_attempts >= max_fallback_attempts:
                logger.warning(f"❌ Maximum fallback attempts ({max_fallback_attempts}) exceeded, routing to error_handler")
                logger.warning(f"❌ Failed step will be marked as failed and execution will continue")
                
                # Mark the current step as failed and continue execution
                # This allows the orchestration to continue with remaining steps
                failed_step = getattr(state, 'failed_step', {})
                step_number = failed_step.get('step_number', 'unknown') if failed_step else 'unknown'
                
                # Mark step as failed in results
                if hasattr(state, 'results') and step_number != 'unknown':
                    failed_result = {
                        "success": False,
                        "message": f"Step {step_number} failed after {max_fallback_attempts} fallback attempts",
                        "error": getattr(state, 'last_error', 'API failure - max retries exceeded'),
                        "action": failed_step.get("action", "unknown"),
                        "service_id": failed_step.get("service_id", "unknown"),
                        "retry_count": fallback_attempts
                    }
                    state.results[step_number] = failed_result
                    
                    # Add to past_steps
                    if hasattr(state, 'past_steps'):
                        state.past_steps.append((failed_step, failed_result))
                    
                    # Remove from remaining_steps if it's still there
                    if hasattr(state, 'remaining_steps') and state.remaining_steps:
                        # Remove the first step if it matches the failed step
                        if state.remaining_steps and state.remaining_steps[0].get('step_number') == step_number:
                            state.remaining_steps = state.remaining_steps[1:]
                
                # Reset fallback state
                state.fallback_needed = False
                state.fallback_attempts = 0
                state.failed_step = None
                
                # Add reasoning step for max retries exceeded
                retry_reasoning = {
                    "step": len(getattr(state, 'all_reasoning_steps', [])) + 1,
                    "focus": "Max Retries Exceeded",
                    "details": f"Step {step_number} failed after {max_fallback_attempts} fallback attempts. Marking as failed and continuing with remaining steps."
                }
                if hasattr(state, 'all_reasoning_steps'):
                    state.all_reasoning_steps.append(retry_reasoning)
                
                logger.info("🔄 Continuing execution with remaining steps after max retry failure")
                return "continue"
            
            logger.info(f"🔄 API failure detected, triggering ReAct fallback (attempt {fallback_attempts + 1}/{max_fallback_attempts})")
            return "fallback"
        return "continue"
    
    def _should_continue_execution(self, state: InfraActionState) -> str:
        """
        Determine if execution should trigger error handling, continue, or complete.
        
        Args:
            state: Current execution state
            
        Returns:
            "error_handler" if critical error detected, "continue" if there are remaining steps, "complete" otherwise
        """
        # Check for critical errors first
        if getattr(state, 'error', None):
            logger.info("❌ Critical error detected, routing to error_handler")
            return "error_handler"
            
        # Check if we have any remaining steps
        if not state.remaining_steps:
            return "complete"
        
        # Get the original plan to check how many steps we should have
        orchestration_plan = state.orchestration_plan
        if orchestration_plan:
            original_steps = []
            # Handle both dict and object formats
            if isinstance(orchestration_plan, dict) and "steps" in orchestration_plan:
                original_steps = orchestration_plan["steps"]
            else:
                original_steps = []
            
            # If we've completed all the original steps (by step number), we're done
            executed_step_numbers = set()
            for step, _ in state.past_steps:
                if isinstance(step, dict) and "step_number" in step:
                    executed_step_numbers.add(step["step_number"])
                elif hasattr(step, "step_number"):
                    executed_step_numbers.add(getattr(step, "step_number", None))
                    
            original_step_numbers = set()
            for step in original_steps:
                if hasattr(step, "step_number"):
                    original_step_numbers.add(step.step_number)
                elif isinstance(step, dict) and "step_number" in step:
                    original_step_numbers.add(step["step_number"])
            
            # If we've executed all the original steps, we're done
            if all(step_num in executed_step_numbers for step_num in original_step_numbers):
                return "complete"
        
        return "continue"
    
    def _should_route_after_extract_plan(self, state: InfraActionState) -> str:
        """
        Determine if execution should route to error handler or continue after extract_plan.
        
        Args:
            state: Current execution state
            
        Returns:
            "error_handler" if critical error detected, "execute_step" otherwise
        """
        # Check for critical errors first
        if getattr(state, 'error', None):
            logger.info("❌ Critical error detected in extract_plan, routing to error_handler")
            return "error_handler"
        return "execute_step"
    
    def _should_route_after_fallback(self, state: InfraActionState) -> str:
        """
        Determine if execution should route to error handler or continue after react_fallback.
        
        Args:
            state: Current execution state
            
        Returns:
            "error_handler" if critical error detected, "check_complete" otherwise
        """
        # Check for critical errors first
        if getattr(state, 'error', None):
            logger.info("❌ Critical error detected in react_fallback, routing to error_handler")
            return "error_handler"
        return "check_complete"
    
    async def _node_react_fallback(self, state: InfraActionState):
        """Enhanced wrapper for react_fallback node function"""
        try:
            # Increment fallback attempts counter
            current_attempts = getattr(state, 'fallback_attempts', 0) + 1
            max_attempts = getattr(state, 'max_fallback_attempts', 3)
            state.fallback_attempts = current_attempts
            
            logger.info(f"🔄 ReAct fallback execution (attempt {current_attempts}/{max_attempts})")
            
            # Prepare fallback context
            orchestration_plan = state.orchestration_plan
            failed_step = getattr(state, 'failed_step', None)
            error_context = getattr(state, 'last_error', 'API failure during orchestration execution')
            
            # Create initial state for ReAct fallback
            fallback_state = {
                "messages": [HumanMessage(content=f"Execute orchestration plan via ReAct fallback due to API failure: {json.dumps(orchestration_plan, indent=2)}")],
                "orchestration_plan": orchestration_plan,
                "failed_step": failed_step,
                "error_context": error_context,
                "total_reasoning_effort": {}
            }
            
            # Execute the ReAct fallback graph
            logger.info("🔄 Starting ReAct fallback execution")
            fallback_result = await self.react_fallback_graph.ainvoke(fallback_state, {"recursion_limit": RECURSION_LIMIT})
            
            # Extract results from fallback execution
            fallback_messages = fallback_result.get("messages", [])
            reasoning_effort = fallback_result.get("total_reasoning_effort", {})
            
            # Update state with fallback results
            state.fallback_result = {
                "success": True,
                "method": "react_fallback_enhanced",
                "messages": len(fallback_messages),
                "reasoning_effort": reasoning_effort,
                "attempt": current_attempts
            }
            state.fallback_needed = False
            
            # Add reasoning steps from fallback
            if reasoning_effort:
                reasoning_step = {
                    "step": len(state.all_reasoning_steps) + 1,
                    "focus": f"ReAct Fallback Execution (Attempt {current_attempts})",
                    "details": f"ReAct fallback attempt {current_attempts} completed with {reasoning_effort.get('total_tokens', 0)} tokens and {len(fallback_messages)} messages"
                }
                state.all_reasoning_steps.append(reasoning_step)
            
            # CRITICAL FIX: Only mark steps as successful if fallback actually provided evidence of success
            # Don't create fake successful results - the fallback should only be considered successful
            # if it actually performed the orchestration actions and can prove they worked
            
            # For now, conservative approach: Don't automatically mark all steps as successful
            # The fallback should provide concrete evidence that actions were performed
            logger.warning("⚠️ ReAct fallback completed, but not automatically marking all steps as successful")
            logger.warning("⚠️ Fallback would need to provide concrete evidence of successful action execution")
            
            # Only clear remaining steps if we have concrete evidence they were handled
            # For safety, leave remaining_steps as-is to reflect actual execution status
            logger.info(f"📊 Fallback result: {len(fallback_messages)} messages, but keeping remaining steps for accurate reporting")
            
            logger.info("✅ Enhanced ReAct fallback completed successfully")
            return state
            
        except Exception as e:
            logger.error(f"Enhanced ReAct fallback failed: {str(e)}")
            logger.error(traceback.format_exc())
            
            # CRITICAL FIX: Don't create fake success results when fallback fails
            # Instead, mark the failed step properly and report the failure
            state.last_error = f"Enhanced ReAct fallback failed: {str(e)}"
            state.fallback_result = {
                "success": False,
                "method": "react_fallback_enhanced",
                "error": str(e),
                "failed_step": getattr(state, 'failed_step', None)
            }
            
            # Mark the failed step as failed (not successful)
            if hasattr(state, 'failed_step') and state.failed_step:
                step_number = state.failed_step.get('step_number', 1)
                failed_result = {
                    "success": False,
                    "message": f"Step {step_number} failed: API error + fallback failed: {str(e)}",
                    "error": str(e),
                    "action": state.failed_step.get("action", "unknown"),
                    "service_id": state.failed_step.get("service_id", "unknown")
                }
                state.results[step_number] = failed_result
                state.past_steps.append((state.failed_step, failed_result))
                
                # Remove the failed step from remaining_steps if it's still there
                if state.remaining_steps and state.remaining_steps[0] == state.failed_step:
                    state.remaining_steps = state.remaining_steps[1:]
            
            # Add reasoning step for fallback failure
            failure_reasoning = {
                "step": len(state.all_reasoning_steps) + 1,
                "focus": "ReAct Fallback Failed",
                "details": f"ReAct fallback failed after API failure: {str(e)}. Orchestration execution terminated."
            }
            state.all_reasoning_steps.append(failure_reasoning)
            
            logger.error("❌ Enhanced ReAct fallback failed - orchestration execution terminated")
            return state
    
    async def _node_extract_plan(self, state: InfraActionState):
        """Wrapper for extract_plan node function"""
        return extract_plan(state, self.llm)
    
    async def _node_execute_step(self, state: InfraActionState):
        """Wrapper for execute_step node function"""
        return await execute_step(state, self.llm)
    
    async def _node_check_complete(self, state: InfraActionState):
        """Wrapper for check_complete node function"""
        return check_complete(state, self.llm)
    
    async def _node_generate_result(self, state: InfraActionState):
        """Wrapper for generate_result node function"""
        return generate_result(state, self.llm)
    
    async def _node_error_handler(self, state: InfraActionState):
        """Wrapper for error_handler node function"""
        return error_handler(state, self.llm)
    
    async def process_request(self, request_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process an infrastructure action request with an orchestration plan.
        Enhanced with improved ReAct fallback that only triggers on API failures.
        
        Args:
            request_data: Request data containing orchestration plan and session info
            
        Returns:
            Execution result
        """
        
        start_time = time.time()
        request_id = request_data.get("request_id", str(uuid.uuid4()))
        
        try:
            # Log the request
            logger.info(f"🚀 Processing infrastructure action request: {request_id}")
            
            # Extract the orchestration plan
            orchestration_plan = request_data.get("orchestration_plan")
            if not orchestration_plan:
                logger.error("❌ No orchestration plan provided")
                return self._create_error_response("No orchestration plan provided", "Configuration Error")
            
            # Create initial state for the execution graph
            initial_state = InfraActionState(
                orchestration_plan=orchestration_plan,
                past_steps=[],
                remaining_steps=[],
                results={},
                start_time=start_time,
                all_reasoning_steps=[],
                fallback_needed=False
            )
            
            # Execute the orchestration graph
            logger.info("🔄 Starting orchestration execution")
            result = await self.execution_app.ainvoke(initial_state, {"recursion_limit": RECURSION_LIMIT})
            
            # Extract the final result from the state
            if isinstance(result, dict):
                # It's a dict-like object
                final_result = result.get('final_result', {})
                response_data = result.get('response')
            else:
                # It's the original InfraActionState object
                final_result = getattr(result, 'final_result', None) or {}
                response_data = getattr(result, 'response', None)
            
            # Use final_result if available, otherwise create response
            if final_result:
                # The generate_result node created a proper response
                response_data = final_result
                logger.info(f"✅ Using final_result from generate_result node")
            elif not response_data:
                processing_time = time.time() - start_time
                
                # Check if we used fallback
                fallback_used = getattr(result, 'fallback_result', {}).get('success', False)
                fallback_method = getattr(result, 'fallback_result', {}).get('method', 'none')
                
                # Get reasoning steps
                reasoning_steps = getattr(result, 'all_reasoning_steps', [])
                
                # Create agent result as fallback
                from agents.base_models import AgentResult, ReasoningStep, Decision
                
                agent_result = AgentResult(
                    status="success" if final_result else "completed",
                    summary=f"Executed {len(getattr(result, 'past_steps', []))} orchestration steps in {processing_time:.2f}s{' with ReAct fallback' if fallback_used else ''}",
                    reasoning_steps=[
                        ReasoningStep(
                            step=step.get("step", i),
                            focus=step.get("focus", "Processing"),
                            details=step.get("details", "Step executed")
                        ) for i, step in enumerate(reasoning_steps, 1)
                    ],
                    decision=Decision(
                        selected_option="execute_orchestration_plan",
                        llm_confidence=0.9 if not fallback_used else 0.8,
                        key_factor=f"Orchestration plan execution {'with ReAct fallback' if fallback_used else 'completed normally'}"
                    ),
                    agent_name="infra_action_enhanced",
                    output={
                        "orchestration_results": getattr(result, 'results', {}),
                        "completed_steps": len(getattr(result, 'past_steps', [])),
                        "processing_time": processing_time,
                        "fallback_used": fallback_used,
                        "fallback_method": fallback_method
                    }
                )
                response_data = agent_result.model_dump()
                logger.info(f"⚠️ Using fallback response creation")
            elif isinstance(response_data, str):
                # Convert string response to a dict if needed
                try:
                    response_data = json.loads(response_data)
                except:
                    response_data = {
                        "status": "success",
                        "message": response_data,
                        "summary": response_data,
                        "agent_name": "infra_action_enhanced",
                        "output": final_result
                    }
            
            processing_time = time.time() - start_time
            logger.info(f"✅ Completed infrastructure action request in {processing_time:.2f}s")
            return response_data
        
        except Exception as e:
            # Enhanced exception handling with categorization
            error_category = self._categorize_error(e)
            error_message = f"Error processing infrastructure action request: {str(e)}"
            technical_error = f"{error_category}: {str(e)}"
            
            logger.error(f"❌ {error_message}")
            logger.error(f"🔧 Technical details: {technical_error}")
            logger.error(traceback.format_exc())
            
            return self._create_error_response(error_message, error_category, technical_error)
    
    def _categorize_error(self, error: Exception) -> str:
        """Categorize errors for better debugging"""
        error_str = str(error).lower()
        error_type = type(error).__name__
        
        if "langgraph" in error_str or "graph" in error_str:
            return "LangGraph Error"
        elif "llm" in error_str or "openai" in error_str or "openrouter" in error_str:
            return "LLM API Error"
        elif "request" in error_str or "timeout" in error_str or "connection" in error_str:
            return "Network/API Error"
        elif "validation" in error_str or "pydantic" in error_str:
            return "Validation Error"
        elif "keyerror" in error_type.lower():
            return "Configuration Error"
        elif "orchestration" in error_str or "plan" in error_str:
            return "Orchestration Error"
        elif "simulator" in error_str or "infrastructure" in error_str:
            return "Infrastructure Error"
        else:
            return f"Infrastructure Action Error ({error_type})"
    
    def _create_error_response(self, error_message: str, error_category: str = "Unknown Error", technical_error: Optional[str] = None) -> Dict[str, Any]:
        """
        Create a standardized error response.
        Enhanced with error categorization and technical details.
        
        Args:
            error_message: The error message
            error_category: Category of the error
            technical_error: Technical error details
            
        Returns:
            Standardized error response
        """
        from agents.base_models import AgentResult, ReasoningStep, Decision
        
        response = AgentResult(
            status="error",
            summary=f"Infrastructure action failed: {error_message}",
            reasoning_steps=[
                ReasoningStep(
                    step=1,
                    focus="Error Handling",
                    details=f"{error_category}: {error_message}"
                )
            ],
            decision=Decision(
                selected_option="error",
                llm_confidence=0.0,
                key_factor=f"Error: {error_message}"
            ),
            agent_name="infra_action_enhanced",
            output={
                "error": error_message,
                "error_category": error_category,
                "technical_details": technical_error or error_message
            }
        ).model_dump()
        
        # Add technical_error and message fields for MAESTRO validation
        response["message"] = response["summary"]
        response["technical_error"] = technical_error or f"{error_category}: {error_message}"
        
        return response
    
    def shutdown(self) -> None:
        """Clean shutdown of the agent"""
        logger.info("🔌 Shutting down Enhanced Infrastructure Action Agent")
    
    def get_agent_info(self) -> Dict[str, Any]:
        """Get information about this agent"""
        return {
            "name": "Enhanced Infrastructure Action Agent",
            "version": "2.0.0",
            "description": "Enhanced infrastructure orchestration agent with ReAct fallback for API failures",
            "capabilities": [
                "Orchestration plan execution",
                "API failure detection",
                "ReAct fallback mechanism", 
                "Service deployment",
                "Service migration",
                "Service scaling",
                "Node status management",
                "Service deletion",
                "Real-time system state monitoring"
            ],
            "fallback_triggers": [
                "Connection errors",
                "Request timeouts", 
                "HTTP errors",
                "Network failures"
            ],
            "simulator_url": self.simulator_url
        }