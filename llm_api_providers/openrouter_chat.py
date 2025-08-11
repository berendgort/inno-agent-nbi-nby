import os
import json
import logging
from typing import Dict, List, Any, Optional, Union, Callable, Type
from pydantic import BaseModel
from dotenv import load_dotenv

# Instructor imports
import instructor
from openai import OpenAI

# Use httpx for better performance and connection pooling
import httpx

from .base_chat import BaseLLMChat, TokenUsage, ReasoningResponse, ReasoningStep, Decision
from .model_cards import get_model_card, MODEL_REGISTRY, InstructorMode

# Configure logger
logger = logging.getLogger("MAESTRO.OpenRouterChat")

# Load environment variables
load_dotenv(override=True)


class OpenRouterChat(BaseLLMChat):
    """
    OpenRouter client optimized for maximum speed.
    
    Features:
    ⚡ Ultra-fast httpx client with connection pooling
    🎯 Instructor-powered structured outputs 
    🔧 Provider-agnostic design with optimal routing
    📊 Efficient token usage tracking
    🧠 Memory management with configurable size
    🔄 Streamlined error handling
    """
    
    # Class-level HTTP client for connection reuse across instances
    _http_client: Optional[httpx.Client] = None
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "qwen/qwen3-235b-a22b",
        temperature: float = 0.05,
        max_completion_tokens: int = 40000,
        memory_size: int = 10,
        agent_name: str = "unnamed_agent",
        provider: Optional[str] = None,
        reasoning_format: str = "parsed",
        reasoning_effort: str = "default"
    ):
        """
        Initialize OpenRouter client optimized for speed.
        """
        super().__init__()
        
        # API configuration
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY environment variable required")
        
        # Model environment override
        env_model = os.getenv("MAESTRO_MODEL_NAME")
        if env_model:
            model = env_model
            logger.info(f"🔄 Using model from MAESTRO_MODEL_NAME: {model}")
        
        self.model = model
        self.agent_name = agent_name
        self.reasoning_format = reasoning_format
        self.reasoning_effort = reasoning_effort
        
        # Get model card for configuration
        self.model_card = get_model_card(model)
        if not self.model_card:
            # Graceful fallback for unknown models
            logger.warning(f"⚠️ Model {model} not found in model cards. Using fallback configuration.")
            
            # Create a basic fallback model card
            from .model_cards import ModelCard, ModelProvider, ModelCapability, ModelLimits
            self.model_card = ModelCard(
                model_id=model,
                name=f"Unknown Model ({model})",
                provider=ModelProvider.CEREBRAS,  # Default fallback provider
                family="Unknown",
                capabilities=[ModelCapability.STRUCTURED_OUTPUTS, ModelCapability.TOOL_CALLING],
                recommended_temperature=0.7,
                recommended_max_tokens=40000,
                limits=ModelLimits(context_length=128000, max_completion_tokens=8192),
                description=f"Fallback configuration for unknown model: {model}"
            )
        
        # Provider selection from model card
        if provider:
            self.provider = provider
        else:
            self.provider = self.model_card.provider.value
        
        # Configuration from model card
        self.temperature = temperature if temperature != 0.5 else self.model_card.recommended_temperature
        self.max_completion_tokens = self.model_card.recommended_max_tokens if max_completion_tokens == 40000 else max_completion_tokens
        
        # Initialize HTTP client for optimal performance
        self._ensure_http_client()
        
        # Initialize Instructor client using optimized pattern
        self.instructor_client = None
        self.base_client = None
        
        if self.model_card.supports_structured_outputs and self.model_card.instructor_config:
            self._initialize_instructor_client()
        else:
            # Fallback to regular OpenAI client for non-structured outputs
            self._initialize_base_client()
        
        # Memory and capabilities
        self.memory = []
        self.memory_size = memory_size
        self.system_message = {"role": "system", "content": "You are a helpful assistant."}
        
        # Model capabilities
        self.is_reasoning_model = self.model_card.is_reasoning_model
        self.supports_structured_outputs = self.model_card.supports_structured_outputs
        
        # Minimal logging for speed
        logger.info(f"🌐 {model} via {self.provider} | Mode: {self.model_card.instructor_config.mode.value if self.model_card.instructor_config else 'None'}")
    
    @classmethod
    def _ensure_http_client(cls) -> None:
        """Ensure HTTP client is initialized with optimal settings"""
        if cls._http_client is None:
            cls._http_client = httpx.Client(
                timeout=30.0,  # Reduced timeout for faster failures
                limits=httpx.Limits(
                    max_keepalive_connections=20,
                    max_connections=100,
                    keepalive_expiry=30.0
                ),
                headers={
                    "HTTP-Referer": "https://github.com/berend-gort/inno-agentic-orchestration",
                    "X-Title": "Inno Agentic Orchestration"
                }
            )
    
    def _initialize_instructor_client(self) -> None:
        """Initialize Instructor client optimized for speed"""
        try:
            # Direct to working method for optimal speed
            base_client = OpenAI(
                api_key=self.api_key,
                base_url="https://openrouter.ai/api/v1"
            )
            
            # Get instructor mode from model card configuration
            instructor_config = self.model_card.instructor_config
            mode_mapping = {
                InstructorMode.JSON_MODE: instructor.Mode.JSON,
                InstructorMode.TOOLS: instructor.Mode.TOOLS
            }
            mode = mode_mapping.get(instructor_config.mode, instructor.Mode.TOOLS)
            
            self.instructor_client = instructor.patch(base_client, mode=mode)
            self.base_client = base_client
            
        except Exception as e:
            logger.error(f"❌ Instructor initialization failed: {e}")
            self._initialize_base_client()
    
    def _initialize_base_client(self) -> None:
        """Initialize base OpenAI client for OpenRouter"""
        self.base_client = OpenAI(
            api_key=self.api_key,
            base_url="https://openrouter.ai/api/v1",
            default_headers={
                "HTTP-Referer": "https://github.com/berend-gort/inno-agentic-orchestration",
                "X-Title": "Inno Agentic Orchestration"
            }
        )

    def _track_usage_from_response(self, response) -> None:
        """Extract and track token usage from OpenAI response objects"""
        if hasattr(response, 'usage') and response.usage:
            usage_data = response.usage
            token_usage = TokenUsage(
                prompt_tokens=getattr(usage_data, 'prompt_tokens', 0),
                completion_tokens=getattr(usage_data, 'completion_tokens', 0),
                total_tokens=getattr(usage_data, 'total_tokens', 0),
                reasoning_tokens=getattr(usage_data, 'reasoning_tokens', 0)
            )
            self.total_token_usage.add_usage(token_usage)

    def _make_request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Execute OpenRouter API request with optimal performance"""
        # Log API usage for traceability
        self._log_seed_usage("openrouter_api_call")
        
        # Debug max_tokens being sent
        if "max_tokens" in payload:
            logger.info(f"🔧 DEBUG: Sending max_tokens={payload['max_tokens']} to OpenRouter")
        
        # Official docs + speed optimization
        payload["provider"] = {"only": [self.provider], "require_parameters": True}
        
        # Add seed for reproducibility
        seed = self._get_maestro_seed()
        if seed:
            try:
                payload["seed"] = int(seed)
            except (ValueError, TypeError):
                pass  # Skip invalid seeds silently for speed
        
        try:
            # Use optimized httpx client with connection pooling
            response = self._http_client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=payload
            )
            response.raise_for_status()
            
            result = response.json()
            
            # Efficient token usage tracking
            if "usage" in result:
                usage_data = result["usage"]
                token_usage = TokenUsage(
                    prompt_tokens=usage_data.get("prompt_tokens", 0),
                    completion_tokens=usage_data.get("completion_tokens", 0),
                    total_tokens=usage_data.get("total_tokens", 0),
                    reasoning_tokens=usage_data.get("reasoning_tokens", 0)
                )
                self.total_token_usage.add_usage(token_usage)
            
            return result
            
        except httpx.HTTPStatusError as e:
            # Streamlined error handling for speed
            error_details = self._parse_openrouter_error(e.response)
            
            # Handle specific error types quickly
            if e.response.status_code == 400:
                raise ValueError(f"Bad Request (400): {error_details.get('message', 'Invalid parameters')}")
            elif e.response.status_code == 401:
                raise ValueError(f"Authentication Error (401): Invalid API key")
            elif e.response.status_code == 402:
                raise ValueError(f"Payment Required (402): Insufficient credits")
            elif e.response.status_code == 429:
                raise ValueError(f"Rate Limited (429): Too many requests")
            elif e.response.status_code == 502:
                raise ValueError(f"Provider Error (502): {self.provider} is down")
            else:
                raise ValueError(f"OpenRouter API Error ({e.response.status_code}): {error_details.get('message', str(e))}")
        
        except Exception as e:
            raise ValueError(f"Network error: {str(e)}")
    
    def _parse_openrouter_error(self, response) -> Dict[str, Any]:
        """Fast OpenRouter error response parsing"""
        try:
            if response.content:
                error_data = response.json()
                if "error" in error_data:
                    error_info = error_data["error"]
                    return {
                        "code": error_info.get("code", response.status_code),
                        "message": error_info.get("message", "Unknown error"),
                        "metadata": error_info.get("metadata", {})
                    }
                else:
                    return {
                        "code": response.status_code,
                        "message": str(error_data),
                        "metadata": {}
                    }
            else:
                return {
                    "code": response.status_code,
                    "message": f"HTTP {response.status_code}",
                    "metadata": {}
                }
        except (ValueError, json.JSONDecodeError):
            return {
                "code": response.status_code,
                "message": response.text if response.text else f"HTTP {response.status_code}",
                "metadata": {}
            }
    
    def set_system_message(self, content: str) -> None:
        """Set system message for agent instructions"""
        self.system_message = {"role": "system", "content": content}
    
    def add_to_memory(self, role: str, content: Union[str, Dict[str, Any]]) -> None:
        """Add message to conversation memory with size management"""
        if isinstance(content, dict) and "content" in content:
            message = {"role": role, **content}
        else:
            message = {"role": role, "content": content}
        
        self.memory.append(message)
        
        # Maintain memory size limit efficiently
        if len(self.memory) > self.memory_size:
            self.memory = self.memory[-self.memory_size:]
    
    def get_memory(self) -> List[Dict[str, Any]]:
        """Get current conversation including system message"""
        return [self.system_message] + self.memory
    
    def clear_memory(self) -> None:
        """Reset conversation memory"""
        self.memory = []
    
    def set_provider(self, provider: str) -> None:
        """Change provider for subsequent requests"""
        self.provider = provider
    
    def get_provider(self) -> str:
        """Get current provider"""
        return self.provider

    def generate_text(
        self,
        messages: List[Dict[str, Any]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_completion_tokens: Optional[int] = None,
        store_in_memory: bool = False
    ) -> str:
        """
        Generate simple text responses using OpenRouter's chat completions endpoint.
        
        Based on OpenRouter quickstart documentation:
        https://openrouter.ai/docs/quickstart
        
        Args:
            messages: List of message dictionaries with 'role' and 'content'
            model: Optional model override
            temperature: Optional temperature override  
            max_completion_tokens: Optional token limit override
            store_in_memory: Whether to store the conversation in memory
            
        Returns:
            Generated text response as string
        """
        try:
            # Use base client for simple text generation
            client_to_use = self.base_client or self.instructor_client
            
            if not client_to_use:
                raise ValueError("No OpenAI client available for text generation")
            
            # Store user message in memory if requested
            if store_in_memory and messages:
                last_user_msg = None
                for msg in reversed(messages):
                    if msg.get("role") == "user":
                        last_user_msg = msg.get("content", "")
                        break
                if last_user_msg:
                    self.add_to_memory("user", last_user_msg)
                    # Use memory instead of provided messages
                    messages = self.get_memory()
            
            # Make request following OpenRouter documentation pattern
            response = client_to_use.chat.completions.create(
                model=model or self.model,
                messages=messages,
                temperature=temperature if temperature is not None else self.temperature,
                max_tokens=max_completion_tokens or self.max_completion_tokens,
                extra_body={"provider": {"only": [self.provider], "require_parameters": True}}
            )
            
            # Track token usage
            self._track_usage_from_response(response)
            
            # Extract content
            content = response.choices[0].message.content or "No response content"
            
            # Store assistant response in memory if requested
            if store_in_memory:
                self.add_to_memory("assistant", content)
            
            return content
            
        except Exception as e:
            logger.error(f"❌ Text generation failed: {e}")
            raise

    def _tool_reasoning(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        tool_choice: Union[str, Dict[str, Any]] = "auto",
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_completion_tokens: Optional[int] = None,
        span_name: Optional[str] = None
    ) -> Any:
        """
        INTERNAL METHOD - Run tool-based reasoning with tracing.
        Used by infra action agent for ReAct fallback.
        """
        try:
            # Build optimized payload
            payload = {
                "model": model or self.model,
                "messages": messages,
                "temperature": temperature if temperature is not None else self.temperature,
                "max_completion_tokens": max_completion_tokens or self.max_completion_tokens,
                "tools": tools,
                "tool_choice": tool_choice if tool_choice != "auto" else None
            }
            
            # Remove None values for cleaner payload
            payload = {k: v for k, v in payload.items() if v is not None}
            
            # Make the API request
            response = self._make_request(payload)
            
            # Track usage
            self._track_usage_from_response(response)
            
            return response
            
        except Exception as e:
            self.logger.error(f"Tool reasoning failed: {str(e)}")
            raise e
    
    def react_json_reasoning(
        self,
        messages: List[Dict[str, Any]],
        response_model: Type[BaseModel] = ReasoningResponse,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_completion_tokens: Optional[int] = None,
        max_retries: Optional[int] = None
    ) -> Any:
        """
        Generate structured JSON responses with optimal speed.
        """
        if not self.supports_structured_outputs:
            raise ValueError(f"Model {self.model} does not support structured outputs")
        
        if not self.instructor_client:
            raise ValueError(f"Instructor client not initialized for model {self.model}")
        
        # Set defaults from model card
        if max_retries is None:
            max_retries = self.model_card.instructor_config.max_retries
        
        try:
            # Debug token limits for structured outputs
            actual_max_tokens = max_completion_tokens or self.max_completion_tokens
            logger.info(f"🔧 DEBUG: Structured output using max_tokens={actual_max_tokens}, model={model or self.model}, provider={self.provider}")
            
            # Official docs + speed optimization
            response = self.instructor_client.chat.completions.create(
                model=model or self.model,
                messages=messages,
                response_model=response_model,
                temperature=temperature if temperature is not None else self.temperature,
                max_tokens=actual_max_tokens,
                max_retries=max_retries,
                extra_body={"provider": {"only": [self.provider], "require_parameters": True}}
            )
            
            # Track token usage from Instructor response
            if hasattr(response, '_raw_response'):
                self._track_usage_from_response(response._raw_response)
            elif hasattr(response, '__instructor_meta__') and hasattr(response.__instructor_meta__, 'raw_response'):
                self._track_usage_from_response(response.__instructor_meta__.raw_response)
            
            return response
            
        except Exception as e:
            logger.error(f"❌ Structured output generation failed: {e}")
            raise
    
    def tool_use_with_reasoning(
        self,
        user_message: str,
        tools: List[Dict[str, Any]],
        available_functions: Dict[str, Callable],
        tool_choice: Union[str, Dict[str, Any]] = "auto",
        store_in_memory: bool = True,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_completion_tokens: Optional[int] = None,
        tool_invocation_context: Optional[Any] = None
    ) -> str:
        """
        Execute complete tool use cycle with optimized performance.
        """
        if not user_message:
            raise ValueError("user_message cannot be empty")
        
        # Handle empty tools case efficiently
        if not tools:
            if store_in_memory:
                self.add_to_memory("user", user_message)
            
            messages = self.get_memory()
            payload = {
                "model": model or self.model,
                "messages": messages,
                "temperature": temperature if temperature is not None else self.temperature,
                "max_tokens": max_completion_tokens or self.max_completion_tokens
            }
            
            response = self._make_request(payload)
            content = response["choices"][0]["message"]["content"] or "No response content"
            
            if store_in_memory:
                self.add_to_memory("assistant", content)
            
            return content
        
        if not available_functions:
            raise ValueError("available_functions required when tools provided")
        
        # Add user message and get conversation
        if store_in_memory:
            self.add_to_memory("user", user_message)
        
        messages = self.get_memory()
        
        # Use base client for tool calling (not instructor)
        client_to_use = self.base_client or self.instructor_client
        
        tool_response = client_to_use.chat.completions.create(
            model=model or self.model,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice if tool_choice != "auto" else None,
            temperature=temperature if temperature is not None else self.temperature,
            max_tokens=max_completion_tokens or self.max_completion_tokens,
            extra_body={"provider": {"only": [self.provider], "require_parameters": True}}
        )
        
        # Track token usage from tool calling response
        self._track_usage_from_response(tool_response)
        
        assistant_message = tool_response.choices[0].message
        
        # Process tool calls if present
        if assistant_message.tool_calls:
            working_messages = messages + [assistant_message.model_dump()]
            
            # Execute each tool call
            for tool_call in assistant_message.tool_calls:
                function_name = tool_call.function.name
                if function_name in available_functions:
                    try:
                        args = json.loads(tool_call.function.arguments)
                        function_to_call = available_functions[function_name]
                        
                        # Handle LangChain tools
                        if hasattr(function_to_call, '_run'):
                            result = function_to_call._run(tool_invocation_context, **args, config={})
                        else:
                            result = function_to_call(**args)
                    except Exception as e:
                        result = f"Error: {str(e)}"
                    
                    # Add tool result
                    working_messages.append({
                        "role": "tool",
                        "content": str(result),
                        "tool_call_id": tool_call.id
                    })
            
            # Final response generation
            final_response = client_to_use.chat.completions.create(
                model=model or self.model,
                messages=working_messages,
                temperature=temperature if temperature is not None else self.temperature,
                max_tokens=max_completion_tokens or self.max_completion_tokens,
                extra_body={"provider": {"only": [self.provider], "require_parameters": True}}
            )
            
            # Track token usage from final response
            self._track_usage_from_response(final_response)
            
            final_content = final_response.choices[0].message.content
            
            if store_in_memory:
                self.add_to_memory("assistant", final_content)
            
            return final_content
        else:
            # No tool calls, return direct response
            content = assistant_message.content
            
            if store_in_memory:
                self.add_to_memory("assistant", content)
            
            return content
    
    def get_available_models(self) -> Dict[str, Dict[str, str]]:
        """Get available models from model cards"""
        available = {}
        for model_id, model_card in MODEL_REGISTRY.items():
            key = model_card.name.lower().replace(" ", "_").replace("(", "").replace(")", "")
            available[key] = {
                "provider": "openrouter",
                "model_id": f"openrouter/{model_id}",
                "description": model_card.description[:100] + "..." if len(model_card.description) > 100 else model_card.description
            }
        return available
    
    @classmethod
    def close_http_client(cls) -> None:
        """Close the shared HTTP client"""
        if cls._http_client is not None:
            cls._http_client.close()
            cls._http_client = None 