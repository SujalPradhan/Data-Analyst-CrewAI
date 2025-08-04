import os
import asyncio
import time
import logging
from typing import Optional, List, Union, Any, Dict
from dotenv import load_dotenv
import google.generativeai as genai

try:
    import openai
    from langchain_core.language_models.llms import LLM
    from langchain_core.callbacks.manager import CallbackManagerForLLMRun
    from langchain_core.runnables import Runnable
    from langchain_core.messages import BaseMessage
    from langchain_core.outputs import LLMResult, Generation
    LANGCHAIN_AVAILABLE = True
    
    # Try to import langchain_google_genai separately (optional)
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
        GOOGLE_GENAI_AVAILABLE = True
    except ImportError:
        ChatGoogleGenerativeAI = object
        GOOGLE_GENAI_AVAILABLE = False
        
except ImportError:
    # Fallback if langchain packages are not available
    openai = None
    LLM = object
    CallbackManagerForLLMRun = object
    ChatGoogleGenerativeAI = object
    Runnable = object
    BaseMessage = object
    LLMResult = object
    Generation = object
    LANGCHAIN_AVAILABLE = False
    GOOGLE_GENAI_AVAILABLE = False

# Load .env variables
load_dotenv()

logger = logging.getLogger(__name__)

class DirectOpenAIClient(LLM):
    """
    OpenAI-compatible LLM client using a proxy (e.g., OpenRouter, Together, or self-hosted).
    Built for CrewAI compatibility with robust async handling and retries.
    """

    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        temperature: float = 0.4,
        max_retries: int = 3,
        request_timeout: int = 60
    ):
        super().__init__()
        self.model_name = model_name
        self.temperature = temperature
        self.max_retries = max_retries
        self.request_timeout = request_timeout

        api_key = os.getenv("AIPROXY_TOKEN")
        base_url = os.getenv("API_ENDPOINT")

        if not api_key or not base_url:
            raise ValueError("AIPROXY_TOKEN and API_ENDPOINT must be set in the environment.")

        self.client = openai.OpenAI(api_key=api_key, base_url=base_url)
        logger.info(f"LLM initialized with model '{self.model_name}' via proxy at {base_url}")

    @property
    def model(self):
        """Alias for model_name to match OpenAI interface"""
        return self.model_name

    def invoke(self, prompt: Union[str, List], **kwargs) -> str:
        return asyncio.run(self.ainvoke(prompt, **kwargs))
    
    def _call(self, prompt: str, stop: list = None, **kwargs) -> str:
        """LangChain compatibility method"""
        return self.invoke(prompt, **kwargs)
    
    def __call__(self, prompt: str, **kwargs) -> str:
        """Make the client callable"""
        return self.invoke(prompt, **kwargs)

    async def ainvoke(self, prompt: Union[str, List], **kwargs) -> str:
        system_prompt = kwargs.get("system_prompt", "")
        messages = prompt if isinstance(prompt, list) else [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]

        for attempt in range(self.max_retries):
            try:
                if attempt > 0:
                    wait_time = 2 ** attempt
                    logger.warning(f"Retry {attempt}: waiting {wait_time}s before retrying")
                    await asyncio.sleep(wait_time)

                response = await self._generate_async(messages)
                return response.choices[0].message.content.strip()

            except Exception as e:
                error_str = str(e).lower()
                if any(msg in error_str for msg in ["rate limit", "quota", "429"]):
                    if attempt < self.max_retries - 1:
                        delay = 5 * (2 ** attempt)
                        logger.warning(f"Rate limit hit. Retrying after {delay}s (attempt {attempt + 1})")
                        await asyncio.sleep(delay)
                        continue
                    raise Exception("Rate limit exceeded after maximum retries.")
                logger.error(f"OpenAI proxy call failed: {e}")
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(1)
                else:
                    raise

        raise Exception("OpenAI proxy call failed after all retry attempts.")

    async def _generate_async(self, messages: List[dict]):
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=self.temperature,
                max_tokens=1000
            )
        )

    # CrewAI compatibility
    @property
    def _llm_type(self) -> str:
        return "openai_proxy_direct"

    def get_num_tokens(self, text: str) -> int:
        return len(text) // 4

    def get_num_tokens_from_messages(self, messages: List[dict]) -> int:
        return self.get_num_tokens("".join(m.get("content", "") for m in messages))

    @property
    def max_tokens(self): return 1000
    @property
    def streaming(self): return False
    @property
    def verbose(self): return False
    @property
    def callbacks(self): return []
    @callbacks.setter
    def callbacks(self, value): pass
    @property
    def metadata(self): return {}
    @metadata.setter
    def metadata(self, value): pass
    @property
    def tags(self): return []
    @tags.setter
    def tags(self, value): pass

    def bind(self, **kwargs): return self
    def with_config(self, config: dict): return self
    def with_fallbacks(self, fallbacks: List): return self


# ✅ Factory method for crew manager
def get_llm():
    """Get LLM instance - using DirectGeminiClient with Gemini 2.5 Flash"""
    
    # Get Google API key
    google_api_key = os.getenv("GOOGLE_API_KEY")
    if not google_api_key:
        raise ValueError("GOOGLE_API_KEY must be set in the environment.")
    
    # Configure Google Generative AI
    genai.configure(api_key=google_api_key)
    
    # Use our direct Gemini client with better CrewAI compatibility
    logger.info("Using DirectGeminiClient with gemini-2.5-flash")
    return DirectGeminiClient()


class DirectGeminiClient(LLM):
    """
    Direct Google Gemini client for CrewAI compatibility with Gemini 2.5 Flash and streaming support.
    Properly implements LangChain LLM interface for full compatibility.
    """
    
    # Define Pydantic fields
    model_name: str = "gemini-1.5-flash"
    temperature: float = 0.4
    enable_streaming: bool = True
    model: Any = None  # Will be set in __init__
    
    class Config:
        arbitrary_types_allowed = True  # Allow arbitrary types like genai.GenerativeModel

    def __init__(self, enable_streaming: bool = True, **kwargs):
        # Set fields before calling super().__init__()
        kwargs.setdefault('model_name', "gemini-1.5-flash")
        kwargs.setdefault('temperature', 0.4)
        kwargs.setdefault('enable_streaming', enable_streaming)
        
        # Initialize base class first with kwargs
        super().__init__(**kwargs)
        
        google_api_key = os.getenv("GOOGLE_API_KEY")
        if not google_api_key:
            raise ValueError("GOOGLE_API_KEY must be set in the environment.")
        
        genai.configure(api_key=google_api_key)
        self.model = genai.GenerativeModel(self.model_name)
        logger.info(f"Initialized DirectGeminiClient with {self.model_name}, streaming: {self.enable_streaming}")

    def _call(self, prompt: str, stop: Optional[List[str]] = None, run_manager: Optional[Any] = None, **kwargs) -> str:
        """LangChain compatibility method with streaming support"""
        try:
            # Handle different prompt formats that CrewAI might send
            if isinstance(prompt, tuple):
                # CrewAI sometimes sends ('text', 'actual_prompt')
                if len(prompt) == 2 and prompt[0] == 'text':
                    prompt_text = prompt[1]
                else:
                    # Fallback: join tuple elements
                    prompt_text = ' '.join(str(p) for p in prompt)
            elif isinstance(prompt, list):
                # Handle list of prompts
                prompt_text = ' '.join(str(p) for p in prompt)
            else:
                # Normal string prompt
                prompt_text = str(prompt)
            
            generation_config = genai.types.GenerationConfig(
                temperature=self.temperature,
                max_output_tokens=1000,
            )
            
            if self.enable_streaming:
                # Use streaming for better responsiveness
                response = self.model.generate_content(
                    prompt_text,
                    generation_config=generation_config,
                    stream=True
                )
                
                # Collect streaming response
                full_text = ""
                for chunk in response:
                    if chunk.text:
                        full_text += chunk.text
                        # Notify callback manager if available
                        if run_manager:
                            run_manager.on_llm_new_token(chunk.text)
                
                return full_text.strip()
            else:
                # Use non-streaming for simpler response handling
                response = self.model.generate_content(
                    prompt_text,
                    generation_config=generation_config,
                    stream=False
                )
                
                return response.text.strip()
            
        except Exception as e:
            logger.error(f"Gemini API call failed: {e}")
            raise

    def invoke(self, prompt: str, **kwargs) -> str:
        """Invoke method for direct calls"""
        return self._call(prompt, **kwargs)

    async def ainvoke(self, prompt: str, **kwargs) -> str:
        """Async invoke method for compatibility"""
        # For now, just run the sync version in an executor
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._call, prompt)

    def bind(self, **kwargs):
        """Bind parameters to the model"""
        # Return a new instance with updated parameters
        new_instance = DirectGeminiClient(enable_streaming=self.enable_streaming)
        for key, value in kwargs.items():
            if hasattr(new_instance, key):
                setattr(new_instance, key, value)
        return new_instance

    def with_config(self, config: dict):
        """Apply configuration to the model"""
        return self

    def with_fallbacks(self, fallbacks: List):
        """Set fallback models"""
        return self

    @property
    def _llm_type(self) -> str:
        return "google_gemini_direct"

    def get_num_tokens(self, text: str) -> int:
        # Approximate token count
        return len(text) // 4

    @property
    def max_tokens(self): return 1000
    @property
    def streaming(self): 
        return self.enable_streaming
    @property
    def verbose(self): return False
    @property
    def callbacks(self): return []
    @callbacks.setter
    def callbacks(self, value): pass
    @property
    def metadata(self): return {}
    @metadata.setter
    def metadata(self, value): pass
    @property
    def tags(self): return []
    @tags.setter
    def tags(self, value): pass


# ✅ Optional: rate-limiting wrapper
class RateLimitedLLMManager:
    def __init__(self, llm, max_retries: int = 3, base_delay: float = 1.0):
        self.llm = llm
        self.max_retries = max_retries
        self.base_delay = base_delay

    async def call_with_backoff(self, prompt: str, **kwargs):
        for attempt in range(self.max_retries):
            try:
                return await self.llm.ainvoke(prompt, **kwargs)
            except Exception as e:
                logger.warning(f"RateLimitedLLMManager error: {e}")
                if attempt < self.max_retries - 1:
                    delay = self.base_delay * (2 ** attempt)
                    await asyncio.sleep(delay)
                else:
                    raise
