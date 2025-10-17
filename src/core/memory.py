# src/core/memory.py
import asyncio
from llama_index.core.memory import ChatMemoryBuffer

class UserChatMemory:
    """
    Manages chat memory for different user sessions in a thread-safe manner.
    """
    def __init__(self, token_limit: int = 7000):
        self.user_memories = {}
        self.token_limit = token_limit
        self._lock = asyncio.Lock()

    async def get_memory(self, session_id: str) -> ChatMemoryBuffer:
        """
        Retrieves or creates a chat memory buffer for a given session ID.
        """
        async with self._lock:
            if session_id not in self.user_memories:
                self.user_memories[session_id] = ChatMemoryBuffer.from_defaults(
                    token_limit=self.token_limit
                )
            return self.user_memories[session_id]

    async def reset_memory(self, session_id: str):
        """
        Resets the chat history for a given session ID.
        """
        async with self._lock:
            if session_id in self.user_memories:
                self.user_memories[session_id].reset()