"""
Main entry point for the Telecom Service Assistant.

This module provides the complete AI-powered customer service system with
intelligent query routing to specialized agent subsystems.
"""

import logging
import os
import sys
from typing import Dict, Any, Optional

# Disable ChromaDB telemetry to prevent hanging
os.environ["ANONYMIZED_TELEMETRY"] = "False"

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(__file__))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('telecom_assistant.log', mode='a')
    ]
)

logger = logging.getLogger(__name__)

# Import orchestration components
try:
    from orchestration import create_telecom_graph, GraphState
    from config.config import OPENAI_API_KEY
except ImportError as e:
    logger.error(f"Failed to import required modules: {e}")
    sys.exit(1)


class TelecomServiceAssistant:
    """
    Main class for the Telecom Service Assistant.
    
    This class provides the unified interface for the AI-powered customer service
    system with intelligent query routing to specialized agent subsystems.
    """
    
    def __init__(self):
        """Initialize the Telecom Service Assistant."""
        self.graph = None
        self.chat_history = []
        self._initialize_system()
    
    def _initialize_system(self):
        """Initialize the LangGraph orchestration system."""
        try:
            logger.info("Initializing Telecom Service Assistant...")
            
            # Validate API key
            if not OPENAI_API_KEY or OPENAI_API_KEY == "your-openai-api-key-here":
                raise ValueError("OpenAI API key not properly configured")
            
            # Create the orchestration graph
            self.graph = create_telecom_graph()
            
            logger.info("Telecom Service Assistant initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize system: {str(e)}")
            raise
    
    def process_query(
        self, 
        query: str, 
        customer_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Process a customer query through the complete AI system.
        
        Args:
            query: Customer's natural language query
            customer_id: Optional customer ID for personalized responses
            
        Returns:
            Dict containing the response and metadata
        """
        try:
            logger.info(f"Processing query: {query[:100]}...")
            
            # Prepare initial state
            initial_state: GraphState = {
                "query": query,
                "customer_info": {"customer_id": customer_id} if customer_id else {},
                "chat_history": self.chat_history.copy(),
                "classification": None,
                "intermediate_responses": {},
                "final_response": None,
                "agent_used": None,
                "execution_metadata": {}
            }
            
            # Execute the graph workflow
            result = self.graph.invoke(initial_state)
            
            # Update chat history
            self.chat_history = result.get("chat_history", [])
            
            # Prepare response
            response = {
                "response": result.get("final_response", "Sorry, I couldn't process your request."),
                "classification": result.get("classification"),
                "agent_used": result.get("agent_used"),
                "success": bool(result.get("final_response"))
            }
            
            logger.info(f"Query processed successfully using {response['agent_used']}")
            return response
            
        except Exception as e:
            logger.error(f"Error processing query: {str(e)}")
            return {
                "response": (
                    "I apologize, but I encountered an error while processing your request. "
                    "Please try again or contact customer support."
                ),
                "classification": "error",
                "agent_used": "error_handler",
                "success": False
            }
    
    def get_capabilities(self) -> str:
        """
        Return a description of the assistant's capabilities.
        
        Returns:
            String describing what the assistant can help with
        """
        return """🤖 **Telecom Service Assistant Capabilities**

I can help you with a wide range of telecom services using specialized AI agents:

🧾 **Billing & Account Support** (CrewAI Agents)
• Explain billing charges and fees
• Analyze monthly usage patterns
• Optimize service plans for cost savings
• Review account history and payments

📶 **Network Troubleshooting** (AutoGen Agents)
• Diagnose connectivity issues
• Provide step-by-step repair solutions
• Coverage area analysis
• Device configuration assistance

📱 **Service Recommendations** (LangChain Agent)
• Find the best plans for your usage
• Family and business plan options
• International roaming solutions
• Data and feature comparisons

📚 **Technical Knowledge** (LlamaIndex Agent)
• Device setup instructions
• Network feature explanations (5G, VoLTE, etc.)
• APN configuration guides
• Troubleshooting documentation

**How to get started:**
Just type your question naturally! I'll automatically route it to the most appropriate AI specialist."""
    
    def reset_conversation(self):
        """Reset the conversation history."""
        self.chat_history = []
        logger.info("Conversation history reset")


def interactive_demo():
    """
    Run an interactive demo of the Telecom Service Assistant.
    """
    print("\n" + "="*60)
    print("🤖 TELECOM SERVICE ASSISTANT - Interactive Demo")
    print("="*60)
    
    try:
        # Initialize the assistant
        assistant = TelecomServiceAssistant()
        
        # Show capabilities
        print(assistant.get_capabilities())
        print("\n" + "-"*60)
        print("💬 Start chatting! (type 'quit' to exit, 'reset' to clear history)")
        print("-"*60)
        
        while True:
            # Get user input
            user_input = input("\n🧑 You: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'bye']:
                print("\n👋 Thank you for using Telecom Service Assistant!")
                break
            elif user_input.lower() == 'reset':
                assistant.reset_conversation()
                print("\n🔄 Conversation history cleared!")
                continue
            elif not user_input:
                continue
            
            # Process the query
            print("\n🤔 Processing your request...")
            result = assistant.process_query(user_input)
            
            # Display the response
            print(f"\n🤖 Assistant ({result['agent_used']}):")
            print(result['response'])
            
            # Show classification info
            if result['classification'] and result['classification'] != 'fallback':
                print(f"\n📋 Query Type: {result['classification'].replace('_', ' ').title()}")
    
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")


def run_test_queries():
    """
    Run a series of test queries to demonstrate the system capabilities.
    """
    print("\n" + "="*60)
    print("🧪 TELECOM SERVICE ASSISTANT - Test Suite")
    print("="*60)
    
    test_queries = [
        {
            "query": "Why is my bill higher this month?",
            "customer_id": "CUST001",
            "expected_agent": "CrewAI Billing"
        },
        {
            "query": "I can't get service in my basement",
            "expected_agent": "AutoGen Network"
        },
        {
            "query": "What's the best plan for international travel?",
            "expected_agent": "LangChain Service"
        },
        {
            "query": "How do I enable VoLTE on my phone?",
            "expected_agent": "LlamaIndex Knowledge"
        }
    ]
    
    try:
        assistant = TelecomServiceAssistant()
        
        for i, test in enumerate(test_queries, 1):
            print(f"\n{'-'*60}")
            print(f"Test {i}: {test['query']}")
            print(f"Expected Agent: {test['expected_agent']}")
            print(f"{'-'*60}")
            
            # Process query
            result = assistant.process_query(
                test['query'], 
                test.get('customer_id')
            )
            
            # Show results
            print(f"✅ Actual Agent: {result['agent_used']}")
            print(f"📝 Response: {result['response'][:200]}...")
            
            # Check if correct agent was used
            if test['expected_agent'].lower() in result['agent_used'].lower():
                print("✅ Routing: CORRECT")
            else:
                print("⚠️  Routing: UNEXPECTED")
        
        print(f"\n{'='*60}")
        print("🎉 Test suite completed!")
        
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")


if __name__ == "__main__":
    """Main entry point - choose between interactive demo or test suite."""
    
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        run_test_queries()
    else:
        interactive_demo()
