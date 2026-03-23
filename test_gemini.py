
import os
from dotenv import load_dotenv
from src.gemini_agent import GeminiAgent
from PIL import Image

load_dotenv()
print("--- Gemini Connection Test ---")

key = os.getenv("GEMINI_API_KEY")
print(f"Key Found: {'Yes' if key else 'No'}")
if key:
    print(f"Key Prefix: {key[:5]}...")

agent = GeminiAgent()
if agent.configured:
    print("Agent Configured. Sending Test Request...")
    # Create a dummy image (black square) just to test connectivity
    img = Image.new('RGB', (100, 100), color = 'red')
    
    try:
        desc = agent.describe_object(img)
        print(f"Response Received: {desc}")
    except Exception as e:
        print(f"Runtime Error: {e}")
else:
    print("Agent NOT Configured.")
