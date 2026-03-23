
import os
import google.generativeai as genai
from PIL import Image

class GeminiAgent:
    def __init__(self):
        self.api_key = os.getenv("GEMINI_API_KEY")
        self.configured = False
        
        if self.api_key:
            try:
                genai.configure(api_key=self.api_key)
                # Use Flash for speed
                self.model = genai.GenerativeModel('gemini-flash-latest')
                self.configured = True
                print("✅ Gemini API Configured Successfully")
            except Exception as e:
                print(f"❌ Gemini Configuration Failed: {e}")
        else:
            print("⚠️ No GEMINI_API_KEY found. Gemini features disabled.")

    def verify_and_correct(self, image, predicted_class, confidence):
        """
        Unified Supervisor Mode:
        Checks every image. Returns JSON with correction if needed.
        """
        if not self.configured:
            return None

        prompt = (
            f"You are a waste management supervisor. "
            f"My vision model predicts this image is '{predicted_class}' with {confidence:.2f} confidence. "
            f"1. Is this prediction correct? "
            f"2. If NO, what is the actual waste class? (Choose from: glass, paper, cardboard, plastic, metal, trash, clothes, shoes, battery, organic). "
            f"3. Provide a brief visual reason. "
            f"Return purely valid JSON with this structure: "
            f"{{ 'is_correct': boolean, 'corrected_class': string (or null), 'message': string }}"
        )

        try:
            # Force JSON response
            response = self.model.generate_content([prompt, image], generation_config={"response_mime_type": "application/json"})
            return response.text.strip()
        except Exception as e:
            print(f"Gemini Supervisor Error: {e}")
            return None

    def read_text_from_image(self, image):
        """
        OCR Fallback: Asks Gemini to read text from the image.
        """
        if not self.configured:
            return None
        
        prompt = "Read all visible text on this packaging or object. Return ONLY the text found, line by line. If no text is visible, say 'None'."
        
        try:
            response = self.model.generate_content([prompt, image])
            text = response.text.strip()
            if "None" in text and len(text) < 10:
                return None
            return text
        except Exception as e:
            print(f"Gemini OCR Error: {e}")
            return None
