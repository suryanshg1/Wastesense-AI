import cv2
import pytesseract
import numpy as np
from PIL import Image

class OCRScanner:
    """
    OCR Module to detect text on packaging.
    Uses Tesseract OCR.
    """
    def __init__(self, tesseract_cmd=None):
        print("DEBUG: OCRScanner v2 Initialized (with Gemini Fallback)")
        import shutil
        import os

        # Try to find tesseract automatically
        if tesseract_cmd:
             pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
        else:
            # Common Windows paths
            possible_paths = [
                r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                shutil.which("tesseract")
            ]
            
            for path in possible_paths:
                if path and os.path.exists(path):
                    pytesseract.pytesseract.tesseract_cmd = path
                    print(f"Tesseract found at: {path}")
                    break
        
        # Check if actually found
        try:
             pytesseract.get_tesseract_version()
        except:
             print("Warning: Tesseract not found in standard paths. Text detection will be disabled.")

        self.recycling_keywords = [
            "PET", "HDPE", "PVC", "LDPE", "PP", "PS", "OTHER",
            "RECYCLE", "COMPOST", "BIO", "GLAS", "PAPER", "ALU", "FE"
        ]
        self.tesseract_available = False
        try:
             pytesseract.get_tesseract_version()
             self.tesseract_available = True
        except:
             pass

    def scan_text(self, image):
        """
        Scans text from a PIL Image.
        Fallback to Gemini if Tesseract fails.
        """
        text = ""
        
        # 1. Try Tesseract (Local)
        if self.tesseract_available:
            try:
                # Convert PIL to CV2
                open_cv_image = np.array(image) 
                open_cv_image = open_cv_image[:, :, ::-1].copy() 
                
                # Preprocess
                gray = cv2.cvtColor(open_cv_image, cv2.COLOR_BGR2GRAY)
                _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                
                # Scan
                text = pytesseract.image_to_string(thresh, config='--psm 11')
            except Exception as e:
                print(f"Local OCR Failed: {e}")
        
        # 2. Fallback to Gemini (Cloud) if local failed or verified missing
        if not text or not text.strip():
            print("OCR: Output empty or Tesseract missing. Trying Gemini Fallback...")
            try:
                # Lazy import to avoid circular dependency issues at module level
                from src.gemini_agent import GeminiAgent
                agent = GeminiAgent()
                if agent.configured:
                    text = agent.read_text_from_image(image)
                    print(f"Gemini OCR Result: {text}")
            except Exception as e:
                print(f"Gemini OCR Fallback Failed: {e}")

        return text if text else ""

    def extract_keywords(self, text):
        """
        Extracts recycling keywords from raw text.
        """
        if not text:
            return []
            
        found_keywords = []
        words = text.split()
        
        for word in words:
            clean_word = word.strip().upper()
            # Remove punctuation
            clean_word = ''.join(e for e in clean_word if e.isalnum())
            
            for key in self.recycling_keywords:
                if key == clean_word or (len(key) > 3 and key in clean_word):
                    found_keywords.append(key)
        
        return list(set(found_keywords))

    def scan(self, image_path):
        """Legacy method for file paths"""
        return [] # Deprecated
