
import requests
import json
import os

url = 'http://127.0.0.1:5001/predict'
img_path = r'C:/Users/ranch/.gemini/antigravity/brain/85235085-894e-47f1-92cd-625df19f7663/uploaded_media_1770296690594.png'

try:
    with open(img_path, 'rb') as f:
        files = {'file': f}
        response = requests.post(url, files=files)
    
    with open('client_response.json', 'w') as f:
        f.write(json.dumps(response.json(), indent=2))
        
    print("Done.")

except Exception as e:
    print(f"Error: {e}")
