import os
import requests
import google.generativeai as genai
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# List all models you can access
models = genai.list_models()
for m in models:
    print(m.name, m.supported_generation_methods)
    # ---------------------- LOAD ENV ----------------------
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    QDRANT_URL = os.getenv("QDRANT_URL")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
    STADIA_API_KEY = os.getenv("STADIA_API_KEY")  # Your Stadia Maps API key

    # ---------------------- CHECK GEMINI ----------------------
    def check_gemini():
        try:
            genai.configure(api_key=GOOGLE_API_KEY)
            model = genai.GenerativeModel("gemini-2.5-flash")
            resp = model.generate_content("Say 'OK'")
            return True, resp.text
        except Exception as e:
            return False, str(e)

    # ---------------------- CHECK QDRANT ----------------------
    def check_qdrant():
        try:
            qdrant = QdrantClient(
                url=QDRANT_URL,
                api_key=QDRANT_API_KEY
            )
            return True, qdrant.get_collections()
        except Exception as e:
            return False, str(e)

    # ---------------------- CHECK STADIA MAPS ----------------------
    def check_stadia():
        try:
            url = "https://api.stadiamaps.com/geocoding/v1/search"
            params = {
                "text": "Karachi",
                "api_key": STADIA_API_KEY
            }
            r = requests.get(url, params=params)
            data = r.json()
            if r.status_code == 200 and data.get("features"):
                return True, data["features"][0]["properties"]["label"]
            else:
                return False, data
        except Exception as e:
            return False, str(e)

    # ---------------------- RUN ALL ----------------------
    print("\n🟢 Checking Gemini:", check_gemini())
    print("\n🟡 Checking Stadia Maps:", check_stadia())
    print("\n🟠 Checking Qdrant:", check_qdrant())
