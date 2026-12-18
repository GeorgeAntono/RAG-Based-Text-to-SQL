import os
import time
from google import genai
from google.genai import types, Client
from google.genai.types import GenerateContentConfig
from dotenv import load_dotenv
load_dotenv(override=True)

GEMINI_API = os.getenv("GEMINI_API")
GOOGLE_CLOUD_PROJECT=os.getenv("GOOGLE_CLOUD_PROJECT")
GOOGLE_CLOUD_LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION")
GOOGLE_GENAI_USE_VERTEXAI= os.getenv("GOOGLE_GENAI_USE_VERTEXAI")

def call_model(prompt: str, max_retries: int = 10, delay: int = 2) -> str:
    """
    Generate model output with retry logic.
    """
    if GOOGLE_GENAI_USE_VERTEXAI in (1,"1"):
        print("Using VERTEXAI.")
        response = google_cloud_call_model(prompt)
        return response
    else:
        print("Using GEMINI API.")
        attempt = 0
        while attempt < max_retries:
            try:
                response = safe_call_model(prompt)
                if "503" in response:
                    raise Exception("503 error in response")
                return response
            except Exception as e:
                err = str(e).lower()
                is_503 = "503" in err or "service unavailable" in err
                is_429 = "429" in err or  "RESOURCE_EXHAUSTED" in err
                if is_503 or is_429:
                    print(f"⚠️ Attempt {attempt + 1}/{max_retries} failed: {e}")
                    time.sleep(delay * (attempt + 1))  # exponential-ish backoff
                    attempt += 1
                    if attempt % 5 == 0:
                        print("🧊 Cooling down (30 sec)")
                        time.sleep(30)
                else:
                    attempt = max_retries
                    print(f"⚠️ Non-503 error (attempt {attempt}/{max_retries}): {e}")

        raise RuntimeError("❌ Max retries exceeded in call_model")

def safe_call_model(prompt: str) -> str:
    """
    Calls the Gemini model with a specific API key.
    """
    client = genai.Client(api_key=GEMINI_API)
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    return response.text.strip()

def google_cloud_call_model(prompt):
    client = Client(
        vertexai=True,
        project=GOOGLE_CLOUD_PROJECT,
        location=GOOGLE_CLOUD_LOCATION,
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(
                initial_delay=1.0,
                attempts=5,
                http_status_codes=[408, 429, 500, 502, 503, 504],
            ),
            timeout=120 * 1000,
        ),
    )
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=GenerateContentConfig(
            temperature=1.0,
            max_output_tokens=50000
        )
    )
    return response.text.strip()


if __name__ == "__main__":
    client = genai.Client(api_key=GEMINI_API)

    # Fetch metadata for the specific model
    model_info = client.models.get(model="gemini-2.5-flash")

    print(f"Default Temperature: {model_info.temperature}")
    print(f"TopP: {model_info.top_p}")
    print(f"TopK: {model_info.top_k}")