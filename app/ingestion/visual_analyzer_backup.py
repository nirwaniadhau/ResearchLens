from google import genai
from google.genai import types
import time
from google.genai import errors
import os


def create_gemini_client():

    gemini_api_key = os.getenv("GEMINI_API_KEY")

    return genai.Client(
        api_key=gemini_api_key
    )


MAX_RETRIES = 3
RETRYABLE_CODES = (429, 500, 503, 504)


def analyze_page_image(gemini_client, image_bytes):
    """
    Analyze a rendered PDF page using Gemini vision.
    Retries temporary errors (overload, rate limit) with backoff.
    """

    prompt = """ ... keep your existing prompt exactly as it is ... """

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = gemini_client.models.generate_content(
                model="gemini-3.8-flash",
                contents=[
                    types.Part.from_bytes(
                        data=image_bytes,
                        mime_type="image/png"
                    ),
                    prompt
                ]
            )
            return response.text or ""

        except errors.APIError as e:
            if e.code not in RETRYABLE_CODES or attempt == MAX_RETRIES:
                raise
            wait = 2 ** attempt   # 2s, then 4s
            print(f"Gemini error {e.code}, retry {attempt}/{MAX_RETRIES} in {wait}s")
            time.sleep(wait)