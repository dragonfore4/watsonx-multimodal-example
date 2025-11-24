from dotenv import load_dotenv
import base64
import os
import http.client
import json
import requests
import re
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
import csv
from io import StringIO
import sys

# Load environment variables
load_dotenv()

# Fetch environment variables
watsonx_api_key = os.getenv("WATSONX_APIKEY")
project_id = os.getenv("PROJECT_ID")
ibm_cloud_iam_url = os.getenv("IAM_IBM_CLOUD_URL")
chat_url = os.getenv("IBM_WATSONX_AI_INFERENCE_URL")

# --- Constants ---
MODEL_ID = "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8"
ROOT_DIR = "seed-fish-image/fish_images" 
CSV_FILE_NAME = "Marine_Fish_Species_Formatted_updated.csv" 
GLOBAL_FISH_DETAILS: Dict[str, Dict[str, str]] = {} 

ALLOWED_FISH_SPECIES = [
    "Brownbanded bamboo shark", "Whale shark", "Zebra shark", "Coral catshark", "Blacktip reef shark",
    "Whitetip reef shark", "Leopard shark", "Spotted eagle ray", "Manta ray", "Kuhl's maskray",
    "Bluespotted ribbontail ray", "Bowmouth guitarfish", "Shovelnose guitarfish", "Commerson's frogfish",
    "Painted frogfish", "Crocodile snake eel", "Laced moray", "Fimbriated moray", "Giant moray",
    "Greyface moray eel", "Spotted garden eel", "Ribbon eel", "Scrawled filefish", "White-spotted puffer",
    "Map puffer", "Blackspotted puffer", "Stellate puffer", "Orange-lined triggerfish", "Clown triggerfish",
    "Titan triggerfish", "Spot-fin porcupinefish", "Redtoothed triggerfish", "Yellow boxfish",
    "White-spotted boxfish", "Yellowmargin triggerfish", "Blue triggerfish", "Halfmoon triggerfish",
    "Zebra turkeyfish", "Clearfin lionfish", "Red lionfish", "False stonefish", "Tassled scorpionfish",
    "Powderblue surgeonfish", "Clark's anemonefish", "Tomato clownfish", "Ocellaris clownfish",
    "Pink skunk clownfish", "Green humphead parrotfish", "Yellowback fusilier", "Yellowspotted trevally",
    "Giant trevally", "Bluefin trevally", "Bigeye trevally", "Argus grouper", "Coral hind", "Eastern triangle butterflyfish",
    "Redtail butterflyfish", "Indian vagabond butterflyfish", "Scrawled butterflyfish", "Eightband butterflyfish",
    "Latticed butterflyfish", "Humphead wrasse", "Humpback grouper", "Honeycomb grouper", "Potato cod",
    "Yellow longnose butterflyfish", "Dogtooth tuna", "Checkerboard wrasse", "Pennant coralfish",
    "Schooling bannerfish", "Bigeye snapper", "Humpnose unicorn", "Red fire goby", "Palette surgeonfish",
    "Black-sided hawkfish", "Teira batfish", "Indian Ocean oriental sweetlips", "Blue ring angelfish",
    "Emperor angelfish", "Blueface angelfish", "Royal angelfish", "Streaked spinefoot", "Great barracuda",
    "Yellowtail barracuda", "Pickhandle barracuda", "Blackfin barracuda", "Moorish idol", "Little dragonfish",
    "Indian mackerel", "Trumpetfish", "Ornate ghost pipefish"
]


# --- 1. Load Data from CSV (Local File Reading) ---

def load_csv_data(file_path: str) -> Dict[str, Dict[str, str]]:
    """Loads detailed fish data from the local CSV file into a dictionary keyed by English Name."""
    data_dict: Dict[str, Dict[str, str]] = {}
    
    try:
        with open(file_path, 'r', newline='', encoding='utf-8') as csvfile:
            reader = csv.DictReader(csvfile)
            
            required_fields = ['Fish Name', 'Scientific Name', 'Order Name', 'Physical Description', 'habitat', 'General Description']
            if not all(field in reader.fieldnames for field in required_fields):
                print(f"🛑 Error: Missing required columns in CSV. Found: {reader.fieldnames}")
                return {}

            for row in reader:
                english_name = row['Fish Name'].strip()
                data_dict[english_name] = {
                    'scientific_name': row.get('Scientific Name', '').strip(),
                    'order_name': row.get('Order Name', '').strip(),
                    'general_description': row.get('General Description', '').strip(),
                    'physical_description': row.get('Physical Description', '').strip(),
                    'habitat': row.get('habitat', '').strip()
                }
        return data_dict
    except FileNotFoundError:
        print(f"🛑 Error: CSV file '{file_path}' not found. Please ensure the file is in the correct directory.")
        return {}
    except Exception as e:
        print(f"🛑 Error processing CSV data: {e}")
        return {}


# --- 2. System Prompts สำหรับ LLM (แบ่งเป็น 2 รอบ) ---

# SYSTEM PROMPT FOR PASS 1: Visual Candidate Generation
SYSTEM_CONTENT_PASS1 = f"""
You are an expert Ichthyologist and AI assistant. Your task is to analyze the image and quickly identify up to 10 potential candidate species from the allowed list. Produce ONLY valid JSON (no markdown fences, no commentary).

Allowed species list (exact English names): {', '.join(ALLOWED_FISH_SPECIES)}

Your core task:
- Visually analyze the fish in the image (shape, pattern, color).
- Compare these features against your knowledge to determine the top 10 closest species.
- **IMPORTANT:** Set 'fish_details' to an empty dictionary, {{}}, as the detailed information will be added and validated in the next step.

Multi-candidate output specification:
1. If a fish is present and plausibly belongs to the allowed list, return up to 10 candidate species sorted by descending confidence score.
2. Each candidate must include: english_name, scientific_name, order_name, score (float 0.0-1.0), and score_reason (briefly explain the visual match).
3. If no allowed species match OR if all confidence scores are below 0.4: Set image_contains_fish = false, top_candidates = [], fish_details = {{}}.

Schema (must be strictly followed):
{{
    "image_contains_fish": <true|false>,
    "top_candidates": [
        {{
            "english_name": <string>,
            "scientific_name": <string>,
            "order_name": <string>,
            "score": <float>,
            "score_reason": <string>
        }}
    ],
    "fish_details": {{}}
}}
"""

# SYSTEM PROMPT GENERATOR FOR PASS 2: Text-based Validation (MODIFIED)
def generate_system_content_pass2(top_candidates: List[Dict[str, Any]], fish_details_ref: Dict[str, Dict[str, str]]) -> Tuple[str, str]:
    """Generates the system prompt for the second LLM call, including image data and CSV details."""
    
    # 1. Prepare the CSV data section for the prompt (Top 5 Candidates)
    ref_list = []
    
    for i, candidate in enumerate(top_candidates[:5]):
        name = candidate['english_name']
        data = fish_details_ref.get(name, {})
        if data:
            ref_list.append(f"--- CANDIDATE {i+1}: {name} (Score from Pass 1: {candidate['score']:.2f}) ---")
            ref_list.append(f"General Description: {data.get('general_description', 'N/A')}")
            ref_list.append(f"Physical Description: {data.get('physical_description', 'N/A')}")
        else:
            ref_list.append(f"--- CANDIDATE {i+1}: {name} (Score from Pass 1: {candidate['score']:.2f}) ---")
            ref_list.append(f"General Description: DATA NOT FOUND IN CSV")
            ref_list.append(f"Physical Description: DATA NOT FOUND IN CSV")
            
    reference_data_str = "\n".join(ref_list)
    
    # 2. Define the new system prompt
    system_content_pass2 = f"""
You are an expert Ichthyologist and AI assistant. Your task is to perform the final, definitive analysis of the fish in the image using both visual evidence and provided reference text from the CSV. Produce ONLY valid JSON.

--- REFERENCE DATA FROM CSV (Top Candidates) ---
{reference_data_str}
--- END REFERENCE DATA ---

--- INSTRUCTIONS ---
1. Re-analyze the original image.
2. **CRITICAL:** Compare the fish's appearance in the image against the 'General Description' and 'Physical Description' provided in the REFERENCE DATA section above.
3. Based on this rigorous comparison, **adjust the confidence scores (0.0 to 1.0) and update the 'score_reason' for all candidates.**
4. Select the candidate that is the definitive best match (Highest Score).
5. Output the final, complete JSON schema.

Final JSON structure:
- 'top_candidates': Must contain **3 to 5 highest-scoring candidates** (after validation), sorted by descending score. The 'score_reason' MUST **explicitly mention which feature(s) from the REFERENCE DATA match the image.**
- 'fish_details': Must contain the full details (english_name, scientific_name, order_name, physical_description, habitat) of the **ABSOLUTE HIGHEST-SCORING candidate (Top 1)** among the 3-5 selected candidates. The 'physical_description' and 'habitat' **MUST be the exact text copied from the REFERENCE DATA (CSV) you were provided.**

Schema (must be strictly followed):
{{
    "image_contains_fish": <true|false>,
    "top_candidates": [
        {{
            "english_name": <string>,
            "scientific_name": <string>,
            "order_name": <string>,
            "score": <float>,
            "score_reason": <string>
        }}
    ],
    "fish_details": {{
        "english_name": <string>,
        "scientific_name": <string>,
        "order_name": <string>,
        "physical_description": <string>,
        "habitat": <string>
    }}
}}
"""
    # 3. Define the user message for the final request
    user_message_pass2 = "Perform the final comparison using the image and the provided CSV Reference Data. Output the complete JSON with 3 to 5 candidates in 'top_candidates' and fully populated 'fish_details' for the absolute Top 1 candidate."
    
    return system_content_pass2, user_message_pass2


# --- Functions for IBM Watsonx AI Access ---

def get_access_token() -> Optional[str]:
    """Retrieves an access token from the IBM Cloud IAM service."""
    try:
        if not watsonx_api_key or not ibm_cloud_iam_url:
            print("Error: WATSONX_APIKEY or IAM_IBM_CLOUD_URL not set.")
            return None

        conn_ibm_cloud_iam = http.client.HTTPSConnection(ibm_cloud_iam_url)
        payload = f"grant_type=urn%3Aibm%3Aparams%3Aoauth%3Agrant-type%3Aapikey&apikey={watsonx_api_key}"
        headers = {'Content-Type': "application/x-www-form-urlencoded"}

        conn_ibm_cloud_iam.request("POST", "/identity/token", payload, headers)
        res = conn_ibm_cloud_iam.getresponse()
        data = res.read()

        if res.status == 200:
            decoded_json = json.loads(data.decode("utf-8"))
            return decoded_json.get("access_token")
        else:
            print(f"Error: Failed to retrieve token. Status code {res.status}. Response: {data.decode('utf-8')}")
            return None

    except Exception as e:
        print(f"Error getting access token: {e}")
        return None

def send_ai_request(access_token: str, pic_string: str, system_content: str, user_message: str) -> Optional[Dict[str, Any]]:
    """Sends the image and prompt to the AI model for inference, using flexible system/user content."""
    if not chat_url or not project_id:
        print("Error: IBM_WATSONX_AI_INFERENCE_URL or PROJECT_ID not set.")
        return None

    body = {
        "messages": [
            {
                "role": "system",
                "content": system_content
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_message},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{pic_string}"
                        }
                    }
                ]
            }
        ],
        "project_id": project_id,
        "model_id": MODEL_ID,
        "decoding_method": "greedy",
        "repetition_penalty": 1.1,
        "max_tokens": 10000
    }

    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {access_token}"
    }

    try:
        response = requests.post(chat_url, headers=headers, json=body, timeout=60)
        response.raise_for_status() 

        if response.text.strip():
            data = response.json()
            if 'choices' in data and len(data['choices']) > 0:
                ai_response = data['choices'][0]['message']['content']
                
                json_match = re.search(r'\{.*\}', ai_response, re.DOTALL)
                
                if json_match:
                    clean_json_str = json_match.group(0)
                else:
                    clean_json_str = ai_response.replace("```json", "").replace("```", "").strip()

                try:
                    return json.loads(clean_json_str)
                except json.JSONDecodeError as e:
                    print(f"JSONDecodeError: Failed to parse JSON. Error: {e}. String: {clean_json_str[:200]}...")
                    return None
            else:
                print("Error: No 'choices' or empty 'choices' in AI response.")
                return None
        else:
            print("Error: Response body is empty.")
            return None

    except requests.exceptions.RequestException as e:
        print(f"Request failed: {e}")
        return None
    except Exception as e:
        print(f"An unexpected error occurred during AI request: {e}")
        return None


# --- Main Logic for Two-Pass Identification (MODIFIED FOR SINGLE RUN) ---

def run_single_identification(image_path: str):
    """
    Processes a single image in two steps:
    1. Pass 1: Calls LLM for initial candidates (visual guess).
    2. Pass 2: Calls LLM again with image + CSV description for rigorous comparison.
    """
    global GLOBAL_FISH_DETAILS
    
    print(f"🐟 Starting Two-Pass analysis for: {image_path}")

    # 0. Initial Setup
    if not all([watsonx_api_key, project_id, ibm_cloud_iam_url, chat_url]):
        print("Error: Missing environment variables.")
        return

    access_token = get_access_token()
    if not access_token:
        print("Error: Could not retrieve Access Token. Stopping.")
        return

    # 0.1 Load CSV Data (จำเป็นต้องโหลดข้อมูล CSV แม้จะรันแค่รูปเดียว)
    if not GLOBAL_FISH_DETAILS:
        print(f"✅ Loading fish details from {CSV_FILE_NAME}...")
        GLOBAL_FISH_DETAILS = load_csv_data(CSV_FILE_NAME)
        if not GLOBAL_FISH_DETAILS:
            print("🛑 Cannot proceed without CSV data.")
            return
    
    # 0.2 Check and encode the image file
    picture_path = Path(image_path)
    if not picture_path.exists():
        print(f"Error: Image file not found at '{picture_path}'")
        return

    try:
        with open(picture_path, "rb") as pic_file:
            pic_base64 = base64.b64encode(pic_file.read()).decode("utf-8")
    except Exception as e:
        print(f"Error reading or encoding file: {e}")
        return

    # -------------------------------------------------------------------
    # --- PASS 1: Get Initial Candidates (Visual Guess) ---
    # -------------------------------------------------------------------
    print("\n--- PASS 1: Visual Candidate Generation (Top 10) ---")
    ai_result_pass1 = send_ai_request(access_token, pic_base64, SYSTEM_CONTENT_PASS1, "Return ONLY the JSON per schema.")
    
    if not ai_result_pass1 or not ai_result_pass1.get('top_candidates'):
        print("❌ Pass 1 failed or no candidates found. Stopping.")
        print(json.dumps(ai_result_pass1, indent=4, ensure_ascii=False) if ai_result_pass1 else "No valid JSON response from Pass 1.")
        return

    top_candidates = ai_result_pass1['top_candidates']
    print(f"✅ Pass 1 successful. Found {len(top_candidates)} initial candidates.")
    
    # -------------------------------------------------------------------
    # --- PASS 2: Text-based Validation and Final Generation ---
    # -------------------------------------------------------------------
    print("\n--- PASS 2: Rigorous Comparison (Final Top 3-5) ---")
    
    # 1. Generate the custom prompt for Pass 2
    system_content_pass2, user_message_pass2 = generate_system_content_pass2(
        top_candidates, 
        GLOBAL_FISH_DETAILS
    )

    # 2. Call LLM for final comparison
    ai_result_final = send_ai_request(access_token, pic_base64, system_content_pass2, user_message_pass2)

    # 3. Print the final combined result
    print("\n=======================================================")
    print("           🐠 FINAL IDENTIFICATION RESULT 🐠")
    print("=======================================================")
    
    if ai_result_final:
        # พิมพ์ JSON เต็มรูปแบบเพื่อการตรวจสอบ
        # print(json.dumps(ai_result_final, indent=4, ensure_ascii=False))
        
        if ai_result_final.get('top_candidates') and ai_result_final.get('fish_details'):
             final_top_candidates = ai_result_final['top_candidates']
             top_cand_name = ai_result_final['fish_details']['english_name']
             top_score = final_top_candidates[0]['score']
             
             # --- แสดงรายชื่อ Candidates ทั้งหมดใน Pass 2 ---
             print("\nValidated Candidate Details (Pass 2):")
             for i, cand in enumerate(final_top_candidates):
                  print(f"R{i+1} (Score: {cand.get('score'):.4f}): {cand.get('english_name')} - Reason: {cand.get('score_reason', 'N/A')[:90]}...")
             # --------------------------------------------------

             print("\nSummary (Validated):")
             print(f"Top 1 Candidate: **{top_cand_name}** (Final Score: {top_score:.4f})")
             print(f"Validated Candidates Count: {len(final_top_candidates)} species.")
             print("Details (Physical Description/Habitat) retrieved and confirmed by LLM from CSV.")
        
    else:
        print("Failed to get a valid JSON response from the AI in Pass 2.")
    
    print("=======================================================")


# --- Execution Block (Replace your existing __main__ block) ---
if __name__ == "__main__":
    # 🚨 เปลี่ยนชื่อไฟล์ตรงนี้เป็นชื่อรูปภาพที่คุณต้องการทดสอบ 🚨
    TEST_IMAGE_PATH = "argus-grouper-001.png" 
    
    # เราเลือกเรียกใช้ฟังก์ชัน run_single_identification
    run_single_identification(TEST_IMAGE_PATH)