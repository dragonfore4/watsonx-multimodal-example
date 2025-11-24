from dotenv import load_dotenv
import base64
import os
import http.client
import json
import requests
import re
import random
import csv
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any

# Load environment variables
load_dotenv()

# Fetch environment variables
watsonx_api_key = os.getenv("WATSONX_APIKEY")
project_id = os.getenv("PROJECT_ID")
ibm_cloud_iam_url = os.getenv("IAM_IBM_CLOUD_URL")
chat_url = os.getenv("IBM_WATSONX_AI_INFERENCE_URL")

# --- Constants ---
# MODEL_ID = "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8"
MODEL_ID = "meta-llama/llama-3-2-90b-vision-instruct"
ROOT_DIR = "seed-fish-image/fish_images"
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

# System and User Prompts
# System and User Prompts
SYSTEM_CONTENT = f"""
You are an expert Ichthyologist and AI assistant. Identify the fish in the image and produce ONLY valid JSON (no markdown fences, no commentary).

Allowed species list (exact English names): {', '.join(ALLOWED_FISH_SPECIES)}

Your core task:
- Visually analyze the fish in the image: overall body shape, head shape, mouth position, coloration, patterns, fin shapes, tail shape, presence of spines, distinctive markings, and relative proportions.
- Compare these visual features against your internal encyclopedic knowledge of each species in the allowed list.
- Use this visual comparison as the primary basis for the confidence score of each candidate.

Scoring methodology:
- For each candidate species you output, assign a confidence score between 0.0 and 1.0.
- The score must reflect how closely the **visible morphology in the image** matches your encyclopedic knowledge of that species.
- Do NOT use file names, user text, or prior frequency of species to set the score. Only the visual match + your biological knowledge.
- **STRICT RULE:** The 'english_name' output MUST be an exact match (case-sensitive, spacing-sensitive) to the name provided in the 'Allowed species list'. For example, if 'Red fire goby' is in the list, you must output 'Red fire goby', not 'Redfire Goby'.

Multi-candidate output specification:
1. If a fish is present and plausibly belongs to the allowed list, return up to 5 candidate species sorted by descending confidence score.
2. Each candidate must include:
   - english_name: exact English name from the allowed list. **(STRICTLY matching the list, including spacing)**
   - scientific_name: Latin scientific name.
   - order_name: taxonomic order in English.
   - score: float between 0.0 and 1.0.
   - score_reason: short explanation describing which visible features (shape, pattern, fins, color, etc.) support this score, and optionally which features cause uncertainty.
3. Choose the top candidate as the detailed one in fish_details and provide physical_description + habitat ONLY for that best candidate.
4. If no allowed species match OR if all confidence scores are below 0.4:
   - Set image_contains_fish = false.
   - Set top_candidates = [].
   - Set fish_details = {{}}.
5. Do NOT output species outside the allowed list. If uncertain beyond 0.4 for all allowed species, follow rule 4.
6. Ignore background, equipment, divers, or tanks. Never mention cameras, aquariums, or photo conditions. Biology and habitat must be based on your encyclopedic knowledge and focus on Thailand context where relevant.
7. JSON must be strictly valid, UTF-8, no comments, no markdown, no extra keys. The response must start with '{{' and end with '}}'.

Schema (for your reference, do not include comments in output):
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
USER_MESSAGE = "Return ONLY the JSON per schema including score_reason for each candidate explaining the assigned score."


# --- Functions for IBM Watsonx AI Access ---

def get_access_token() -> Optional[str]:
    """Retrieves an access token from the IBM Cloud IAM service."""
    try:
        if not watsonx_api_key or not ibm_cloud_iam_url:
            print("Error: WATSONX_APIKEY or IAM_IBM_CLOUD_URL not set.")
            return None

        # Establish HTTPS connection to IAM service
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

def send_ai_request(access_token: str, pic_string: str) -> Optional[Dict[str, Any]]:
    """Sends the image and prompt to the AI model for inference."""
    if not chat_url or not project_id:
        print("Error: IBM_WATSONX_AI_INFERENCE_URL or PROJECT_ID not set.")
        return None

    body = {
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_CONTENT
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": USER_MESSAGE},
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
                
                # --- ใช้ Regular Expression เพื่อ Clean JSON ---
                json_match = re.search(r'\{.*\}', ai_response, re.DOTALL)
                
                if json_match:
                    clean_json_str = json_match.group(0)
                else:
                    # Fallback cleanup for cases where the model wraps the JSON in ```json...```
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

# --- Main Logic for Batch Processing ---

def get_first_image_in_species_dirs(root_dir: str = ROOT_DIR) -> List[Tuple[str, str]]:
    """หาไฟล์รูปภาพแรกในแต่ละโฟลเดอร์ species."""
    exts = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
    root = Path(root_dir)
    if not root.exists() or not root.is_dir():
        print(f"Error: โฟลเดอร์ {root_dir} ไม่พบ")
        return []

    image_paths = []
    for species_dir in sorted(root.iterdir()):
        if species_dir.is_dir():
            found_file = next((f for f in species_dir.iterdir() if f.is_file() and f.suffix.lower() in exts), None)
            if found_file:
                # ชื่อโฟลเดอร์คือ species name ที่คาดหวัง (อาจมีไฮฟัน)
                image_paths.append((species_dir.name, str(found_file)))
            else:
                print(f"Warning: ไม่พบรูปภาพในโฟลเดอร์ {species_dir.name}")
    
    if not image_paths:
        print("Error: ไม่พบไฟล์รูปภาพในโฟลเดอร์ที่กำหนด")
    return image_paths

def run_batch_identification():
    """ดำเนินการวิเคราะห์รูปภาพปลาทั้งหมดทีละ 1 รูปต่อสายพันธุ์ และบันทึกผลลัพธ์ลง CSV."""
    if not all([watsonx_api_key, project_id, ibm_cloud_iam_url, chat_url]):
        print("Error: ขาด environment variables บางตัว. กรุณาตรวจสอบ .env")
        return

    access_token = get_access_token()
    if not access_token:
        print("Error: ไม่สามารถรับ Access Token ได้. หยุดการทำงาน.")
        return

    # 1. รวบรวมข้อมูลรูปภาพที่จะวิเคราะห์
    fish_files_to_process = get_first_image_in_species_dirs()
    if not fish_files_to_process:
        return

    # 2. เตรียมไฟล์ CSV
    csv_file_name = "fish_identification_results.csv"
    csv_header = [
        "Expected Species (Folder Name)",
        "Image Path",
        "AI Result: image_contains_fish",
        "AI Result: Top Candidate",
        "AI Result: Top Score",
        "Match Found in Top 5",
        "All Candidates (Name, Score, Rank)"
    ]

    print(f"\n--- เริ่มต้นการวิเคราะห์ {len(fish_files_to_process)} สายพันธุ์ ---")

    with open(csv_file_name, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(csv_header)
        
        for expected_species, picture_path in fish_files_to_process:
            print(f"\n-> วิเคราะห์: {expected_species} ({Path(picture_path).name})")
            
            # 🎯 แก้ไขชื่อที่คาดหวัง: เปลี่ยนไฮฟันเป็นช่องว่างสำหรับการเปรียบเทียบ (Expected Species Clean)
            expected_species_clean = expected_species.replace('-', ' ')
            
            # 3. เข้ารหัสรูปเป็น base64
            try:
                with open(picture_path, "rb") as pic_file:
                    pic_base64 = base64.b64encode(pic_file.read()).decode("utf-8")
            except FileNotFoundError:
                print(f"  Error: File '{picture_path}' not found.")
                continue

            # 4. ส่งคำขอไปยัง AI
            ai_result_json = send_ai_request(access_token, pic_base64)
            
            # 5. ประมวลผลผลลัพธ์
            # ใช้ expected_species (ชื่อโฟลเดอร์เดิม) สำหรับบันทึกใน CSV เพื่อการอ้างอิง
            row_data = [expected_species, picture_path] 
            
            if ai_result_json:
                image_contains_fish = ai_result_json.get('image_contains_fish', False)
                top_candidates = ai_result_json.get('top_candidates', [])
                
                top_candidate_name = top_candidates[0]['english_name'] if top_candidates else 'N/A'
                top_candidate_score = top_candidates[0]['score'] if top_candidates else 0.0
                
                # ตรวจสอบว่าสายพันธุ์ที่คาดหวังอยู่ใน Top 5 หรือไม่ (ใช้ชื่อที่ Clean แล้วในการเทียบ)
                match_found = any(cand.get('english_name') == expected_species_clean for cand in top_candidates)
                
                # สร้าง string สำหรับ All Candidates
                all_candidates_str = "; ".join([
                    f"R{i+1}: {cand.get('english_name')} ({cand.get('score'):.2f})"
                    for i, cand in enumerate(top_candidates)
                ])

                row_data.extend([
                    image_contains_fish,
                    top_candidate_name,
                    f"{top_candidate_score:.4f}",
                    "TRUE" if match_found else "FALSE",
                    all_candidates_str
                ])
                
                print(f"  -> AI Top 1: {top_candidate_name} (Score: {top_candidate_score:.4f})")
                print(f"  -> Match Found (Expected: {expected_species_clean}): {'✅ TRUE' if match_found else '❌ FALSE'}")
                
                # แสดงผู้ท้าชิงทั้งหมดใน Console
                if all_candidates_str:
                    print(f"  -> All Candidates: {all_candidates_str}")

            else:
                # กรณีเกิด error หรือ JSON ไม่ถูกต้อง
                row_data.extend([False, 'API/JSON ERROR', 0.0, 'ERROR', 'API/JSON ERROR'])
                print("  -> ERROR: API call failed or returned invalid JSON.")
            
            # 6. บันทึกแถวข้อมูลลงใน CSV
            writer.writerow(row_data)

    print(f"\n--- การวิเคราะห์เสร็จสมบูรณ์. ผลลัพธ์ถูกบันทึกในไฟล์: {csv_file_name} ---")


if __name__ == "__main__":
    run_batch_identification()