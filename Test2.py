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
    "Greyface moray eel", "Spotted garden eel", "Ribbon eel", "Scrawled filefish", "White spotted puffer",
    "Map puffer", "Blackspotted puffer", "Stellate puffer", "Orangelined triggerfish", "Clown triggerfish",
    "Titan triggerfish", "Spotfin porcupinefish", "Redtoothed triggerfish", "Yellow boxfish",
    "Whitespotted boxfish", "Yellowmargin triggerfish", "Blue triggerfish", "Halfmoon triggerfish",
    "Zebra turkeyfish", "Clearfin lionfish", "Red lionfish", "False stonefish", "Tassled scorpionfish",
    "Powderblue surgeonfish", "Clark's anemonefish", "Tomato clownfish", "Ocellaris clownfish",
    "Pink skunk clownfish", "Green humphead parrotfish", "Yellowback fusilier", "Yellowspotted trevally",
    "Giant trevally", "Bluefin trevally", "Bigeye trevally", "Argus grouper", "Coral hind", "Eastern triangle butterflyfish",
    "Redtail butterflyfish", "Indian vagabond butterflyfish", "Scrawled butterflyfish", "Eightband butterflyfish",
    "Latticed butterflyfish", "Humphead wrasse", "Humpback grouper", "Honeycomb grouper", "Potato cod",
    "Yellow longnose butterflyfish", "Dogtooth tuna", "Checkerboard wrasse", "Pennant coralfish",
    "Schooling bannerfish", "Bigeye snapper", "Humpnose unicorn", "Red fire goby", "Palette surgeonfish",
    "Black sided hawkfish", "Teira batfish", "Indian Ocean oriental sweetlips", "Blue ring angelfish",
    "Emperor angelfish", "Blueface angelfish", "Royal angelfish", "Streaked spinefoot", "Great barracuda",
    "Yellowtail barracuda", "Pickhandle barracuda", "Blackfin barracuda", "Moorish idol", "Little dragonfish",
    "Indian mackerel", "Trumpetfish", "Ornate ghost pipefish"
]

# **--- Base Description for LLM ---**
FISH_BASE_DESCRIPTION = """
Argus grouper Large, robust body, reddish-brown to golden, covered in numerous iridescent blue spots with darker borders.
Bigeye snapper  Pinkish-red body, large eyes, forked tail, deep body with a steep head profile.
Bigeye trevally Silvery body, compressed and deep, with very large eyes; often exhibits a yellow pectoral fin.
Black sided hawkfish  Small, elongated body; white or pale grey with a broad black lateral stripe; often perches on corals.
Blackfin barracuda  Long, slender, silvery body with small dark bars on the side; blackish tips on second dorsal and anal fins.
Blackspotted puffer Oval body, covered in prominent black spots; capable of inflation; lacks scales.
Blacktip reef shark Pale grey body, recognizable by conspicuous black tips on all fins, especially the first dorsal fin.
Blue ring angelfish Blue body with thin dark vertical lines; juveniles have a unique, striking blue and white ring pattern.
Blue triggerfish  Deep, oval body; scales form plates; predominantly electric blue to purple coloration.
Blueface angelfish  Large, oval body; blue coloration with a distinctive blue-edged black mask across the eyes.
Bluefin trevally  Silvery body with dark spots; compressed, angular head; characterized by electric blue fins.
Bluespotted ribbontail ray  Flat, disc-shaped body (ray); brownish to yellow, covered in bright blue spots; has a short, thick tail.
Bowmouth guitarfish Large, shark-like ray with a flattened head and a broad, arched 'bow' mouth; thick body.
Brownbanded bamboo shark  Slender body, pale brown to yellowish, with prominent dark brown or black bands when young.
Checkerboard wrasse Elongated body; green or brown with a pattern resembling a checkerboard due to dark-edged scales.
Clark's anemonefish Oval, stocky body; dark brown/black with two or three white or yellowish vertical bars.
Clearfin lionfish Reddish-brown with numerous vertical stripes; distinguished by clear/white membranes on pectoral fins.
Clown triggerfish Oval, flattened body; black upper body and white underside with large black spots on the belly.
Commerson's frogfish  Globular, thick body, often camouflaged; bumpy skin; possesses a lure (esca/illicium) on its head.
Coral catshark  Slender, elongated body; brown with dark saddle-like markings and numerous small white spots.
Coral hind  Deep, robust body; reddish-orange covered in many small bright blue spots.
Crocodile snake eel Very long, cylindrical, snake-like body; yellowish-brown with dark bands and spots.
Dogtooth tuna Sleek, torpedo-shaped body; dark metallic blue back; large, powerful jaws with sharp, conical teeth.
Eastern triangle butterflyfish  Disc-shaped body, white with black vertical lines; distinct black triangular patch covering the snout/eyes.
Eightband butterflyfish Deep, compressed body; white to yellow with eight distinct black vertical bands.
Emperor angelfish Large, robust body; striking pattern of yellow and blue horizontal stripes (Adult).
False stonefish Camouflaged, stout body covered in fleshy tassels and warts; often mimics rock or algae.
Fimbriated moray  Eel-like body; mottled brown and yellow/green; fringed (fimbriated) nostril flaps.
Giant moray Largest moray eel; thick, elongated, snake-like body; mottled brown/green/black; large mouth.
Giant trevally  Very large, deep, powerful body; silvery-grey, with a blunt head profile and broad scutes on the tail base.
Great barracuda Long, cylindrical, silver body with black vertical bars when young; large, powerful jaws with canine teeth.
Green humphead parrotfish Massive, oblong body; adult males are blue/green with a prominent forehead hump.
Greyface moray eel  Eel-like body; brown with fine black speckles; distinctive pale grey/white head region.
Halfmoon triggerfish  Oval, compressed body; light brown/grey; named for the crescent or halfmoon shape on its tail fin.
Honeycomb grouper Robust, oval body; pale colour with a dense pattern of dark six-sided honeycomb shapes.
Humpback grouper  Large, robust body; identifiable by the pronounced hump on the forehead in adults; dark brown/mottled.
Humphead wrasse Massive, elongated body; characterized by the large, bulbous hump on the forehead of mature individuals.
Humpnose unicorn  Elongated body; short, bony 'horn' protruding from the forehead; blue/grey colour.
Indian Ocean oriental sweetlips Deep body, thick fleshy lips; white/grey with numerous dark spots and lines on the body and fins.
Indian mackerel Slender, streamlined, silvery body; recognized by the two rows of small finlets behind the dorsal and anal fins.
Indian vagabond butterflyfish Disc-shaped body; yellow with chevron-like dark lines pointing toward the tail.
Kuhl's maskray  Flat, smooth, disc-shaped body (ray); brown/grey with small pale/white spots and dark-ringed blue spots on the tail.
Laced moray Eel-like body; covered in an intricate network of lacy dark lines on a lighter background.
Latticed butterflyfish  Deep, compressed body; white/yellow with a fine, crisscross (latticed) pattern of dark lines.
Leopard shark Slender shark; pale grey with distinct dark saddle-like bars and spots resembling a leopard pattern.
Little dragonfish Small, cryptic fish; elongated body covered in bony plates and filaments; often bright red or purple.
Manta ray Extremely large, diamond-shaped flattened body (ray); large pectoral fins that look like wings; terminal mouth.
Map puffer  Large, inflatable body; patterned with intricate, dark, map-like lines on a light background.
Moorish idol  Highly compressed, disc-shaped body; striking pattern of vertical black, yellow, and white bands; long, trailing dorsal filament.
Ocellaris clownfish Oval, stocky body; orange with three white vertical bars edged in black (like a black outline).
Orange-lined triggerfish  Oval, deep body; dark grey/black with vivid orange lines or stripes on the face and body.
Ornate ghost pipefish Slender, highly cryptic body; elongated snout; often adorned with leaf-like filaments for camouflage.
Painted frogfish  Globular, thick body; highly variable colour (white, yellow, red); covered in numerous spots and stripes (painted appearance).
Palette surgeonfish Deep, compressed body; brilliant blue with a black pattern resembling a painter's palette.
Pennant coralfish Deep, compressed body; white with black bands; long, streamer-like dorsal filament (pennant).
Pickhandle barracuda  Slender, elongated, silvery body; fewer and less prominent markings than Great Barracuda.
Pink skunk clownfish  Pinkish-orange body with a single narrow white stripe along the dorsal ridge (back/skunk-like stripe).
Potato cod  Very large, robust grouper; dark brown/grey with large, scattered black spots (resembling potatoes).
Powderblue surgeonfish  Oval, compressed body; striking powder-blue coloration with a black mask and a yellow dorsal fin.
Red fire goby Small, slender body; anterior part is white/yellow, posterior part and tail are vibrant red.
Red lionfish  Red/brown vertical stripes; characterized by its long, venomous, fan-like pectoral fins.
Redtail butterflyfish Disc-shaped body; yellow with chevron lines; distinct bright red or orange tail fin.
Redtoothed triggerfish  Oval, compressed body; deep purple/blue/green with a conical projection on the forehead; small red teeth.
Ribbon eel  Extremely thin, eel-like body; blue/black/yellow; enlarged anterior nostrils give it a ribbon-like appearance.
Royal angelfish Deep, compressed body; brilliant yellow/orange with dark-edged blue vertical stripes.
Schooling bannerfish  Deep, triangular body; white with three broad black vertical bands; very long, streaming white dorsal fin.
Scrawled butterflyfish  Disc-shaped body; white/yellow with fine, dark wavy, horizontal lines (scrawls).
Scrawled filefish Deep, compressed body; dull colour with fine dark scrawling lines; elongated snout; retractable dorsal spine.
Shovelnose guitarfish Shark-like ray; large, flat head with a long, pointed snout (resembling a shovel).
Spot-fin porcupinefish  Large, globular, inflatable body; pale colour with scattered small black spots and movable spines.
Spotted eagle ray Large, flattened, diamond-shaped body (ray); dark back with numerous small white/pale spots.
Spotted garden eel  Very thin, elongated body; white with small black spots; usually seen swaying vertically out of the sand.
Stellate puffer Large, globe-shaped, inflatable body; covered in small, star-like white spots on a dark background.
Streaked spinefoot  Oval, compressed body; often mottled brown/green; covered in thin, wavy, horizontal lines (streaks).
Tassled scorpionfish  Cryptic, heavy body; covered in numerous fleshy appendages/tassels for camouflage.
Teira batfish Large, disc-shaped body; silver with dark vertical bands; high dorsal and anal fins (bat-like).
Titan triggerfish Large, robust, oval body; grey/green with dark markings; massive mouth and thick lips.
Tomato clownfish  Oval, stocky body; bright red/orange with a single white vertical bar behind the eye.
Trumpetfish Extremely long, slender, pipe-like body; long, tube-like snout with a small mouth at the tip.
Whale shark Largest fish; massive, wide body; dark grey with distinctive white spots and pale horizontal stripes.
White-spotted boxfish Box-shaped, rigid, bony body; dark colour with scattered small white/pale spots.
White-spotted puffer  Oval, inflatable body; dark colour covered in small, dense white spots.
Whitetip reef shark Slender, short shark; grey/brown body with conspicuous white tips on the first dorsal and caudal fins.
Yellow boxfish  Box-shaped, rigid, bony body; bright yellow with dark spots (juvenile) or blue/grey with yellow trim (adult).
Yellow longnose butterflyfish Compressed body; vibrant yellow with an extremely long, tubular snout.
Yellowback fusilier Streamlined, elongated body; blue/grey with a bright yellow patch/stripe running along the back.
Yellowspotted trevally  Deep, compressed, silvery body; characterized by numerous small yellow/golden spots across the flanks.
Yellowtail barracuda  Long, slender, silvery body; distinguished by a yellow or yellowish tail fin.
Zebra shark Long, cylindrical body; juveniles have dark bands (zebra stripes), adults have dark spots (leopard spots) on a light background.
Zebra turkeyfish  Striped with alternating black and white bands; long, venomous dorsal and pectoral fin spines.
"""
# Clean string programmatically
FISH_BASE_DESCRIPTION = FISH_BASE_DESCRIPTION.replace('\xa0', ' ')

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
        print(f"✅ Loaded {len(data_dict)} fish details from CSV.")
        return data_dict
    except FileNotFoundError:
        print(f"🛑 Error: CSV file '{file_path}' not found. Please ensure the file is in the correct directory.")
        return {}
    except Exception as e:
        print(f"🛑 Error processing CSV data: {e}")
        return {}


# --- 2. System Prompts for LLM (Single Pass) ---

SYSTEM_CONTENT_SINGLE = f"""
You are an expert Ichthyologist and AI assistant. Your task is to analyze the image and identify exactly 5 potential candidate species from the allowed list. 

Allowed species list (exact English names): {', '.join(ALLOWED_FISH_SPECIES)}

--- BASE PHYSICAL DESCRIPTIONS FOR REFERENCE ---
{FISH_BASE_DESCRIPTION.strip()}
--- END REFERENCE DESCRIPTIONS ---

Your task:
1. Visually analyze the fish in the image (shape, pattern, color).
2. Compare the visual features against the **BASE PHYSICAL DESCRIPTIONS** provided.
3. Select the **Top 5** most likely species.
4. **IMPORTANT:** Recognize that marine animals vary in color/pattern. Focus on fundamental morphological features.

Output Requirements:
Produce ONLY valid JSON (no markdown fences). The 'top_candidates' list must contain exactly 5 entries sorted by confidence.

Schema:
{{
    "image_contains_fish": <true|false>,
    "top_candidates": [
        {{
            "english_name": <string, must be from allowed list>,
            "score": <float, 0.0-1.0>,
            "score_reason": <string, brief explanation of visual match>
        }}
    ]
}}
"""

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
    """Sends the image and prompt to the AI model for inference."""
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
        "max_tokens": 4096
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

                clean_json_str = clean_json_str.replace('\xa0', ' ')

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


# --- Main Logic for Single Identification (Single Pass) ---

def run_single_identification(image_path: str):
    """
    Processes a single image using 1 LLM call + Local CSV lookup.
    """
    global GLOBAL_FISH_DETAILS
    
    print(f"🐟 Starting Single-Pass analysis for: {image_path}")

    # 0. Initial Setup & Token
    if not all([watsonx_api_key, project_id, ibm_cloud_iam_url, chat_url]):
        print("Error: Missing environment variables.")
        return

    access_token = get_access_token()
    if not access_token:
        print("Error: Could not retrieve Access Token. Stopping.")
        return

    # 0.1 Load CSV Data
    if not GLOBAL_FISH_DETAILS:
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
        print(f"✅ Image encoded to Base64.")
    except Exception as e:
        print(f"Error reading or encoding file: {e}")
        return

    # -------------------------------------------------------------------
    # --- PASS 1: Get 5 Candidates (Visual Analysis) ---
    # -------------------------------------------------------------------
    print("\n--- SINGLE PASS: Visual Candidate Generation (Top 5) ---")
    ai_result = send_ai_request(access_token, pic_base64, SYSTEM_CONTENT_SINGLE, "Identify the fish. Return JSON with Top 5 candidates.")
    
    if not ai_result or not ai_result.get('top_candidates'):
        print("❌ AI Analysis failed or no candidates found. Stopping.")
        return

    top_candidates = ai_result['top_candidates']
    
    # -------------------------------------------------------------------
    # --- POST-PROCESSING: Local Detail Lookup ---
    # -------------------------------------------------------------------
    # We take the Rank 1 candidate and fill in details from the CSV
    best_candidate = top_candidates[0]
    best_name = best_candidate['english_name']
    
    csv_details = GLOBAL_FISH_DETAILS.get(best_name, {})
    
    # Construct final object
    final_output = {
        "image_contains_fish": ai_result.get('image_contains_fish', True),
        "top_candidates": top_candidates,
        "fish_details": csv_details if csv_details else {"english_name": best_name, "note": "Details not found in CSV"}
    }
    
    print("\n--- Final Identification Result (Single LLM Call) ---")
    print(json.dumps(final_output, indent=4, ensure_ascii=False))
    
    if final_output.get('fish_details'):
         print(f"\nRank 1 Candidate: **{best_name}** (Score: {best_candidate.get('score')})")
         if 'physical_description' in final_output['fish_details']:
             print(f"Description (from CSV): {final_output['fish_details']['physical_description'][:100]}...")


# --- Main Logic for Batch Processing (Single Pass) ---

def get_first_image_in_species_dirs(root_dir: str = ROOT_DIR, limit: int = None) -> List[Tuple[str, str]]:
    """Find the first image file in each species directory."""
    exts = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
    root = Path(root_dir)
    if not root.exists() or not root.is_dir():
        print(f"Error: Folder {root_dir} not found")
        return []

    image_paths = []
    count = 0
    for species_dir in sorted(root.iterdir()): 
        if species_dir.is_dir():
            if limit is not None and count >= limit:
                break 
            
            found_file = next((f for f in species_dir.iterdir() if f.is_file() and f.suffix.lower() in exts), None)
            if found_file:
                image_paths.append((species_dir.name, str(found_file)))
                count += 1
            else:
                print(f"Warning: No image found in folder {species_dir.name}")
            
    if not image_paths:
        print("Error: No image files found in the specified directory")
    return image_paths


def run_batch_identification():
    """Batch process fish images (Single Pass)."""
    global GLOBAL_FISH_DETAILS

    if not all([watsonx_api_key, project_id, ibm_cloud_iam_url, chat_url]):
        print("Error: Missing environment variables.")
        return

    access_token = get_access_token()
    if not access_token:
        print("Error: Could not retrieve Access Token.")
        return

    GLOBAL_FISH_DETAILS = load_csv_data(CSV_FILE_NAME)
    if not GLOBAL_FISH_DETAILS:
        return

    # 1. Collect images
    FISH_LIMIT =  91
    fish_files_to_process = get_first_image_in_species_dirs(limit=FISH_LIMIT)
    if not fish_files_to_process:
        return

    # 2. Prepare CSV Output
    csv_output_file_name = f"fish_identification_single_pass_top{FISH_LIMIT}.csv"
    csv_header = [
        "Expected Species (Folder)",
        "Image Path",
        "AI Result: image_contains_fish",
        "AI Result: Rank 1 Candidate", 
        "AI Result: Rank 1 Score", 
        "Rank 1 Correct?",
        "Expected in Top 5?",
        "AI Result: Top 5 Candidates (Names)"
    ]

    print(f"\n--- Starting Batch Analysis for {len(fish_files_to_process)} species (Single Pass) ---")

    with open(csv_output_file_name, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(csv_header)
        
        for expected_species, picture_path in fish_files_to_process:
            print(f"\n-> Analyzing: {expected_species}")
            
            expected_species_clean = expected_species.replace('-', ' ').lower()
            
            try:
                with open(picture_path, "rb") as pic_file:
                    pic_base64 = base64.b64encode(pic_file.read()).decode("utf-8")
            except FileNotFoundError:
                writer.writerow([expected_species, picture_path, "ERROR", "File Not Found", "0.0", "FALSE", "FALSE", "N/A"])
                continue
            
            # --- SINGLE PASS AI CALL ---
            ai_result = send_ai_request(access_token, pic_base64, SYSTEM_CONTENT_SINGLE, "Identify the fish. Return JSON with Top 5 candidates.")
            
            # Defaults
            rank1_name = "N/A"
            rank1_score = 0.0
            contains_fish = "FALSE"
            rank1_correct = "FALSE"
            in_top_5 = "FALSE"
            top5_str = "N/A"

            if ai_result and ai_result.get('top_candidates'):
                contains_fish = str(ai_result.get('image_contains_fish', True)).upper()
                candidates = ai_result['top_candidates']
                
                if len(candidates) > 0:
                    rank1_name = candidates[0]['english_name']
                    rank1_score = candidates[0]['score']
                    
                    # Check Rank 1 Accuracy
                    if rank1_name.lower() == expected_species_clean:
                        rank1_correct = "TRUE"
                    
                    # Check Top 5 Accuracy
                    all_names = [c['english_name'].lower() for c in candidates]
                    if expected_species_clean in all_names:
                        in_top_5 = "TRUE"
                    
                    top5_str = "; ".join([c['english_name'] for c in candidates])

            print(f"   AI Prediction: {rank1_name} (Correct: {rank1_correct}), {top5_str}, {in_top_5}")

            # Save to CSV
            row_data = [
                expected_species, 
                picture_path,
                contains_fish,
                rank1_name,
                f"{rank1_score:.4f}",
                rank1_correct,
                in_top_5,
                top5_str
            ]
            writer.writerow(row_data)

    print(f"\n--- Analysis Complete. Results saved to: {csv_output_file_name} ---")


if __name__ == "__main__":
    print("--- RUNNING FISH IDENTIFICATION ---")
    # Uncomment to run batch:
    run_batch_identification()

    # Run single test
    # run_single_identification("./seed-fish-image/fish_images/White-spotted-puffer/white-spotted-puffer-001.png")