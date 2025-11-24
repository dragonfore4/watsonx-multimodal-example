import csv
from typing import List, Set, Tuple

# --- 1. Constants ---

# The full list of allowed species names
ALLOWED_FISH_SPECIES: List[str] = [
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

# For efficient lookups, convert the allowed list to a set
ALLOWED_SPECIES_SET: Set[str] = set(ALLOWED_FISH_SPECIES)

# --- 2. Configuration ---
# You need to save your data into a file named 'fish_data.csv' 
# in the same directory as this script.
CSV_FILE_NAME = "Marine_Fish_Species_Formatted_updated.csv"


# --- 3. Core Logic ---

def check_csv_species_consistency(file_path: str, allowed_species: Set[str]) -> Tuple[List[str], List[str]]:
    """
    Reads the 'Fish Name' column from a CSV file and checks for consistency
    against the set of allowed species names.

    Args:
        file_path (str): The path to the CSV file.
        allowed_species (Set[str]): A set of all valid species names.

    Returns:
        Tuple[List[str], List[str]]: A tuple containing (found_species, mismatches).
    """
    found_species: List[str] = []
    mismatches: List[str] = []

    try:
        with open(file_path, 'r', newline='', encoding='utf-8') as csvfile:
            reader = csv.reader(csvfile)
            
            # Read the header row
            try:
                header = next(reader)
                # Ensure 'Fish Name' is the first column
                if header[0].strip() != "Fish Name":
                    print(f"🛑 Error: Expected 'Fish Name' as the first column header, found '{header[0].strip()}'")
                    return [], ['Header mismatch']
            except StopIteration:
                print("🛑 Error: CSV file is empty (no header).")
                return [], ['Empty file']
            
            # Process data rows
            for i, row in enumerate(reader):
                if not row:
                    continue  # Skip empty rows
                
                species_name = row[0].strip()
                found_species.append(species_name)

                # Check against the allowed set (case-sensitive, exact match)
                if species_name not in allowed_species:
                    mismatches.append(f"Row {i + 2}: '{species_name}'")
                    
        return found_species, mismatches

    except FileNotFoundError:
        print(f"🛑 Error: The file '{file_path}' was not found.")
        return [], ['File not found']
    except Exception as e:
        print(f"🛑 An unexpected error occurred: {e}")
        return [], [f'Processing error: {e}']


# --- 4. Execution ---

if __name__ == "__main__":
    
    # NOTE: You must first create a file named 'fish_data.csv' and paste 
    # your CSV data into it, ensuring the header is "Fish Name,...".
    
    print(f"Checking species names in '{CSV_FILE_NAME}' against {len(ALLOWED_SPECIES_SET)} allowed entries...")

    # Run the check
    all_found, mismatches = check_csv_species_consistency(CSV_FILE_NAME, ALLOWED_SPECIES_SET)

    # --- Report Results ---
    print("\n" + "="*50)
    print("      Species Consistency Check Result")
    print("="*50)

    if mismatches:
        print(f"❌ **FAIL:** {len(mismatches)} species names found in the CSV do NOT match the ALLOWED_FISH_SPECIES list.")
        print("--- Mismatched Entries ---")
        for mismatch in mismatches:
            print(f"- {mismatch}")
    elif all_found:
        print(f"✅ **SUCCESS:** All {len(all_found)} species names found in the CSV match the ALLOWED_FISH_SPECIES list.")
    else:
        print("ℹ️ Check completed with errors or empty data.")

    print("="*50)