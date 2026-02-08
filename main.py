import subprocess
import sys
import time
import os

def run_step(script_name, step_desc):
    print(f"\n{'='*60}")
    print(f"🚀 STEP {step_desc}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    try:
        # Run the script and stream output to console
        result = subprocess.run(
            [sys.executable, script_name], 
            check=True,
            text=True
        )
        elapsed = round(time.time() - start_time, 2)
        print(f"\n✅ {script_name} completed successfully in {elapsed}s.")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"\n❌ CRITICAL ERROR in {script_name}.")
        print("The pipeline has stopped to prevent data corruption.")
        return False
    except FileNotFoundError:
        print(f"\n❌ ERROR: File '{script_name}' not found.")
        print("Make sure you are running this from the correct folder.")
        return False

def main():
    print("""
    ███████╗████████╗██╗  ██╗    ██████╗  ██████╗ 
    ██╔════╝╚══██╔══╝██║  ██║    ╚════██╗██╔════╝ 
    █████╗     ██║   ███████║     █████╔╝███████╗ 
    ██╔══╝     ██║   ██╔══██║    ██╔═══╝ ██╔═══██╗
    ███████╗   ██║   ██║  ██║    ███████╗╚██████╔╝
    ╚══════╝   ╚═╝   ╚═╝  ╚═╝    ╚══════╝ ╚═════╝
    WeRate Bounty Track 
    """)

    # --- STEP 1: INGESTION ---
    if not run_step("01_fetch_targets.py", "1/3: FETCHING TARGETS FROM OVERTURE"):
        return

    # --- STEP 2: ENRICHMENT ---
    if not run_step("02_enrich_places.py", "2/3: AI CRAWLING & ENRICHMENT"):
        return

    # --- STEP 3: PREDICTION ---
    if not run_step("03_prediction_engine.py", "3/3: ML PREDICTION ENGINE"):
        return

    # --- FINAL CLEANUP & RENAMING ---
    print(f"\n{'='*60}")
    print("🏁 FINAL CLEANUP")
    print(f"{'='*60}")
    
    final_output = "final_global_database.csv"
    submission_name = "JUDGES_FINAL_SUBMISSION.csv"
    
    if os.path.exists(final_output):
        
        print(f"\n✨ SUCCESS! Pipeline Complete.")
        print(f"📄 Final Data: {os.path.abspath(final_output)}")
        
    else:
        print("\n⚠️  Warning: Final CSV not found. Check Step 3 output.")

if __name__ == "__main__":
    main()