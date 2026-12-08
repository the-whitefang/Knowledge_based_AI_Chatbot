import os
import re
import sys
import time
import difflib
import pandas as pd
import pexpect
from datetime import datetime

# --- PATH CONFIGURATION ---
BASE_TEST_DIR = "sn_tests"
OUTPUT_DIR = os.path.join(BASE_TEST_DIR, "output")

EXCEL_INPUT_FILE = os.path.join(BASE_TEST_DIR, "Sumasoft_Knowledge_based_AI_Chatbot_Testing_Results.xlsx")
EXCEL_OUTPUT_FILE = os.path.join(OUTPUT_DIR, "test_results.xlsx")

SIMILARITY_THRESHOLD = 0.40               # 40% acceptance matching criteria

# Standard English Stopwords to filter out structural noise
STOPWORDS = {
    'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'in', 'on', 'at', 'to', 'for', 'with', 'by', 'about', 'against',
    'between', 'into', 'through', 'during', 'before', 'after', 'above',
    'below', 'from', 'up', 'down', 'of', 'off', 'over', 'under', 'again',
    'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why',
    'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other',
    'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so',
    'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', 'should',
    'now', 'listed', 'as'
}

def extract_proper_nouns(text):
    """Extracts capitalized words/phrases that likely represent proper nouns (Names, Organizations, Roles)."""
    words = re.findall(r'\b[A-Z][a-z0-9]+\b', str(text))
    return set(words)

def calculate_token_similarity(text1, text2):
    """
    Enhanced similarity matcher evaluating:
    1. Filtered Token Overlap (Jaccard without stopwords)
    2. Proper Noun / Named Entity Match (e.g., 'Rakesh Raskar')
    3. Asymmetric Subset Coverage (handles concise answers)
    4. Fuzzy Sequence Ratio
    """
    str1 = str(text1).strip()
    str2 = str(text2).strip()

    if not str1 or not str2 or str1 == "N/A" or str2 == "N/A":
        return 0.0

    # Exact string match shortcut
    if str1.lower() == str2.lower():
        return 1.0

    # Extract all word tokens
    all_words1 = re.findall(r'\w+', str1.lower())
    all_words2 = re.findall(r'\w+', str2.lower())

    # Filter stopwords
    words1 = set(w for w in all_words1 if w not in STOPWORDS)
    words2 = set(w for w in all_words2 if w not in STOPWORDS)

    if not words1 or not words2:
        words1 = set(all_words1)
        words2 = set(all_words2)

    intersection = words1.intersection(words2)
    union = words1.union(words2)

    # 1. Base Jaccard Similarity (Stopword-filtered)
    jaccard_score = len(intersection) / len(union) if union else 0.0

    # 2. Asymmetric Containment Score (Precision/Recall for concise answers)
    coverage_score1 = len(intersection) / len(words1) if words1 else 0.0
    coverage_score2 = len(intersection) / len(words2) if words2 else 0.0
    subset_score = max(coverage_score1, coverage_score2)

    # 3. Proper Noun Match Boost
    pn1 = extract_proper_nouns(text1)
    pn2 = extract_proper_nouns(text2)
    proper_noun_score = 0.0
    if pn1 and pn2:
        pn_intersection = pn1.intersection(pn2)
        proper_noun_score = len(pn_intersection) / min(len(pn1), len(pn2))

    # 4. Fuzzy Sequence Match
    fuzzy_score = difflib.SequenceMatcher(None, str1.lower(), str2.lower()).ratio()

    # Dynamic Weighting Strategy:
    if proper_noun_score >= 0.8:
        final_score = max(subset_score, proper_noun_score, jaccard_score)
    else:
        final_score = (jaccard_score * 0.40) + (subset_score * 0.40) + (fuzzy_score * 0.20)

    return float(min(1.0, max(0.0, final_score)))

def run_automation():
    print(f"[*] Checking directory structures...")
    if not os.path.exists(EXCEL_INPUT_FILE):
        print(f"[!] Error: Expected input file not found at: {EXCEL_INPUT_FILE}")
        return

    if not os.path.exists(OUTPUT_DIR):
        print(f"[*] Creating missing output folder: {OUTPUT_DIR}")
        os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"[*] Loading test cases from {EXCEL_INPUT_FILE}...")
    df = pd.read_excel(EXCEL_INPUT_FILE)
    
    columns_to_fix = [
        'Actual Chatbot Answer (Paste Here)', 
        'Actual Citation URL (Paste Here)', 
        'Answer Accuracy', 
        'Status', 
        'Remarks / Defect ID', 
        'Executed By', 
        'Execution Date'
    ]
    for col in columns_to_fix:
        if col in df.columns:
            df[col] = df[col].astype(object)

    # Launch chatbot directly using its dedicated virtual environment
    project_root = os.path.dirname(os.path.abspath(__file__))
    bot_python = os.path.join(project_root, "chatbot", ".venv", "bin", "python3")

    if not os.path.isfile(bot_python):
        print(f"[!] Error: Chatbot virtual environment interpreter not found at: {bot_python}")
        return

    bot_cmd = f"{bot_python} -m chatbot.chat --interactive"
    bot_env = os.environ.copy()
    existing_pythonpath = bot_env.get("PYTHONPATH", "")
    bot_env["PYTHONPATH"] = f"{project_root}:{existing_pythonpath}" if existing_pythonpath else project_root

    print(f"[*] Starting chatbot sub-process: {bot_cmd}")
    child = pexpect.spawn(bot_cmd, cwd=project_root, env=bot_env, encoding='utf-8', timeout=60)
    
    # CLEAR THE STARTUP BANNER: Wait specifically for the first prompt loop
    try:
        child.expect("You:", timeout=60)
        _ = child.before 
    except pexpect.TIMEOUT:
        print("[!] TIMEOUT waiting for 'You:' prompt (60s). Output received so far:")
        print(repr(child.before))
        return
    except pexpect.EOF:
        print("[!] Chatbot process exited unexpectedly (EOF). Error/Output:")
        print(repr(child.before))
        return

    for index, row in df.iterrows():
        tc_id = row['TC ID']
        question = str(row['User Question / Input']).strip()
        expected_ans = str(row['Expected Answer / Validation Criteria']).strip()
        
        print(f"\n============================================================")
        print(f"[{index + 1}/{len(df)}] Executing {tc_id}: '{question}'")
        print(f"============================================================")
        
        # Inject the query into standard input stream
        child.sendline(question)
        
        # SINK HANDSHAKE: Wait specifically for the next input sequence line "You:"
        try:
            child.expect("You:", timeout=60)
            terminal_chunk = child.before
        except pexpect.TIMEOUT:
            print(f"[!] Processing timeout reached waiting for response on {tc_id}")
            df.iloc[index, df.columns.get_loc('Status')] = 'FAIL'
            df.iloc[index, df.columns.get_loc('Remarks / Defect ID')] = 'Timeout: Model inference took longer than 60 seconds.'
            df.iloc[index, df.columns.get_loc('Executed By')] = 'QA Automation Engine'
            df.iloc[index, df.columns.get_loc('Execution Date')] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            # Incremental save on timeout
            df.to_excel(EXCEL_OUTPUT_FILE, index=False)
            continue
            
        actual_answer = "N/A"
        citation_url = "N/A"
        
        # Multi-line answer string extraction
        if "[ANSWER]" in terminal_chunk:
            try:
                parts = terminal_chunk.split("[ANSWER]")
                content_after_answer = parts[1]
                
                if "[CITED SOURCES]" in content_after_answer:
                    actual_answer = content_after_answer.split("[CITED SOURCES]")[0].strip()
                else:
                    actual_answer = content_after_answer.split("----------------------")[0].strip()
            except Exception:
                pass
        
        # Clear out footnote tokens if present (e.g., [1])
        actual_answer = re.sub(r'\s*\[\d+\]\s*$', '', actual_answer).strip()
            
        # Parse URL inside captured stream
        url_match = re.search(r'URL:\s*(https?://[^\s\n]+)', terminal_chunk)
        if url_match:
            citation_url = url_match.group(1).strip()
            
        sim_score = calculate_token_similarity(expected_ans, actual_answer)
        status = "PASS" if sim_score >= SIMILARITY_THRESHOLD else "FAIL"
        
        print(f"[BOT ANSWER]:\n{actual_answer}\n")
        print(f"-> Extracted URL: {citation_url}")
        print(f"-> Match Accuracy: {sim_score * 100:.1f}%")
        print(f"-> Verification Status: {status}")
        print(f"------------------------------------------------------------")
        
        remarks = f"Token overlap accuracy score: {sim_score:.2f}."
        if status == "FAIL" and actual_answer != "N/A":
            remarks += " Core keyword matching density is lower than acceptable criteria."
        elif actual_answer == "N/A":
            remarks = "Failed to cleanly parse output response chunk data from terminal stream."
            
        df.iloc[index, df.columns.get_loc('Actual Chatbot Answer (Paste Here)')] = actual_answer
        df.iloc[index, df.columns.get_loc('Actual Citation URL (Paste Here)')] = citation_url
        df.iloc[index, df.columns.get_loc('Answer Accuracy')] = ""
        # f"{sim_score * 100:.1f}%"
        df.iloc[index, df.columns.get_loc('Status')] = ""
        # status
        df.iloc[index, df.columns.get_loc('Remarks / Defect ID')] = ""
        # remarks
        df.iloc[index, df.columns.get_loc('Executed By')] = ""
        # 'QA Automation Engine'
        df.iloc[index, df.columns.get_loc('Execution Date')] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # INCREMENTAL WRITE: Update Excel file after every test case execution
        df.to_excel(EXCEL_OUTPUT_FILE, index=False)
        print(f"[*] Progress saved to {EXCEL_OUTPUT_FILE}")

    print("\n[*] Shutting down chatbot shell interface cleanly...")
    try:
        child.sendline("exit")
        child.close()
    except Exception:
        pass
    
    print(f"\n[+] Complete! Balanced validation sheet finalized at:\n    👉 {EXCEL_OUTPUT_FILE}")

if __name__ == "__main__":
    run_automation()