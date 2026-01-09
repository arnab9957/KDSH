
import pandas as pd
import os

def compare(old_file, new_file):
    if not os.path.exists(old_file):
        print(f"Old file not found: {old_file}")
        return
    if not os.path.exists(new_file):
        print(f"New file not found: {new_file}")
        return

    print(f"Comparing:")
    print(f"  Old: {old_file}")
    print(f"  New: {new_file}")
    print("-" * 40)

    try:
        old_df = pd.read_csv(old_file)
        new_df = pd.read_csv(new_file)
    except Exception as e:
        print(f"Error reading CSVs: {e}")
        return

    # Ensure ID matching
    # Helper to convert to dict for easy lookup
    old_map = {row['id']: row for _, row in old_df.iterrows()}
    new_map = {row['id']: row for _, row in new_df.iterrows()}

    common_ids = set(old_map.keys()) & set(new_map.keys())
    print(f"Total Rows - Old: {len(old_df)}, New: {len(new_df)}")
    print(f"Common IDs: {len(common_ids)}")

    if len(common_ids) == 0:
        print("No common IDs found to compare.")
        return

    changed_predictions = 0
    changed_rationales = 0

    print("\nSAMPLE CHANGES:")
    print(f"{'ID':<5} | {'Old Pred':<8} | {'New Pred':<8} | {'Rationale Change'}")
    print("-" * 80)

    count_printed = 0
    for cid in sorted(common_ids):
        o = old_map[cid]
        n = new_map[cid]

        pred_changed = o['prediction'] != n['prediction']
        # Rough check for rationale difference (ignoring minor whitespace)
        rat_changed = str(o.get('rationale','')).strip() != str(n.get('rationale','')).strip()

        if pred_changed:
            changed_predictions += 1
        if rat_changed:
            changed_rationales += 1

        if pred_changed or (rat_changed and count_printed < 5):
            if count_printed < 10: # Print only first 10 differences
                old_rat_preview = str(o.get('rationale',''))[:30] + "..."
                new_rat_preview = str(n.get('rationale',''))[:30] + "..."
                print(f"{cid:<5} | {o['prediction']:<8} | {n['prediction']:<8} | {old_rat_preview} -> {new_rat_preview}")
                count_printed += 1
    
    print("-" * 80)
    print(f"SUMMARY:")
    print(f"  Predictions Changed: {changed_predictions} / {len(common_ids)}")
    print(f"  Rationales Changed:  {changed_rationales} / {len(common_ids)}")

if __name__ == "__main__":    
    old_path = "past_results/submission.csv"
    if not os.path.exists(old_path):
        old_path = "submission_local_backup.csv" 
    
    new_path = "results/submission.csv"
    
    compare(old_path, new_path)
