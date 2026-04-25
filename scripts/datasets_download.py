from datasets import load_dataset

def download_datasets():
    print("-"*50)
    print("Downloading HotpotQA (Distractor split)...")
    hotpot_qa = load_dataset("hotpot_qa", "distractor")
    # Save to your local data folder
    hotpot_qa.save_to_disk("./data/raw/hotpot_qa")
    print("-"*50)
    print("Downloading FinanceBench...")
    finance_bench = load_dataset("PatronusAI/financebench")
    finance_bench.save_to_disk("./data/raw/financebench")

    # For CRAG, if using a Hugging Face mirror:
    print("-"*50)
    print("Downloading Meta CRAG (Open QA Pairs subset)...")
    crag = load_dataset("DataRobot-Research/crag", "qapairs_open")
    crag.save_to_disk("./data/raw/crag_open")
    
    print("-"*50)
    print("All datasets downloaded successfully!")

if __name__ == "__main__":
    download_datasets()