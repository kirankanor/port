from parsing.parsing_tools import parse_csv
from chunking.chunking import split_text
from embeddings.hf import store_embeddings
from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

csv_path = Path(os.getenv("CSV_PATH"))
data = parse_csv(path=csv_path)
chunks = split_text(data)
store_embeddings(chunks)