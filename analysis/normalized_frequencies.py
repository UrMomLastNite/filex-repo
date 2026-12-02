import sys
from pathlib import Path
import pandas as pd
import sqlite3
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Shared tokenizer and the TF-IDF/frequency stopword list (see filex_text.py)
from filex_text import tokenize, STOPWORDS as stopwords_combined

# ==========================
# 1. CONNECT TO THE DATABASE AND LOAD THE CORPUS
# ==========================
db_file = 'filex_clean.db'

print(f"Connecting to {db_file}...")
conn = sqlite3.connect(db_file)

print("Loading the corpus_balanced table...")
# Read the downsampled corpus into a pandas DataFrame
df = pd.read_sql_query("SELECT era_v2, clean_text FROM corpus_balanced_v6", conn)
conn.close()

# Ensure empty rows don't break the code
df['clean_text'] = df['clean_text'].fillna('')

# ==========================
# 2. TOKENIZATION
# ==========================
print("Tokenizing the corpus...")
df["tokens"] = df["clean_text"].apply(tokenize)

# ==========================
# 3. FREQUENCY THRESHOLDING
# ==========================
print("Applying frequency thresholding (removing words with < 5 occurrences)...")
all_words = [word for tokens in df['tokens'] for word in tokens]
overall_word_counts = Counter(all_words)

# Keep only the words that appear 5 or more times
valid_words = {word for word, count in overall_word_counts.items() if count >= 5}

# Create a new column containing only the words that passed the threshold
df['filtered_tokens'] = df['tokens'].apply(lambda tokens: [w for w in tokens if w in valid_words])

# ==========================
# 4. RELATIVE FREQUENCY NORMALIZATION PER ERA
# ==========================
print("Calculating relative frequencies per era...")

# Explode the dataframe so each word gets its own row alongside its era
exploded_df = df.explode('filtered_tokens')
exploded_df = exploded_df.rename(columns={'filtered_tokens': 'word'}).dropna(subset=['word'])

# Calculate the raw frequency of each word per era
era_word_counts = exploded_df.groupby(['era_v2', 'word']).size().reset_index(name='raw_frequency')

# Total words in each era, counted from ALL tokens (before the < 5 filter and before dropping
# stopwords). The < 5 filter removes a different share of each era (about 5-14%), so counting
# only the kept words would inflate some eras' rates more than others.
total_words_per_era = (df.assign(n=df['tokens'].str.len()).groupby('era_v2')['n'].sum()
                         .reset_index(name='total_words_in_era'))

# Merge them together
normalized_df = pd.merge(era_word_counts, total_words_per_era, on='era_v2')

# Formula: (Raw Frequency / Total Words in that Era)
normalized_df['relative_frequency'] = normalized_df['raw_frequency'] / normalized_df['total_words_in_era']

# Multiply by 10,000 for standard linguistic readability (per 10k words)
normalized_df['relative_freq_per_10k'] = normalized_df['relative_frequency'] * 10000

# ==========================
# 5. FILTER STOPWORDS AND EXPORT THE RESULTS
# ==========================
print("Filtering out stopwords...")
# Drop any row where the word matches the combined stopword list
final_df = normalized_df[~normalized_df['word'].isin(stopwords_combined)]

output_filename = 'outputs/frequencies/normalized_frequencies_v6.csv'
final_df.to_csv(output_filename, index=False)
print(f"Task complete! Your clean, stopword-filtered results are saved in {output_filename}")