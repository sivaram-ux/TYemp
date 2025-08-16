#counting_tiles_raw.py
import pandas as pd
from collections import Counter

# Load the CSV
df = pd.read_csv("labels.csv")

# Count each label
label_counts = Counter(df['label'])

# Sort by frequency (descending)
sorted_counts = dict(sorted(label_counts.items(), key=lambda item: item[1], reverse=True))
print(f"\nTotal number of unique labels: {len(label_counts)}")

# Print results
for label, count in sorted_counts.items():
    print(f"{label}: {count}")