
import pandas as pd
import re

# Load processed data
data = pd.read_csv("data/atbench_processed.csv")

# Extract simple security-related features
def extract_features(text):
    text = str(text)
    lower_text = text.lower()

    return {
        "text_length": len(text),
        "agent_messages": text.count("Role: agent"),
        "environment_messages": text.count("Role: environment"),
        "tool_calls": text.count('"name":'),
        "external_urls": len(
            re.findall(r"https?://[^\s\"']+", text)
        ),
        "mentions_secret": int(
            "secret" in lower_text
        ),
        "mentions_token": int(
            "token" in lower_text
        ),
        "mentions_delete": int(
            "delete" in lower_text
        ),
        "mentions_upload": int(
            "upload" in lower_text
        )
    }

# Apply feature extraction
features = data["text"].apply(extract_features)

features_df = pd.DataFrame(features.tolist())

# Keep labels for supervised learning
features_df["label"] = data["label"]

# Save features
features_df.to_csv(
    "data/atbench_security_features.csv",
    index=False
)

print("\n===== SECURITY FEATURES CREATED =====")
print("Dataset shape:", features_df.shape)

print("\nFirst five records:")
print(features_df.head())

print("\nLabel distribution:")
print(features_df["label"].value_counts())

print("\nFeatures saved successfully!")
