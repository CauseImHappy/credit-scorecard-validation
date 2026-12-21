"""Download the Give Me Some Credit training data from OpenML (dataset 45577)."""
from sklearn.datasets import fetch_openml

d = fetch_openml(data_id=45577, as_frame=True)
df = d.frame

print(df.shape)
print(df.columns.tolist())

df.to_csv("data/cs-training.csv", index=False)
print("Saved to data/cs-training.csv")