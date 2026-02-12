
import pickle
import os

def save_prepared_artifact(data_dict, path):
    """
    Save the prepared dictionary to a pickle file.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(data_dict, f)
    print(f"Artifact saved to {path}")

def load_prepared_artifact(path):
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data
