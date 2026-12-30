import pickle

with open("output/owt_train_token_ids.pkl", "rb") as f:
    array = pickle.load(f)
array.tofile("output/owt_train_token_ids.bin")