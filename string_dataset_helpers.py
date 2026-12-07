import torch
import numpy as np
from torch.utils.data import Dataset

class StringDatasetHelper:
    def __init__(self):
        self.alphabets = ""
        self.alphabet_size = 0
        self.max_string_length = 0

    def extract_alphabets(self, file_name):
        f = open(file_name, "r")
        lines = f.read().splitlines()
        f.close()

        self.max_string_length = max(map(len, lines))
        #Make it to even for easier post processing and striding
        if self.max_string_length % 2 != 0:
            self.max_string_length += 1

        #Get the alphabets. Create a set with all strings, sort it and concatenate it
        self.alphabets = "".join(sorted(set().union(*lines)))
        self.alphabet_size = len(self.alphabets)

    #If alphabet is "abc" and for the word abba, this returns [0, 1, 1, 0]
    #0 is the index for a and 1 is the index for b
    def string_to_ids(self, str_val):
        if len(str_val) > self.max_string_length:
            print("Warning: long string {} is passed. Subsetting to max length of {}".format(str_val, self.max_string_length))
            str_val = str[:self.max_string_length]
        indices = [self.alphabets.find(c) for c in str_val]
        if -1 in indices:
            raise ValueError("String {} contained unknown alphabets".format(str_val))
        return indices

    #Given a string (of any length), it outputs a fixed 2D tensor of size alphabet_size * max_string_length
    #If the string is shorter, the rest are filled with zeros
    #Each column corresponds to the i-th character of str_val
    #while each row corresponds to j-th character of self.alphabets
    #This encoding is good for CNN processing
    def string_to_tensor(self, str_val):
        string_indices = self.string_to_ids(str_val)
        one_hot_tensor = np.zeros((self.alphabet_size, self.max_string_length), dtype=np.float32)
        one_hot_tensor[np.array(string_indices), np.arange(len(string_indices))] = 1.0
        return torch.from_numpy(one_hot_tensor)

    def strings_list_to_tensor(self, str_list):
        batch_size = len(str_list)

        one_hot = np.zeros(
            (batch_size, self.alphabet_size, self.max_string_length),
            dtype=np.float32,
        )
        for i, str_val in enumerate(str_list):
            string_indices = self.string_to_ids(str_val)
            if len(string_indices) > 0:
                one_hot[i, string_indices, range((len(string_indices)))] = 1.0
        return torch.from_numpy(one_hot)



#Helper string to process file with three strings in each line
#It also automatically converts each string to a tensor
class TripletStringDataset(Dataset):
    def __init__(self, df, string_helper):
        self.alphabet_size = string_helper.alphabet_size
        self.max_len = string_helper.max_string_length

        self.pad_id = self.alphabet_size

        raw_strings = df.values # shape: (N, 3)
        n = len(raw_strings)

        id_dtype = np.uint8 if self.alphabet_size <= 255 else np.uint16
        self.id_data = np.full((n, 3, self.max_len), self.pad_id, dtype=id_dtype)
        for i in range(n):
            for j in range(3):
                ids = string_helper.string_to_ids(raw_strings[i, j])
                if len(ids) > 0:
                    self.id_data[i, j, : len(ids)] = ids
    
    def __len__(self):
        return len(self.id_data)

    def _ids_to_onehot(self, ids_row):
        one_hot = np.zeros((self.alphabet_size, self.max_len), dtype=np.float32)
        valid_mask = ids_row != self.pad_id
        if valid_mask.any():
            valid_ids = ids_row[valid_mask]
            one_hot[valid_ids, np.arange(len(valid_ids))] = 1.0
        return torch.from_numpy(one_hot)

    def __getitem__(self, item):
        #Get the three strings, convert to tensor and return it
        #print("Item, data", item, self.data[item])
        #str(val) is a precaution for special cases such as strings like 'nan' which confuses pandas
        row = self.id_data[item]
        return (
            self._ids_to_onehot(row[0]),
            self._ids_to_onehot(row[1]),
            self._ids_to_onehot(row[2]),
        )

#Helper string to process file strings and automatically convert to embeddings
class StringSelectivityDataset(Dataset):
    def __init__(self, df, string_helper, embedding_model, emb_batch_size=1024):
        strings = df["string"].values
        self.normalized_selectivities = torch.as_tensor(
            df["normalized_selectivities"].values, dtype=torch.float32
        )

        emb_device = next(embedding_model.parameters()).device
        embedding_model.eval()

        embedding_list = []
        with torch.no_grad():
            for i in range(0, len(strings), emb_batch_size):
                batch_strings = strings[i : i + emb_batch_size]
                batch_tensor = string_helper.strings_list_to_tensor(batch_strings).to(emb_device, non_blocking=True)
                embedding_list.append(embedding_model(batch_tensor))

        self.embeddings_gpu = torch.cat(embedding_list, dim=0)
        self.strings_as_tensors = self.embeddings_gpu.cpu().numpy()

    def __len__(self):
        return len(self.normalized_selectivities)

    def __getitem__(self, item):
        return self.strings_as_tensors[item], self.normalized_selectivities[item]
