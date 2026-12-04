import numpy as np
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader
import os
import pandas as pd
import misc_utils
from string_dataset_helpers import TripletStringDataset, StringSelectivityDataset
import EmbeddingLearner
import SupervisedSelectivityEstimator
import json
import time
from preprocess import apply_preprocess

embedding_learner_configs, frequency_configs, selectivity_learner_configs = None, None, None


#This function gives a single place to change all the necessary configurations.
#Please see misc_utils for some additional descriptions of what these attributes mean
def setup_configs(
    output_path="outputs/00/",
    data_params=None,
    embedding_params=None,
    selectivity_params=None
):
    global embedding_learner_configs
    global frequency_configs
    global selectivity_learner_configs

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_defaults = {
        "dataset_path":"datasets/dblp/",
        "file_name_prefix":"dblp_titles",
        "query_type":"unique-substring",
        "preprocess_desc":"no-preprcs",
        "test_size":0.5,
    }

    embedding_defaults = {
        "embedding_dimension":64,
        "batch_size":128,
        "num_epochs":32,
        "margin":0.2,
        "lr":0.001,
        "channel_size":8,
        "log_by_batch":True
    }

    selectivity_defaults = {
        "embedding_dimension":64,
        "batch_size":128,
        "num_epochs":64,
        "lr":0.001,
        "min_val":0.0,
        "max_val":1.0,
        "log_by_batch":True
    }

    if data_params is not None:
        data_defaults.update(data_params)
    if embedding_params is not None:
        embedding_defaults.update(embedding_params)
    if selectivity_params is not None:
        selectivity_defaults.update(selectivity_params)


    dataset_path=data_defaults["dataset_path"]
    file_name_prefix=data_defaults["file_name_prefix"]
    query_type=data_defaults["query_type"]
    preprocess_desc=data_defaults["preprocess_desc"]
    

    if not os.path.exists(output_path):
        os.makedirs(output_path)
    if not os.path.exists(dataset_path):
        os.makedirs(dataset_path)
    
    embedding_learner_configs = misc_utils.AstridEmbedLearnerConfigs(
        device=device,
        **embedding_defaults
    )    

    #This assumes that prepare_dataset function was called to output the files.
    #If not, please change the file names appropriately
    frequency_configs = misc_utils.StringFrequencyConfigs(
        string_list_file_name= dataset_path + file_name_prefix + ".csv",
        selectivity_file_name= dataset_path + file_name_prefix +  "_" +  query_type + "_" + "counts.csv",
        triplets_file_name= dataset_path + file_name_prefix +  "_" +  query_type + "_triplets.csv"
    )

    selectivity_learner_configs = misc_utils.SelectivityEstimatorConfigs(
        device=device,
        #will be updated in train_selectivity_estimator
        embedding_model_file_name = output_path + file_name_prefix +  "_" +  query_type + "_embedding_model.pth",
        selectivity_model_file_name = output_path + file_name_prefix +  "_" +  query_type + "_" +  preprocess_desc + "_selectivity_model.pth",
        embedding_log_file_name = output_path + file_name_prefix +  "_" +  query_type + "_embedding_log.csv",
        selectivity_log_file_name = output_path + file_name_prefix +  "_" +  query_type + "_" +  preprocess_desc + "_selectivity_log.csv",
        prediction_file_name = output_path + file_name_prefix +  "_" +  query_type + "_" +  preprocess_desc + "_prediction.csv",
        **selectivity_defaults
    )

    return (
        embedding_learner_configs,
        frequency_configs,
        selectivity_learner_configs,
        data_defaults
    )



#This function trains and returns the embedding model
def train_astrid_embedding_model(string_helper, model_output_file_name=None, log_output_file_name=None):
    global embedding_learner_configs, frequency_configs

    #Some times special strings such as nan or those that start with a number confuses Pandas
    df = pd.read_csv(frequency_configs.triplets_file_name)
    df["Anchor"] = df["Anchor"].astype(str)
    df["Positive"] = df["Positive"].astype(str)
    df["Negative"] = df["Negative"].astype(str)

    triplet_dataset = TripletStringDataset(df, string_helper)
    train_loader = DataLoader(triplet_dataset, batch_size=embedding_learner_configs.batch_size, shuffle=True)

    embedding_model = EmbeddingLearner.train_embedding_model(embedding_learner_configs, train_loader, string_helper, log_output_file_name)
    if model_output_file_name is not None:
        torch.save(embedding_model.state_dict(), model_output_file_name)
    return embedding_model

#This function performs min-max scaling over logarithmic data.
#Typically, the selectivities are very skewed.
#This transformation reduces the skew and makes it easier for DL to learn the models
def compute_normalized_selectivities(df):
    global selectivity_learner_configs
    normalized_selectivities, min_val, max_val = misc_utils.normalize_labels(df["selectivity"])
    df["normalized_selectivities"] = normalized_selectivities

    #namedtuple's are immutable - so replace them with new instances
    selectivity_learner_configs = selectivity_learner_configs._replace(min_val=min_val)
    selectivity_learner_configs = selectivity_learner_configs._replace(max_val=max_val)
    return df


#This function trains and returns the selectivity estimator.
def train_selectivity_estimator(train_df, string_helper, embedding_model, model_output_file_name=None, log_output_file_name=None):
    global selectivity_learner_configs, frequency_configs

    string_dataset = StringSelectivityDataset(train_df, string_helper, embedding_model)
    train_loader = DataLoader(string_dataset, batch_size=selectivity_learner_configs.batch_size, shuffle=True)

    selectivity_model = SupervisedSelectivityEstimator.train_selEst_model(selectivity_learner_configs, train_loader, string_helper, log_output_file_name)
    if model_output_file_name is not None:
        torch.save(selectivity_model.state_dict(), model_output_file_name)
    return selectivity_model

#This is a helper function to get selectivity estimates for an iterator of strings
def get_selectivity_for_strings(strings, embedding_model, selectivity_model, string_helper):
    global selectivity_learner_configs
    from SupervisedSelectivityEstimator import SelectivityEstimator
    embedding_model.eval()
    selectivity_model.eval()
    strings_as_tensors = []
    with torch.no_grad():
        for string in strings:
            string_as_tensor = string_helper.string_to_tensor(string)
            #By default embedding mode expects a tensor of [batch size x alphabet_size * max_string_length]
            #so create a "fake" dimension that converts the 2D matrix into a 3D tensor
            string_as_tensor = string_as_tensor.view(-1, *string_as_tensor.shape)
            string_as_tensor = string_as_tensor.to(next(embedding_model.parameters()).device)
            strings_as_tensors.append(embedding_model(string_as_tensor).cpu().numpy())
        strings_as_tensors = np.concatenate(strings_as_tensors)
        #normalized_selectivities= between 0 to 1 after the min-max and log scaling.
        #denormalized_predictions are the frequencies between 0 to N
        normalized_predictions = selectivity_model(torch.tensor(strings_as_tensors).to(next(selectivity_model.parameters()).device))
        denormalized_predictions = misc_utils.unnormalize_torch(normalized_predictions, selectivity_learner_configs.min_val,
            selectivity_learner_configs.max_val)
        return normalized_predictions.cpu(), denormalized_predictions.cpu()


def load_embedding_model(model_file_name, string_helper):
    global embedding_learner_configs
    from EmbeddingLearner import EmbeddingCNNNetwork
    embedding_model= EmbeddingCNNNetwork(string_helper, embedding_learner_configs)
    embedding_model.load_state_dict(
        torch.load(model_file_name, map_location=embedding_learner_configs.device)
    )
    return embedding_model.to(embedding_learner_configs.device)

def load_selectivity_estimation_model(model_file_name, string_helper):
    from SupervisedSelectivityEstimator import SelectivityEstimator
    selectivity_model = SelectivityEstimator(string_helper, selectivity_learner_configs)
    selectivity_model.load_state_dict(torch.load(model_file_name))
    return selectivity_model

def run_experiment(
    training_seed=1234,
    split_seed=1234,
    output_path="outputs/00/",
    data_params=None,
    embedding_params=None,
    selectivity_params=None,
    shared_embedding_model_path=None,
):
    split_times = [0,0,0,0,0,0,0]
    split_times[0] = round(time.time())

    global embedding_learner_configs
    global frequency_configs
    global selectivity_learner_configs

    misc_utils.initialize_random_seeds(training_seed)

    #Set the configs
    (
        embedding_learner_configs,
        frequency_configs,
        selectivity_learner_configs,
        data_defaults
    ) = setup_configs(
        output_path=output_path,
        data_params=data_params,
        embedding_params=embedding_params,
        selectivity_params=selectivity_params
    )

    config_info = {
        "training_seed":training_seed,
        "split_seed":split_seed,
        "output_path":output_path,
        "data_params":data_defaults,
        "embedding_learner_config":embedding_learner_configs._asdict(),
        "selectivity_learner_configs":selectivity_learner_configs._asdict(),
        "frequency_configs":frequency_configs._asdict()
    }
    with open(output_path + "config.json", "w") as f:
        json.dump(config_info, f, indent=4, default=str)

    embedding_model_file_name = selectivity_learner_configs.embedding_model_file_name
    selectivity_model_file_name = selectivity_learner_configs.selectivity_model_file_name
    embedding_log_file_name = selectivity_learner_configs.embedding_log_file_name
    selectivity_log_file_name = selectivity_learner_configs.selectivity_log_file_name
    prediction_file_name = selectivity_learner_configs.prediction_file_name

    string_helper = misc_utils.setup_vocabulary(frequency_configs.string_list_file_name)

    split_times[1] = round(time.time())


    embedding_model = None
    if shared_embedding_model_path is not None and os.path.exists(shared_embedding_model_path):
        print(f"[Skip Embedding Training] Loading existing embedding model: {shared_embedding_model_path}")
        embedding_model = load_embedding_model(
            shared_embedding_model_path,
            string_helper
        )
        marker_file_name = os.path.splitext(embedding_model_file_name)[0] + "_loaded.txt"
        with open(marker_file_name, "w", encoding="utf-8") as f:
            f.write("Loaded pre-trained embedding model (skipped training).\n")
            f.write(f"Source path (relative): {shared_embedding_model_path}\n")

    else:
        embedding_model = train_astrid_embedding_model(
            string_helper,
            embedding_model_file_name,
            embedding_log_file_name
        )
        if shared_embedding_model_path is not None:
            torch.save(embedding_model.state_dict(), shared_embedding_model_path)



    split_times[2] = round(time.time())

    #Load the input file and split into 50-50 train, test split
    raw_df = pd.read_csv(frequency_configs.selectivity_file_name, keep_default_na=False)
    #Some times strings that start with numbers or
    # special strings such as nan which confuses Pandas' type inference algorithm
    raw_df["string"] = raw_df["string"].astype(str)
    raw_df = compute_normalized_selectivities(raw_df)

    test_size = max(0,min(data_defaults["test_size"],1))
    if test_size==0.0:
        train_indices = raw_df.index
        test_indices = raw_df.index[:0]
    elif test_size==1.0:
        train_indices = raw_df.index[:0]
        test_indices = raw_df.index
    else:
        train_indices, test_indices = train_test_split(
            raw_df.index,
            random_state=split_seed,
            test_size=test_size
        )

    raw_train_df = raw_df.iloc[train_indices].copy()

    train_df = apply_preprocess(raw_train_df, data_defaults["preprocess_desc"])

    df = raw_df.copy()
    df["is_train"] = df.index.isin(train_indices)

    split_times[3] = round(time.time())

    #You can comment/uncomment the following lines based on whether you
    # want to train from scratch or just reload a previously trained embedding model.
    selectivity_model = train_selectivity_estimator(
        train_df,
        string_helper,
        embedding_model,
        selectivity_model_file_name,
        selectivity_log_file_name
    )
    # selectivity_model = load_selectivity_estimation_model(
    #     selectivity_model_file_name,
    #     string_helper
    # )

    split_times[4] = round(time.time())

    #Get the predictions from the learned model and compute basic summary statistics
    normalized_predictions, denormalized_predictions = get_selectivity_for_strings(
        df["string"].values, embedding_model, selectivity_model, string_helper)

    split_times[5] = round(time.time())
    
    df["predicted_normalized_selectivity"] = normalized_predictions
    df["predicted_denormalized_selectivity"] = denormalized_predictions

    actuals = torch.tensor(
        df["normalized_selectivities"].values
    )

    q_errors = misc_utils.compute_qerrors(
        normalized_predictions,
        actuals,
        selectivity_learner_configs.min_val,
        selectivity_learner_configs.max_val
    )
    df["q_error"] = q_errors
    
    df.to_csv(
        prediction_file_name,
        index=True,
        index_label="index"
    )

    print(f"Prediction file successfully saved to {prediction_file_name}")

    split_times[6] = round(time.time())

    results={}

    for split_name, mask in [("Train", df["is_train"]), ("Test", ~df["is_train"])]:
        q_errors = df.loc[mask, "q_error"].values

        if len(q_errors) == 0:
            results[f"{split_name}_mean_qerror"] = float("nan")
            for q in [0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]:
                results[f"{split_name}_qerror_{q}"] = float("nan")
        else:
            results[f"{split_name}_mean_qerror"] = float(
                np.mean(q_errors)
            )
            for q in [0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]:
                results[f"{split_name}_qerror_{q}"] = float(np.quantile(q_errors,q))

    results["elapsed_time_initialization"] = int(
        split_times[1]-split_times[0]
    )
    results["elapsed_time_embeddingmodel"] = int(
        split_times[2]-split_times[1]
    )
    results["elapsed_time_interval"] = int(
        split_times[3]-split_times[2]
    )
    results["elapsed_time_selectivitymodel"] = int(
        split_times[4]-split_times[3]
    )
    results["elapsed_time_prediction"] = int(
        split_times[5]-split_times[4]
    )
    results["elapsed_time_finalization"] = int(
        split_times[6]-split_times[5]
    )
    
    print(f"Erapsed during this run: {split_times[6]-split_times[0]}[sec]")

    return results


if __name__ == "__main__":
    results = run_experiment(
        training_seed=1234,
        split_seed=1234,
        output_path="outputs/00/",
        data_params=None,
        embedding_params=None,
        selectivity_params=None,
        shared_embedding_model_path=None
    )
    print(results)