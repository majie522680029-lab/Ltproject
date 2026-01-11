import json
import os
from pathlib import Path



dataset_name = "2wikimultihopqa"

# dataset_name = "musique"
is_pretrain = False
k_list = [1,2,5]

dir_suffix = "eval_for_pretraining" if is_pretrain else "eval_for_training"
prefix = "eval_gnn_model_for_pretrain_" if is_pretrain else "eval_gnn_model_for_train_"

eval_res_path = f"./qsgnn_v3_outputs/{dataset_name}/model_download_llama_model_download_nvidia_NV-Embed-v2/gnn_save_models/{dir_suffix}"
# eval_res_path = f"/mnt/data/yuchen.yan/HippoRAG-main/qsgnn_v1_outputs/{dataset_name}/model_download_llama_model_download_nvidia_NV-Embed-v2/gnn_save_models/{dir_suffix}"
suffix = ".json"

def check_eval_res(res_path, k_list=[1,2,5], prefix='eval_gnn_model_for_train_', suffix=".json"):
    from pathlib import Path

    if not os.path.exists(res_path):
        print(f"No eval result! {res_path}")
        exit(0)

    all_files = [f for f in Path(res_path).iterdir() if f.is_file()]
    if len(all_files) == 0:
        print(f"Find no file in {res_path}")
        exit(0)
            
    model_files = [f for f in all_files if f.name.startswith(prefix) and f.name.endswith(suffix)]
    if len(model_files) == 0:
        print(f"Find no file in {res_path} with prefix: '{prefix}' and suffix: '{suffix}'")
        exit(0)

    best_recall = [0 for i in range(len(k_list))]
    best_file_name = [None for i in range(len(k_list))]

    for i, file_name in enumerate(model_files):
        eval_res_dict = json.load(open(file_name, "r"))
        overall_res = eval_res_dict["Overall_Recall_Results"]
        for j, k in enumerate(k_list):
            if overall_res[f"Recall@{k}"] > best_recall[j]:
                best_recall[j] = overall_res[f"Recall@{k}"]
                best_file_name[j] = file_name.name

    for i, k in enumerate(k_list):
        print(f"Best Recall@{k} is:{best_recall[i]}, file is {best_file_name[i]}")

if __name__ == "__main__":
    check_eval_res(eval_res_path, k_list, prefix, suffix)