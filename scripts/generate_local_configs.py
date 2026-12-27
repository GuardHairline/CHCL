import json
import os
import sys
from pathlib import Path


project_root = str(Path(__file__).parent.parent)
sys.path.insert(0, project_root)

class LocalCMMGConfigGenerator:
    def __init__(self):
        self.root_dir = "checkpoints"

    def generate(self):



        current_dir = Path(__file__).parent
        config_save_dir = current_dir / "configs" / "local_cmmg"
        config_save_dir.mkdir(parents=True, exist_ok=True)

        print(f"Configuration files will be saved to: {config_save_dir}")





        SEQ1_TASKS = ["masc", "mate", "mner", "mabsa", "masc", "mate", "mner", "mabsa"]
        SEQ1_MODES = ["text_only"] * 4 + ["multimodal"] * 4
        SEQ1_HEADS = ["masc", "mate", "mner", "mabsa", "masc", "mate", "mner", "mabsa"]


        SEQ2_TASKS = ["masc", "masc", "mate", "mate", "mner", "mner", "mabsa", "mabsa"]
        SEQ2_MODES = ["text_only", "multimodal"] * 4
        SEQ2_HEADS = ["masc", "masc", "mate", "mate", "mner", "mner", "mabsa", "mabsa"]


        DATASETS = {
            "twitter2015": "15",
            "twitter2017": "17",
            "mix": "mix"
        }




        TASK_LR_CONFIG = {
            "masc": (2e-4, 1e-4),
            "mate": (2e-4, 1e-3),
            "mner": (5e-4, 1e-3),
            "mabsa": (5e-4, 2e-3),
        }




        ENCODER_NUM_EXPERTS = 24
        ENCODER_TOP_K = 3
        BRIDGE_NUM_EXPERTS = 15
        BRIDGE_TOP_K = 3




        common_params = {
            "use_crf": 1,
            "batch_size": 16,
            "epochs": 20,
            "patience": 5,
            "save_checkpoints": 0,
            "debug_samples": 100,
            "num_workers": 4,
            "data_dir": "data",
            "image_dir": "data/img",

            "cmmg": 1,
            "ta_moe_num_experts": ENCODER_NUM_EXPERTS,
            "ta_moe_top_k": ENCODER_TOP_K,
            "rb_moe_num_experts": BRIDGE_NUM_EXPERTS,
            "rb_moe_top_k": BRIDGE_TOP_K,
            "ta_moe": 1,
            "rb_moe": 1,
            "rb_gate_init": 0.0,
            "use_cmoe_cl": 1,
            "disable_expert_freeze": 0,
        }


        task_num_labels = {
            "masc": 3,
            "mate": 3,
            "mner": 9,
            "mabsa": 7
        }


        task_dir_map = {
            "masc": "MASC",
            "mate": "MASC",
            "mner": "MNER",
            "mabsa": "MASC"
        }




        def create_experiment_config(exp_name, task_sequence, mode_sequence, head_keys, dataset, subfolder_name):
            exp_output_dir = f"{self.root_dir}/{subfolder_name}"
            train_info_path = f"{exp_output_dir}/train_info.json"
            model_path = f"{exp_output_dir}/model.pt"

            tasks_config = []

            for i, (task_name, mode) in enumerate(zip(task_sequence, mode_sequence)):
                session_id = i + 1
                step_name = f"step{session_id}_{task_name}_{mode}"


                adapter_lr, head_lr = TASK_LR_CONFIG.get(task_name, (2e-4, 1e-3))


                task_dir = task_dir_map.get(task_name, "MASC")
                data_dir = f"data/{task_dir}/{dataset}"


                if i == 0:
                    pretrained_path = ""
                else:
                    pretrained_path = model_path

                task_conf = {
                    **common_params,

                    "task_name": task_name,
                    "session_name": step_name,
                    "head_key": head_keys[i],
                    "mode": mode,
                    "dataset_name": dataset,
                    "data_dir": data_dir,
                    "train_text_file": f"{data_dir}/train.txt",
                    "test_text_file": f"{data_dir}/test.txt",
                    "dev_text_file": f"{data_dir}/dev.txt",
                    "num_labels": task_num_labels.get(task_name, -1),

                    "text_model_name": "microsoft/deberta-v3-base",
                    "image_model_name": "google/vit-base-patch16-224-in21k",

                    "pretrained_model_path": pretrained_path,
                    "output_model_path": model_path,
                    "train_info_json": train_info_path,

                    "lr": head_lr,
                    "adapter_lr": adapter_lr,
                }

                tasks_config.append(task_conf)

            full_config = {
                "experiment_name": exp_name,
                "global_params": {
                    "output_model_path": model_path,
                    "train_info_json": train_info_path,
                    "output_root": exp_output_dir,
                    "dataset_root": "data",
                    "log_file": f"{exp_output_dir}/{exp_name}.log",
                    "save_checkpoints": 0,
                    "checkpoint_dir": exp_output_dir
                },
                "tasks": tasks_config
            }
            return full_config




        experiment_index = {}
        idx = 0

        for dataset, short_name in DATASETS.items():

            idx += 1
            exp_name_seq1 = f"CMMG_seq1_{short_name}"
            subfolder_seq1 = f"seq1_{short_name}"
            config_seq1 = create_experiment_config(
                exp_name_seq1, SEQ1_TASKS, SEQ1_MODES, SEQ1_HEADS, dataset, subfolder_seq1
            )

            file_name_seq1 = f"seq1_{short_name}.json"
            path_seq1 = config_save_dir / file_name_seq1
            with open(path_seq1, 'w', encoding='utf-8') as f:
                json.dump(config_seq1, f, indent=4)
            print(f"✅ [{idx}/6] seq1_{short_name} -> {file_name_seq1}")
            experiment_index[str(idx)] = f"scripts/configs/local_cmmg/{file_name_seq1}"


            idx += 1
            exp_name_seq2 = f"CMMG_seq2_{short_name}"
            subfolder_seq2 = f"seq2_{short_name}"
            config_seq2 = create_experiment_config(
                exp_name_seq2, SEQ2_TASKS, SEQ2_MODES, SEQ2_HEADS, dataset, subfolder_seq2
            )

            file_name_seq2 = f"seq2_{short_name}.json"
            path_seq2 = config_save_dir / file_name_seq2
            with open(path_seq2, 'w', encoding='utf-8') as f:
                json.dump(config_seq2, f, indent=4)
            print(f"✅ [{idx}/6] seq2_{short_name} -> {file_name_seq2}")
            experiment_index[str(idx)] = f"scripts/configs/local_cmmg/{file_name_seq2}"


        index_path = config_save_dir / "experiment_index.json"
        with open(index_path, 'w', encoding='utf-8') as f:
            json.dump(experiment_index, f, indent=4)

        print(f"\n{'='*60}")
        print(f"✅ Generated 6 local config files")
        print(f"📁 Save directory: {config_save_dir}")
        print(f"📋 Index file: {index_path}")
        print(f"{'='*60}")

        print("\nConfig summary:")
        print("-" * 40)
        for exp_id, path in experiment_index.items():
            print(f"  {exp_id}: {path}")

        print(f"\nExperiment output directory: {self.root_dir}/")
        print(f"Encoder configuration: {ENCODER_NUM_EXPERTS} experts, top-{ENCODER_TOP_K}")
        print(f"Bridge configuration: {BRIDGE_NUM_EXPERTS} experts, top-{BRIDGE_TOP_K}")

        return experiment_index

if __name__ == "__main__":
    generator = LocalCMMGConfigGenerator()
    generator.generate()
