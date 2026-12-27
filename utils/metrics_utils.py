import json
from continual.metrics import ContinualMetrics, compute_metrics_example

def compute_modality_metrics(train_info_path: str) -> dict:

    with open(train_info_path, 'r', encoding='utf-8') as f:
        info = json.load(f)

    full_acc = info["acc_matrix"]
    sessions = info["sessions"]

    text_idxs  = [i for i, s in enumerate(sessions) if s["session_name"].endswith("_1")]
    multi_idxs = [i for i, s in enumerate(sessions) if s["session_name"].endswith("_2")]

    def build_cm(sub_idxs):
        cm = ContinualMetrics()
        cm.acc_matrix = []
        for t, full_row_idx in enumerate(sub_idxs):
            full_row = full_acc[full_row_idx]

            sub_row = [ full_row[j] for j in sub_idxs[:t+1] ]
            cm.acc_matrix.append(sub_row)
        return cm

    results = {}

    cm_all = ContinualMetrics()
    cm_all.acc_matrix = full_acc
    k_all = len(full_acc)
    results['all'] = compute_metrics_example(cm_all, k_all)

    cm_text = build_cm(text_idxs)
    k_text = len(text_idxs)
    results['text'] = compute_metrics_example(cm_text, k_text)

    cm_multi = build_cm(multi_idxs)
    k_multi = len(multi_idxs)
    results['multi'] = compute_metrics_example(cm_multi, k_multi)

    return results

if __name__ == "__main__":

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_info", type=str, required=True, default="checkpoints/final3/train_info_twitter2015_none_m.json",
                        help="Path to train_info.json")
    args = parser.parse_args()

    metrics = compute_modality_metrics(args.train_info)
    print("=== All Tasks Metrics ===")
    print(metrics['all'])
    print("=== Text-Only Tasks Metrics ===")
    print(metrics['text'])
    print("=== Multi-Modal Tasks Metrics ===")
    print(metrics['multi'])
