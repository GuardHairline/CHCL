import json
import numpy as np
from pathlib import Path

class ContinualMetrics:

    def __init__(self):

        self.acc_matrix = []

        self.chunk_f1_matrix = []
        self.token_micro_f1_no_o_matrix = []

    def update_acc_matrix(self, task_idx, performance_list, zero_shot_metrics=None,
                         chunk_f1_list=None, token_micro_f1_no_o_list=None,
                         zero_shot_chunk_f1_metrics=None, zero_shot_token_micro_f1_no_o_metrics=None):

        while len(self.acc_matrix) <= task_idx:
            self.acc_matrix.append([])
        while len(self.chunk_f1_matrix) <= task_idx:
            self.chunk_f1_matrix.append([])
        while len(self.token_micro_f1_no_o_matrix) <= task_idx:
            self.token_micro_f1_no_o_matrix.append([])

        full_row = performance_list.copy()
        chunk_f1_row = chunk_f1_list.copy() if chunk_f1_list else []
        token_micro_f1_no_o_row = token_micro_f1_no_o_list.copy() if token_micro_f1_no_o_list else []

        if zero_shot_metrics:
            for future_session_name, metrics in zero_shot_metrics.items():
                if metrics and 'acc' in metrics:
                    full_row.append(metrics['acc'])
                else:
                    full_row.append(None)

        if zero_shot_chunk_f1_metrics:
            for future_session_name, metrics in zero_shot_chunk_f1_metrics.items():
                if metrics and 'chunk_f1' in metrics:
                    chunk_f1_row.append(metrics['chunk_f1'])
                else:
                    chunk_f1_row.append(None)

        if zero_shot_token_micro_f1_no_o_metrics:
            for future_session_name, metrics in zero_shot_token_micro_f1_no_o_metrics.items():
                if metrics and 'token_micro_f1_no_o' in metrics:
                    token_micro_f1_no_o_row.append(metrics['token_micro_f1_no_o'])
                else:
                    token_micro_f1_no_o_row.append(None)

        self.acc_matrix[task_idx] = full_row
        self.chunk_f1_matrix[task_idx] = chunk_f1_row
        self.token_micro_f1_no_o_matrix[task_idx] = token_micro_f1_no_o_row

    def get_average_accuracy(self, k, matrix_type='acc'):

        if matrix_type == 'chunk_f1':
            matrix = self.chunk_f1_matrix
        elif matrix_type == 'token_micro_f1_no_o':
            matrix = self.token_micro_f1_no_o_matrix
        else:
            matrix = self.acc_matrix

        if k - 1 < 0 or k - 1 >= len(matrix):
            return None
        row_k = matrix[k - 1]

        valid_k = min(k, len(row_k))

        valid_accs = [acc for acc in row_k[:valid_k] if acc is not None]
        if not valid_accs:
            return None
        aa_k = np.mean(valid_accs)
        return aa_k

    def get_average_incremental_accuracy(self, k, matrix_type='acc'):

        if matrix_type == 'chunk_f1':
            matrix = self.chunk_f1_matrix
        elif matrix_type == 'token_micro_f1_no_o':
            matrix = self.token_micro_f1_no_o_matrix
        else:
            matrix = self.acc_matrix

        if k > len(matrix):
            return None
        aa_list = []
        for i in range(1, k + 1):
            aa_i = self.get_average_accuracy(i, matrix_type)
            if aa_i is None:
                return None
            aa_list.append(aa_i)
        return float(np.mean(aa_list))

    def get_forgetting_measure(self, k, matrix_type='acc'):

        if matrix_type == 'chunk_f1':
            matrix = self.chunk_f1_matrix
        elif matrix_type == 'token_micro_f1_no_o':
            matrix = self.token_micro_f1_no_o_matrix
        else:
            matrix = self.acc_matrix

        if k < 2 or k > len(matrix):
            return None
        fm_list = []
        for j in range(1, k):

            if k - 1 >= len(matrix) or j - 1 >= len(matrix[k - 1]):
                continue
            a_kj = matrix[k - 1][j - 1]
            if a_kj is None:
                continue

            max_ij = None
            for i in range(j - 1, k - 1):
                if i < len(matrix) and j - 1 < len(matrix[i]):
                    acc = matrix[i][j - 1]
                    if acc is not None:
                        if max_ij is None or acc > max_ij:
                            max_ij = acc
            if max_ij is not None:
                fm_list.append(max_ij - a_kj)
        if not fm_list:
            return None
        fm_k = np.mean(fm_list)
        return fm_k

    def get_bwt(self, k, matrix_type='acc'):

        if matrix_type == 'chunk_f1':
            matrix = self.chunk_f1_matrix
        elif matrix_type == 'token_micro_f1_no_o':
            matrix = self.token_micro_f1_no_o_matrix
        else:
            matrix = self.acc_matrix

        if k < 2 or k > len(matrix):
            return None
        bwt_list = []
        for j in range(1, k):

            if k - 1 >= len(matrix) or j - 1 >= len(matrix[k - 1]):
                continue
            if j - 1 >= len(matrix) or j - 1 >= len(matrix[j - 1]):
                continue

            a_kj = matrix[k - 1][j - 1]
            a_jj = matrix[j - 1][j - 1]
            if a_kj is not None and a_jj is not None:
                bwt_list.append(a_kj - a_jj)
        if not bwt_list:
            return None
        return float(np.mean(bwt_list))

    def get_fwt(self, k, matrix_type='acc', task_num_classes=None):

        if matrix_type == 'chunk_f1':
            matrix = self.chunk_f1_matrix
        elif matrix_type == 'token_micro_f1_no_o':
            matrix = self.token_micro_f1_no_o_matrix
        else:
            matrix = self.acc_matrix

        DEFAULT_NUM_CLASSES = {
            'masc': 3,
            'mate': 3,
            'mner': 9,
            'mabsa': 7
        }

        if k < 2 or k > len(matrix):
            return None
        fwt_list = []
        for j in range(2, k + 1):

            if j - 2 >= len(matrix):
                continue
            if j - 1 >= len(matrix[j - 2]):
                continue

            a_j1_j = matrix[j - 2][j - 1]
            if a_j1_j is not None:

                if task_num_classes is not None and j - 1 < len(task_num_classes):

                    num_classes = task_num_classes[j - 1]
                    a_0_j = 100.0 / num_classes
                else:

                    a_0_j = 100.0 / 3
                fwt_list.append(a_j1_j - a_0_j)
        if not fwt_list:
            return None
        return float(np.mean(fwt_list))

    def get_zero_shot_accuracy(self, k, matrix_type='acc'):

        if matrix_type == 'chunk_f1':
            matrix = self.chunk_f1_matrix
        elif matrix_type == 'token_micro_f1_no_o':
            matrix = self.token_micro_f1_no_o_matrix
        else:
            matrix = self.acc_matrix

        if k < 2 or k > len(matrix):
            return None

        if k - 2 < 0 or k - 2 >= len(matrix):
            return None
        if k - 1 >= len(matrix[k - 2]):
            return None

        acc = matrix[k - 2][k - 1]
        if acc is not None:
            return float(acc)
        return None

    def get_last(self, k=None, matrix_type='acc'):

        if matrix_type == 'chunk_f1':
            matrix = self.chunk_f1_matrix
        elif matrix_type == 'token_micro_f1_no_o':
            matrix = self.token_micro_f1_no_o_matrix
        else:
            matrix = self.acc_matrix

        if not matrix:
            return None

        if k is None:
            k = len(matrix)

        return self.get_average_accuracy(k, matrix_type)

    def get_transfer(self, k=None, matrix_type='acc'):

        if matrix_type == 'chunk_f1':
            matrix = self.chunk_f1_matrix
        elif matrix_type == 'token_micro_f1_no_o':
            matrix = self.token_micro_f1_no_o_matrix
        else:
            matrix = self.acc_matrix

        if not matrix or len(matrix) < 2:
            return None

        if k is None:
            k = len(matrix)

        column_means = []

        for j in range(1, k):

            column_values = []
            for i in range(j):
                if i < len(matrix) and j < len(matrix[i]):
                    val = matrix[i][j]
                    if val is not None:
                        column_values.append(val)

            if column_values:
                column_means.append(np.mean(column_values))

        if not column_means:
            return None

        return float(np.mean(column_means))

    def get_average(self, k=None, matrix_type='acc'):

        if matrix_type == 'chunk_f1':
            matrix = self.chunk_f1_matrix
        elif matrix_type == 'token_micro_f1_no_o':
            matrix = self.token_micro_f1_no_o_matrix
        else:
            matrix = self.acc_matrix

        if not matrix:
            return None

        if k is None:
            k = len(matrix)

        column_means = []

        for j in range(k):

            column_values = []
            for i in range(k):
                if i < len(matrix) and j < len(matrix[i]):
                    val = matrix[i][j]
                    if val is not None:
                        column_values.append(val)

            if column_values:
                column_means.append(np.mean(column_values))

        if not column_means:
            return None

        return float(np.mean(column_means))

    def save_to_json(self, file_path):

        data = {
            "acc_matrix": self.acc_matrix,
            "chunk_f1_matrix": self.chunk_f1_matrix,
            "token_micro_f1_no_o_matrix": self.token_micro_f1_no_o_matrix
        }
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def load_from_json(self, file_path):

        p = Path(file_path)
        if p.exists():
            with p.open("r", encoding="utf-8") as f:
                data = json.load(f)
                self.acc_matrix = data.get("acc_matrix", [])

                self.chunk_f1_matrix = data.get("chunk_f1_matrix", [])
                self.token_micro_f1_no_o_matrix = data.get("token_micro_f1_no_o_matrix", [])

def compute_metrics_example(cm: ContinualMetrics, task_count, matrix_type='acc', task_num_classes=None):

    AA_k = cm.get_average_accuracy(task_count, matrix_type)
    AIA_k = cm.get_average_incremental_accuracy(task_count, matrix_type)
    FM_k = cm.get_forgetting_measure(task_count, matrix_type)
    BWT_k = cm.get_bwt(task_count, matrix_type)
    FWT_k = cm.get_fwt(task_count, matrix_type, task_num_classes)
    ZS_ACC_k = cm.get_zero_shot_accuracy(task_count, matrix_type)

    Last_k = cm.get_last(task_count, matrix_type)
    Transfer_k = cm.get_transfer(task_count, matrix_type)
    Average_k = cm.get_average(task_count, matrix_type)

    return {
        "AA": AA_k,
        "AIA": AIA_k,
        "FM": FM_k,
        "BWT": BWT_k,
        "FWT": FWT_k,
        "ZS_ACC": ZS_ACC_k,
        "Last": Last_k,
        "Transfer": Transfer_k,
        "Average": Average_k
    }

def compute_multimodal_transfer_metrics(cm: ContinualMetrics, task_count, task_names=None, matrix_type='acc', task_num_classes=3):

    basic_metrics = compute_metrics_example(cm, task_count, matrix_type, task_num_classes=task_num_classes)

    multimodal_metrics = {}

    if matrix_type == 'chunk_f1':
        matrix = cm.chunk_f1_matrix
    elif matrix_type == 'token_micro_f1_no_o':
        matrix = cm.token_micro_f1_no_o_matrix
    else:
        matrix = cm.acc_matrix

    if task_names and len(task_names) >= 2:

        text_tasks = ['masc', 'mate', 'mabsa']
        ner_tasks = ['mner', 'mnre']

        text_transfer = []
        for i, task in enumerate(task_names):
            if task in text_tasks and i < len(matrix):
                for j, other_task in enumerate(task_names):
                    if other_task in text_tasks and j < len(matrix[i]):
                        if i != j:
                            acc = matrix[i][j]
                            if acc is not None:
                                text_transfer.append(acc)

        if text_transfer:
            multimodal_metrics['text_task_transfer'] = float(np.mean(text_transfer))

        ner_transfer = []
        for i, task in enumerate(task_names):
            if task in ner_tasks and i < len(matrix):
                for j, other_task in enumerate(task_names):
                    if other_task in ner_tasks and j < len(matrix[i]):
                        if i != j:
                            acc = matrix[i][j]
                            if acc is not None:
                                ner_transfer.append(acc)

        if ner_transfer:
            multimodal_metrics['ner_task_transfer'] = float(np.mean(ner_transfer))

        cross_type_transfer = []
        for i, task in enumerate(task_names):
            if i < len(matrix):
                for j, other_task in enumerate(task_names):
                    if j < len(matrix[i]):
                        if ((task in text_tasks and other_task in ner_tasks) or
                            (task in ner_tasks and other_task in text_tasks)):
                            acc = matrix[i][j]
                            if acc is not None:
                                cross_type_transfer.append(acc)

        if cross_type_transfer:
            multimodal_metrics['cross_type_transfer'] = float(np.mean(cross_type_transfer))

    all_metrics = {**basic_metrics, **multimodal_metrics}

    return all_metrics

def analyze_task_similarity_transfer(cm: ContinualMetrics, task_names, matrix_type='acc'):

    if matrix_type == 'chunk_f1':
        matrix = cm.chunk_f1_matrix
    elif matrix_type == 'token_micro_f1_no_o':
        matrix = cm.token_micro_f1_no_o_matrix
    else:
        matrix = cm.acc_matrix

    if len(task_names) < 2 or len(matrix) < 1:
        return {}

    task_types = {
        'masc': 'sentiment',
        'mate': 'extraction',
        'mabsa': 'sentiment',
        'mner': 'entity',
        'mnre': 'relation'
    }

    same_type_transfer = []
    different_type_transfer = []

    for i, task_i in enumerate(task_names):
        if i >= len(matrix):
            continue
        for j, task_j in enumerate(task_names):
            if j >= len(matrix[i]):
                continue
            if i != j:
                transfer_score = matrix[i][j]
                if transfer_score is not None:
                    type_i = task_types.get(task_i, 'unknown')
                    type_j = task_types.get(task_j, 'unknown')

                    if type_i == type_j:
                        same_type_transfer.append(transfer_score)
                    else:
                        different_type_transfer.append(transfer_score)

    analysis = {}
    if same_type_transfer:
        analysis['same_type_transfer'] = float(np.mean(same_type_transfer))
    if different_type_transfer:
        analysis['different_type_transfer'] = float(np.mean(different_type_transfer))

    return analysis
